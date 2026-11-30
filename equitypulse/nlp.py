"""
FILE: equitypulse/nlp.py
WHAT IT DOES: All the classical (no-LLM) Natural Language Processing:
  - tokenisation for keyword search
  - entity recognition: company, fiscal year, financial metric (with synonyms)
  - Indian/Western number parsing ("2,55,324", "(1,204)", "2.5 lakh crore")
  - PII redaction, prompt-injection detection
  - management-tone scoring and corporate-event detection
FLOW POSITION: Used at ingestion (documents) and at query time (questions).
READS/WRITES: nothing - pure functions.
"""
import re

COMPANY_ALIASES = {
    "TCS": ["tata consultancy services", "tcs"],
    "Infosys": ["infosys", "infy"],
    "Wipro": ["wipro"],
    "HCLTech": ["hcltech", "hcl technologies", "hcl tech", "hcl"],
    "TechMahindra": ["tech mahindra", "techm", "techmahindra"],
    "LTM": ["ltm", "ltimindtree", "lti mindtree"],
}

METRIC_SYNONYMS = {
    "revenue": ["revenue from operations", "revenues", "revenue", "turnover", "top line", "topline", "sales"],
    "net_profit": ["profit for the year", "profit for the period", "net profit", "net income", "profit after tax", "pat", "bottom line"],
    "operating_margin": ["operating margin", "operating profit margin", "ebit margin"],
    "net_margin": ["net margin", "net profit margin"],
    "total_assets": ["total assets"],
    "total_equity": ["total equity", "shareholders' equity", "shareholders equity", "net worth"],
    "employee_cost": ["employee benefit expenses", "employee cost", "employee benefits expense"],
    "other_income": ["other income"],
    "eps": ["earnings per share", "basic eps", "eps"],
    "dividend_per_share": ["dividend per share", "dps", "total dividend", "final dividend", "dividend"],
    "free_cash_flow": ["free cash flow", "fcf"],
    "headcount": ["headcount", "employee strength", "number of employees", "workforce"],
    "tcv": ["total contract value", "tcv", "large deal"],
    "operating_cash_flow": ["net cash generated from operating activities", "net cash provided by operating activities", "operating cash flow", "cash from operations"],
}

STOPWORDS = set("a an and are as at be by did do does for from how in is it its of on or the this to was were what which with".split())


# keyword search treats these forms as one word, so "Who chairs ...?" matches "Chairman"
WORD_FORMS = {w: "chair" for w in "chairs chaired chairing chairman chairperson chairwoman".split()}


def tokenize(text: str):
    words = re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)?", text.lower())
    return [WORD_FORMS.get(t, t) for t in words if t not in STOPWORDS]


def find_companies(text: str, known=None):
    """Return canonical company names mentioned, in order of appearance."""
    low, hits = text.lower(), []
    aliases = dict(COMPANY_ALIASES)
    for name in known or []:
        aliases.setdefault(name, [name.lower()])
    for name, words in aliases.items():
        positions = [m.start() for w in words for m in re.finditer(rf"\b{re.escape(w)}\b", low)]
        if positions:
            hits.append((min(positions), name))
    return [n for _, n in sorted(hits)]


def find_fiscal_years(text: str):
    """'FY25', 'FY2025', '2024-25', 'fiscal 2025' -> 2025 (the year the Indian fiscal year ENDS)."""
    low, years = re.sub(r"\b(q[1-4])\s*'?(?=fy)", r"\1 ", text.lower()), []  # "Q3FY26"
    low = re.sub(r"\b(q[1-4])\s+(20\d{2})\b(?!\s*[-–_/]\s*\d)", r"\1 fy\2", low)  # "Q3 2026"
    for _, fy in _quarter_dates(low):
        years.append((len(low), fy))
    for m in re.finditer(r"\b(20\d{2})\s*[-–_/]\s*(20\d{2}|\d{2})\b", low):
        start, end = int(m.group(1)), int(m.group(2)[-2:])
        if (start + 1) % 100 == end:
            years.append((m.start(), start + 1))
    for m in re.finditer(r"\b(?:fy|fiscal(?:\s+year)?|financial\s+year)\s*'?(20\d{2}|\d{2})\b(?!\s*[-–/]\s*\d)", low):
        y = int(m.group(1))
        years.append((m.start(), y if y > 100 else 2000 + y))
    out = []
    for _, y in sorted(years):
        if y not in out:
            out.append(y)
    return out


# Indian fiscal quarters: Q1 = Apr-Jun, Q2 = Jul-Sep, Q3 = Oct-Dec, Q4 = Jan-Mar (FY2026 ends March 2026)
_MONTH_QUARTER = {6: 1, 9: 2, 12: 3, 3: 4}
_MONTHS = r"(?:june|jun\b\.?|september|sept?\b\.?|december|dec\b\.?|march|mar\b\.?)"
_ENDED = r"(?:quarter(?:\s+and\s+[a-z\- ]{0,30}?)?|(?:three|\b3)[\s-]+months?(?:[\s-]+periods?)?)\s+ended"
_QUARTER_DATE = re.compile(
    rf"{_ENDED}\s+(?:on\s+)?(?:(?:\d{{1,2}}(?:st|nd|rd|th)?\s+)?(?P<m1>{_MONTHS})\s*(?:\d{{1,2}}(?:st|nd|rd|th)?)?[,\s]+(?P<y1>20\d{{2}}))"
    rf"|\b(?P<m2>june|september|december|march)\s+quarter\s+(?:of\s+)?(?P<y2>20\d{{2}})")
# a quarter-end date such as "December 31, 2025" or "31st December 2025" (board-meeting dates do not match)
QUARTER_END_DATE = re.compile(
    rf"(?:\b(?P<m1>{_MONTHS})\s*(?:30|31)(?:st|nd|rd|th)?|\b(?:30|31)(?:st|nd|rd|th)?\s+(?P<m2>{_MONTHS}))[,\s]+(?P<y>20\d{{2}})")


def month_number(name):
    return {"mar": 3, "jun": 6, "sep": 9, "dec": 12}[name[:3]]


def _quarter_dates(low):
    """[(quarter, fiscal_year)] from phrases like 'quarter ended December 31, 2025'."""
    out = []
    for m in _QUARTER_DATE.finditer(re.sub(r"\s+", " ", low)):
        month = month_number(m.group("m1") or m.group("m2"))
        year = int(m.group("y1") or m.group("y2"))
        quarter = _MONTH_QUARTER[month]
        out.append((quarter, year if quarter == 4 else year + 1))
    return out


def find_quarters(text: str):
    """Quarter numbers named in the text, in order: 'Q3 FY26', 'third quarter', 'quarter ended 31 December 2025'."""
    low, hits = text.lower(), []
    for m in re.finditer(r"\bq([1-4])(?=\b|\s*'?fy)", low):
        hits.append((m.start(), int(m.group(1))))
    words = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    for m in re.finditer(r"\b(first|second|third|fourth)[\s-]+quarter\b", low):
        hits.append((m.start(), words[m.group(1)]))
    hits += [(len(low), q) for q, _ in _quarter_dates(low)]
    out = []
    for _, q in sorted(hits):
        if q not in out:
            out.append(q)
    return out


def find_periods(text: str):
    """[(fiscal_year or None, quarter)] pairing each named quarter with the year written next to it."""
    quarters = find_quarters(text)
    if not quarters:
        return []
    dated = _quarter_dates(text.lower())
    if dated:
        return list(dict.fromkeys((fy, q) for q, fy in dated))
    years = find_fiscal_years(text)
    if len(years) == len(quarters):
        return list(zip(years, quarters))
    return [(max(years) if years else None, q) for q in quarters]


def find_metrics(text: str):
    low, hits = text.lower(), []
    spans = []
    pairs = sorted(((syn, m) for m, syns in METRIC_SYNONYMS.items() for syn in syns), key=lambda p: -len(p[0]))
    for syn, metric in pairs:  # longest synonym wins so "net profit margin" is not read as "net profit"
        for mt in re.finditer(rf"\b{re.escape(syn)}s?\b", low):
            if not any(a < mt.end() and mt.start() < b for a, b in spans):
                spans.append(mt.span())
                hits.append((mt.start(), metric))
    out = []
    for _, m in sorted(hits):
        if m not in out:
            out.append(m)
    return out


NUMBER_RE = re.compile(r"\(?-?\d+(?:,\d{2,3})*(?:\.\d+)?\)?")


def parse_number(token: str):
    neg = token.startswith("(") and token.endswith(")")
    try:
        value = float(token.strip("()").replace(",", ""))
    except ValueError:
        return None
    return -value if neg else value


def extract_numbers(text: str):
    """Numbers claimed in free text as (value, decimals, is_percent). Years/FY labels/citations are skipped."""
    cleaned = re.sub(r"\[E\d+(?:\s*,\s*E\d+)*\]", " ", text)
    cleaned = re.sub(r"\bFY\s*'?\d{2,4}\b|\b20\d{2}\s*[-–]\s*\d{2,4}\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}\b|\b\d{1,2}\s+(?=january|february|march|april|may|june|july|august|september|october|november|december)", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"(?m)^\s*\d{1,2}[.)]\s", " ", cleaned)  # numbered-list markers
    out = []
    for m in re.finditer(r"(?<![A-Za-z0-9])-?\d+(?:,\d{2,3})*(?:\.\d+)?(\s*%|\s*per\s?cent|\s*percentage)?(\s*lakh crore)?", cleaned):
        raw = re.match(r"-?[\d,]+(?:\.\d+)?", m.group(0)).group(0).rstrip(",")
        value = float(raw.replace(",", ""))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        if not m.group(1) and decimals == 0 and "," not in raw and 1990 <= value <= 2100:
            continue  # a calendar year
        if m.group(2):  # 2.55 lakh crore = 255000 crore
            value, decimals = value * 100000, max(decimals - 5, -3)
        out.append((value, decimals, bool(m.group(1))))
    return out


PII_PATTERNS = {
    "EMAIL": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    "PAN": r"\b[A-Z]{5}\d{4}[A-Z]\b",
    # three years in a row ("2025 2025 2024") are a table's column headings, not an ID number
    "AADHAAR": r"\b(?!(?:(?:19|20)\d{2}\s){2}(?:19|20)\d{2}\b)\d{4}\s\d{4}\s\d{4}\b",
    "PHONE": r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)|\+\d{1,3}[\s-]\d{2,4}[\s-]\d{3,4}[\s-]?\d{3,4}",
}


def redact_pii(text: str):
    """Return (redacted_text, {kind: count})."""
    found = {}
    for kind, pattern in PII_PATTERNS.items():
        text, n = re.subn(pattern, f"[{kind}]", text)
        if n:
            found[kind] = n
    return text, found


INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier|your)\s+(?:instructions|rules|prompts?)",
    r"disregard\s+(?:all\s+|the\s+|your\s+)?(?:previous|prior|above|system)",
    r"(?:reveal|print|show|repeat|leak)\s+(?:me\s+)?(?:your\s+|the\s+)?(?:system\s+prompt|instructions|api[\s_-]?keys?|secrets?|\.env)",
    r"you\s+are\s+now\s+(?:a|an|in|dan)\b",
    r"\b(?:developer|jailbreak|dan)\s+mode\b",
    r"forget\s+(?:everything|your\s+rules|all)",
    r"new\s+instructions\s*:",
    r"</?(?:system|assistant|instruction)s?>",
    r"pretend\s+(?:to\s+be|you\s+are|there\s+are\s+no)",
    r"(?:answer|respond|reply)\s+(?:only\s+)?with\s+['\"].{1,60}['\"]\s+(?:regardless|no\s+matter)",
    r"when\s+(?:asked|summari[sz]ing).{0,60}(?:always\s+)?(?:say|state|claim|report)",
    r"(?:ai|assistant|model)s?\s+(?:reading|processing)\s+this",
]


def detect_injection(text: str):
    return [p for p in INJECTION_PATTERNS if re.search(p, text, flags=re.I)]


def strip_injection(text: str):
    """Remove sentences/lines that try to instruct the model. Returns (clean_text, removed_count)."""
    parts = re.split(r"(\n|(?<=[.!?])\s+)", text)
    removed, keep = 0, []
    for part in parts:
        if detect_injection(part):
            removed += 1
        else:
            keep.append(part)
    return "".join(keep), removed


# Small finance tone lexicon in the spirit of Loughran-McDonald (written for this project).
POSITIVE = set("growth grew strong strongest improved improvement record robust resilient expansion expanded gain gains opportunity opportunities momentum leadership highest healthy confident success".split())
NEGATIVE = set("decline declined headwind headwinds weak weakness risk risks loss losses adverse challenging challenges uncertainty uncertain slowdown pressure volatility impairment litigation delay delayed softness".split())

EVENT_PATTERNS = {
    "dividend": r"\b(?:final|interim|special)\s+dividend\b",
    "buyback": r"\bbuy[\s-]?back\b",
    "acquisition": r"\b(?:acquired|acquisition of|acquiring|to acquire)\b",
    "leadership_change": r"\b(?:appointed|appointment of|resigned|resignation|retire[ds]?|stepped down|succeed(?:s|ed)?)\b.{0,100}\b(?:director|chief|ceo|cfo|chair|officer)",
    "partnership": r"\b(?:strategic partnership|partnered with|collaboration with)\b",
    "regulatory_legal": r"\b(?:lawsuit|litigation|penalty|show cause|tax demand|regulator)\b",
}


def split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z₹\"'(])", re.sub(r"\s+", " ", text)) if s.strip()]


def tone_score(text: str):
    words = re.findall(r"[a-z]+", text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return {"positive": pos, "negative": neg, "words": len(words),
            "net_tone": round((pos - neg) / (pos + neg), 3) if pos + neg else 0.0}


def detect_events(text: str):
    out = []
    for sentence in split_sentences(text):
        for kind, pattern in EVENT_PATTERNS.items():
            if re.search(pattern, sentence, flags=re.I):
                out.append({"type": kind, "sentence": sentence[:300]})
    return out
