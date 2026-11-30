"""
FILE: equitypulse/facts.py
WHAT IT DOES: Information extraction. Reads financial-statement and highlight lines such as
  "Revenue from operations 2.16 1,62,990 1,53,670" and stores them as structured facts
  (company, fiscal year, metric, value, unit, source page). The small LLM then never has to read
  numbers out of a raw table or do arithmetic itself.
FLOW POSITION: Data preparation, step 2 (after ingest.py).
READS: pages from ingest.py        WRITES: data/index/facts.json
"""
import re

from . import nlp
from .ingest import is_primary_statement

# metric -> (regex for the line label, unit kind)
LINE_ITEMS = {
    "revenue": (r"^(?:revenue from operations|revenues?)\b", "money"),
    "other_income": (r"^other income\b(?!\s*,?\s*net of)", "money"),
    "net_profit": (r"^(?:net )?profit for the (?:year|period)\b|^net profit\b(?!\s*margin)|^profit after tax\b", "money"),
    "total_assets": (r"^total assets\b", "money"),
    "total_equity": (r"^total equity\b(?!\s+(?:and|attributable))", "money"),
    "employee_cost": (r"^employee (?:benefit expenses?|benefits? expenses?|costs?)\b", "money"),
    "operating_cash_flow": (r"^net cash (?:flows? )?(?:generated (?:from|by)|provided by|from) operating activities\b", "money"),
    "free_cash_flow": (r"^free cash flows?\b", "money"),
    "operating_margin": (r"^operating (?:profit )?margin\b", "percent"),
    "net_margin": (r"^net (?:profit )?margin\b", "percent"),
    # TCS: "Earnings per equity share:- Basic and diluted"; Infosys: "Basic (in ₹ per share)". A "$" line is not matched.
    "eps": (r"^(?:basic(?: and diluted)? earnings per (?:equity )?share\b|earnings per (?:equity )?share[\s:\-–—]*basic\b|basic eps\b|"
            r"basic earnings? per (?:equity )?share\b|basic\s*\(\s*(?:in\s*)?(?:₹|`|rs\.?|inr)?\s*(?:per\s+(?:equity\s+)?share)?\s*\))", "per_share"),
    "dividend_per_share": (r"^(?:total )?dividend per (?:equity )?share\b", "per_share"),
    "headcount": (r"^(?:total )?(?:number of employees|employee headcount|headcount)\b", "count"),
}


# Only flow figures and per-share/ratio lines are safe to read from a quarterly filing
# (balance-sheet and cash-flow columns there are as-at or year-to-date, not one quarter).
QUARTER_METRICS = ("revenue", "other_income", "net_profit", "employee_cost", "eps", "dividend_per_share",
                   "operating_margin", "net_margin", "headcount")


# "Quarter ended" (Infosys), "Three month period ended" (TCS statutory results), "three-month periods ended"
QUARTER_HEADER = re.compile(r"quarter(?:\s+and\s+[a-z\- ]{0,30}?)?\s+ended|(?:three|\b3)[\s-]+months?(?:[\s-]+periods?)?\s+ended|for\s+the\s+quarter")
LONGER_HEADER = re.compile(r"(?:year|(?:six|nine|\b6|\b9)[\s-]+months?(?:[\s-]+periods?)?|half[- ]year)\s+ended")


def latest_column_first(page_head: str):
    """
    False when the header shows an older period before a newer one (IFRS press releases list the oldest
    quarter first). Reading their first column would report last year's figure as this quarter's.
    """
    dates = []
    for m in nlp.QUARTER_END_DATE.finditer(page_head):
        month = nlp.month_number(m.group("m1") or m.group("m2"))
        dates.append((int(m.group("y")), month))
    if dates and dates[0] < max(dates):
        return False
    for line in page_head.split("\n"):  # column years printed on their own line, e.g. "2025 2025 2024"
        if re.fullmatch(r"\s*(?:20\d{2}\*?\s+)+20\d{2}\*?\s*", line):
            years = [int(y) for y in re.findall(r"20\d{2}", line)]
            return years[0] == max(years)
    return True


def quarter_column_first(page_head: str):
    """True when the table's first columns are this quarter's (not year-to-date, full-year or an older quarter)."""
    quarter, longer = QUARTER_HEADER.search(page_head), LONGER_HEADER.search(page_head)
    return bool(quarter) and (not longer or quarter.start() < longer.start()) and latest_column_first(page_head)


# "As at March 31, 2024 As at March 31, 2025": the IFRS statements (Wipro) list the OLDEST year first
ANNUAL_HEADER = re.compile(r"(?:as at|year ended)\s+march\s+31,?\s*20\d\d\s+(?:as at|year ended)\s+march\s+31")


def oldest_first_years(page_head: str):
    """The column years, when an annual table lists the oldest first; otherwise None."""
    flat = " ".join(page_head.split())
    if not ANNUAL_HEADER.search(flat):
        return None
    years = [int(y) for y in re.findall(r"march\s+31,?\s*(20\d\d)", flat)]
    ordered = years[:1]
    for year in years[1:]:
        if year != ordered[-1] + 1:  # the repeated year of the US dollar column ends the run
            break
        ordered.append(year)
    return ordered if len(ordered) > 1 else None


def detect_unit(text: str):
    low = text.lower()
    if re.search(r"(?:₹|`|rs\.?|inr)\s*(?:in\s+)?crore|in\s*(?:₹|`|rs\.?)?\s*crores?|\(\s*₹\s*crore", low):
        return "INR crore"
    if re.search(r"(?:₹|`|rs\.?|inr)\s*(?:in\s+)?million|in\s*(?:₹|`)?\s*millions?|millions of (?:₹|`|inr|indian rupees)", low):
        return "INR million"
    if re.search(r"(?:us\$|usd|\$)\s*(?:in\s+)?million|in\s+(?:us\s*)?\$\s*million|millions of (?:us ?\$|\$|usd)", low):
        return "USD million"
    return None


def parse_line(line: str, kind: str):
    """Return the numeric columns that follow the label, with note references removed."""
    tail = re.sub(r"^[^\d(]+", "", line.strip())
    tail = re.sub(r"(?<=\d),\s+(?=\d)", ",", tail)  # "1, 59, 629"
    if kind == "per_share" and re.search(r"\d\.\d\d", tail):  # drop a note number in front of the amounts
        amounts = re.findall(r"\(?-?\d[\d,]*\.\d+\)?", tail)
        # "Basic (₹) 2.23 64.50 63.39": a note number like 2.23 is itself a decimal
        if len(amounts) == 3 and re.fullmatch(r"\d\.\d{1,2}", amounts[0]) and float(amounts[0]) * 3 < float(amounts[1].strip("()").replace(",", "")):
            amounts = amounts[1:]
        tail = " ".join(amounts)
    tokens = re.findall(r"(?<![\w.])\(?-?\d[\d,]*(?:\.\d+)?\)?%?", tail)
    if kind == "money":  # money columns are large; drop note numbers like 12 or 2.16
        tokens = [t for t in tokens if "," in t or len(t.strip("()%").split(".")[0]) >= 3]
    values = [nlp.parse_number(t.rstrip("%")) for t in tokens]
    values = [v for v in values if v is not None]
    if kind == "percent":
        values = [v for v in values if -100 <= v <= 100]
    return values


def extract_facts(pages):
    """One best fact per (company, fy, period, metric).
    From a quarterly filing only the FIRST column (the filing's own quarter) is read. Consolidated statements win over standalone and narrative."""
    best = {}
    file_units = {}
    for p in pages:
        u = detect_unit(p["text"])
        if u:
            file_units.setdefault(p["file"], {}).setdefault(u, 0)
            file_units[p["file"]][u] += 1
    for p in pages:
        if not p["fy"]:
            continue
        low = p["text"].lower()
        period = p.get("period", "FY")
        if period != "FY" and not quarter_column_first(low[:1500]):
            continue
        page_unit = detect_unit(p["text"])
        default_unit = max(file_units.get(p["file"], {"INR crore": 1}).items(), key=lambda kv: kv[1])[0]
        consolidated = "consolidated" in low[:600]
        standalone = "standalone" in low[:600]
        primary = is_primary_statement(p["text"])
        reversed_years = oldest_first_years(low[:600]) if period == "FY" else None
        statement = bool(re.search(r"statement of profit and loss|balance sheet|statement of cash flows|statement of [a-z ]{0,40}financial results", low[:600]))
        # a long label can wrap: "Net cash generated from operating\nactivities 149,316 169,426"
        text = re.sub(r"(?im)^(net cash [^\d\n]*?)[ \t]*\n[ \t]*(?=[a-z])", r"\1 ", p["text"])
        for line in text.split("\n"):
            clean = re.sub(r"^\s*(?:[ivx]+\.|\d+\.|[A-Z]\.|[IVX]{1,5})\s+", "", line.strip())
            for metric, (pattern, kind) in LINE_ITEMS.items():
                if period != "FY" and metric not in QUARTER_METRICS:
                    continue
                labelled = re.match(pattern, clean, flags=re.I)
                if metric == "eps" and primary and not labelled:  # "Basic 54.28 48.00" under an EPS heading
                    labelled = re.match(r"^basic\s+(?=\d+\.\d\d\b)", clean, flags=re.I)
                if not labelled or len(clean) > 140:
                    continue
                values = parse_line(clean, kind)
                # Statement rows carry current + previous year. Prose with one number is too ambiguous.
                if not values or (len(values) < 2 and kind in ("money", "percent")) or len(values) > (6 if period == "FY" else 8):
                    continue
                # reject lines that cannot be the figure: years, note numbers, ratios of something else
                if kind == "percent" and (not consolidated or not 1 <= values[0] <= 60):
                    continue
                if metric == "headcount" and (values[0] < 1000 or 1990 <= values[0] <= 2100):
                    continue
                if kind == "percent" and len(values) > 2:  # standalone and consolidated side by side: unclear which
                    continue
                if metric == "dividend_per_share" and (values[0] <= 0 or re.search(r"\d \d+ ?\. \d", clean)):  # broken digits
                    continue
                if metric in ("revenue", "total_assets", "total_equity", "employee_cost", "free_cash_flow") and values[0] < 1000:
                    continue
                score = 3 * consolidated - 4 * standalone + 3 * statement + (p["section"] != "sustainability") + 8 * primary
                # Wipro prints consolidated statements twice; prefer Ind AS (as the other companies use) over IFRS
                score -= 3 * ("under ifrs" in low[:600] or oldest_first_years(low[:600]) is not None)
                score += 1 if len(values) == 2 else 0
                unit = {"percent": "%", "per_share": "INR per share", "count": "employees"}.get(kind, page_unit or default_unit)
                columns = [(p["fy"], values[0])]
                if len(values) > 1 and period == "FY":
                    columns.append((p["fy"] - 1, values[1]))
                if reversed_years and len(values) >= len(reversed_years):
                    columns = list(zip(reversed_years, values))
                for fy, value in columns:
                    # the report of the year itself outranks a later comparative column on equal score
                    rank = (score, fy == p["fy"])
                    key = (p["company"], fy, period, metric)
                    if key not in best or rank > best[key]["_rank"]:
                        best[key] = {"company": p["company"], "fy": fy, "period": period, "metric": metric, "value": value, "unit": unit,
                                     "file": p["file"], "page": p["page"], "line": clean, "_rank": rank}
    return [{k: v for k, v in f.items() if k != "_rank"} for f in best.values()]
