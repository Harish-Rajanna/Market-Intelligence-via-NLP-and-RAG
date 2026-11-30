"""
FILE: equitypulse/tools.py
WHAT IT DOES: The financial tools the Executor can call. All arithmetic happens here in Python,
  never inside the language model. Every tool returns {"evidence": [...], "values": {...}, "note": str}.
    1. search_filings   hybrid RAG over the reports
    2. lookup_metric    structured figure for company + year
    3. growth           year-on-year change and CAGR
    4. compare          one metric across companies
    5. margin           profit / revenue ratios
    6. calculator       safe arithmetic on an expression
    7. tone             management-commentary tone across years
    8. events           dividends, buybacks, acquisitions, leadership changes ...
FLOW POSITION: Called by the Executor in agents.py.
READS: the HybridIndex (chunks + facts)      WRITES: nothing
"""
import ast
import operator
import re

from . import nlp

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Pow: operator.pow}


class ToolError(ValueError):
    pass


# Annual reports word these topics differently from the way people ask about them. A second search uses the
# report's wording and prefers the sections where the topic is normally covered: (trigger, query, sections).
TOPIC_SEARCHES = (
    (r"\baudit(?:ed|or|ors)?\b", "statutory auditors Chartered Accountants have audited the financial statements",
     ("board_report", "governance")),
    (r"\brisks?\b", "principal risks description and risk mitigation", ("risk", "mdna")),
    (r"(?=.*\b(?:reasons?|drivers?|drove|why|explain\w*)\b)(?=.*\b(?:revenue|growth|performance|margin)\b)",
     "management discussion and analysis revenue growth by business segment", ("mdna", "letter", "board_report")),
    (r"\bacqui(?:re|red|res|ring|sitions?)\b", "acquisitions during the financial year the company acquired",
     ("mdna", "letter", "board_report")),
)

ROLE_TITLES = {
    "ceo": r"Chief Executive(?: Officer)?|CEO", "chief executive": r"Chief Executive(?: Officer)?|CEO",
    "cfo": r"Chief Financial Officer|CFO", "chief financial": r"Chief Financial Officer|CFO",
    "coo": r"Chief Operating Officer|COO", "chief operating": r"Chief Operating Officer|COO",
    "cto": r"Chief Technology Officer|CTO", "chief technology": r"Chief Technology Officer|CTO",
    "managing director": r"Managing Director", "chair": r"Chair(?:man|person|woman)?",
    "company secretary": r"Company Secretary",
}
ROLE_LABELS = {r"Chief Executive(?: Officer)?|CEO": "Chief Executive Officer", r"Chief Financial Officer|CFO": "Chief Financial Officer",
               r"Chief Operating Officer|COO": "Chief Operating Officer", r"Chief Technology Officer|CTO": "Chief Technology Officer",
               r"Managing Director": "Managing Director", r"Chair(?:man|person|woman)?": "Chair",
               r"Company Secretary": "Company Secretary"}
# a person's name: "Salil Parekh", "C Vijayakumar", "K. Krithivasan"
NAME = r"(?:(?:[A-Z]\.? ){1,2}[A-Z][a-z]+(?: [A-Z][a-z]+)?|[A-Z][a-z]+(?: [A-Z]\.?)?(?: [A-Z][a-z]+){1,2})"
NOT_NAMES = set("Chief Executive Officer Managing Director Board Company Chairman Chairperson Chair The Our Your From "
                "Message Committee Independent Whole Time Financial President Secretary Limited Annual Report Senior "
                "Management Key Personnel Group Global Founder Leadership Team Letter Dear Operating Technology "
                "Non Vice Head Member Members Corporate Integrated Statutory Statements Directors Officers Partner".split())


def find_role_holder(chunks, title, limit=3):
    """
    (name, passages) for the person printed beside the job title; passages is [] if nobody is.
    name is "" unless the reports say it clearly and consistently: no name is better than a wrong one.
    """
    middle = r"(?: ?(?:Managing|Executive|Whole.?time) Director(?: ?(?:and|&))?)?"
    # "Title, Name" is not read: in a list ("A, Chief Executive Officer, B, ...") the comma points at the next person
    patterns = (rf"\b({NAME})(?P<mark> ?[,(\-–])? ?{middle} ?(?:{title})\b",
                rf"\b(?:{title})(?: ?(?:and|&) ?Managing Director)?(?P<mark> ?:) ?(?:Mr\.? |Ms\.? |Dr\.? )?({NAME})")
    found = {}  # surname -> [(clearly written, chunk, full name)]
    for c in chunks:
        text = re.sub(r"\s+", " ", c["text"].partition("\n")[2] or c["text"])
        text = re.sub(r"(?<=[a-z])(?=(?:Managing|Chief) )", " ", text)  # "Mohit JoshiManaging Director"
        for pattern in patterns:
            for m in re.finditer(pattern, text):
                if re.search(r"\b(?:former|erstwhile|previous|outgoing|ex)\b", text[max(0, m.start() - 40):m.end()], re.I):
                    continue
                name = next(g for g in m.groups() if g and re.fullmatch(NAME, g))
                words = [w for w in re.sub(r"\b(?:Mr|Ms|Mrs|Dr)\b\.?", "", name).split() if w not in NOT_NAMES]
                if len(words) >= 2:
                    # "Name, Title" or "Mr. Name Title" is reliable; columns of a signature block often are not
                    clear = bool(m.group("mark") or re.search(r"\b(?:Mr|Ms|Mrs|Dr)\b\.? ?$", text[:m.start() + 4]))
                    found.setdefault(words[-1], []).append((clear, c, " ".join(words)))
    if not found:
        return "", []
    clear_count = {s: len({h[1]["page"] for h in hits if h[0]}) for s, hits in found.items()}  # pages, not repeats
    surname = max(found, key=lambda s: (clear_count[s], len(found[s])))
    best = found[surname]
    ordered = sorted(best, key=lambda h: (not h[0], h[1]["section"] not in ("board_report", "letter", "governance"),
                                          h[1]["page"]))
    runner_up = max((n for s, n in clear_count.items() if s != surname), default=0)
    names = [h[2] for h in best if h[0]]
    name = max(sorted(set(names)), key=names.count) if clear_count[surname] >= max(2, 2 * runner_up) else ""
    return name, list({h[1]["chunk_id"]: h[1] for h in ordered}.values())[:limit]


def safe_eval(expression: str) -> float:
    """Arithmetic only: no names, no calls, bounded size. Never uses eval()."""
    if len(expression) > 200:
        raise ToolError("expression too long")

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 10 or abs(left) > 1e9):
                raise ToolError("exponent too large")
            return OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.operand))
        raise ToolError("only numbers and + - * / ** ( ) are allowed")

    try:
        return float(walk(ast.parse(expression.replace(",", ""), mode="eval").body))
    except (SyntaxError, ZeroDivisionError) as e:
        raise ToolError(f"cannot evaluate: {e}")


def quarter_number(value):
    """Accept 3, "3" or "Q3" from a model; None means the full year."""
    if value in (None, "", 0, "FY"):
        return None
    m = re.fullmatch(r"\s*[Qq]?([1-4])\s*", str(value))
    if not m:
        raise ToolError(f"quarter must be 1 to 4, not {value!r}")
    return int(m.group(1))


def period_label(fy, quarter=None):
    return f"Q{quarter} FY{fy}" if quarter else f"FY{fy}"


class Toolbox:
    def __init__(self, index, retrieval_mode="hybrid_rerank"):
        self.index = index
        self.mode = retrieval_mode
        self.facts = {(f["company"], f["fy"], f.get("period", "FY"), f["metric"]): f for f in index.facts}

    # ---- helpers -------------------------------------------------------
    def _canonical(self, name):
        """Map a model's spelling ("Tech Mahindra", "Infosys Limited") to the loaded company name."""
        if not isinstance(name, str) or name in self.index.companies:
            return name
        key = re.sub(r"\s+(?:limited|ltd)\.?$", "", name.strip().lower())
        for company in self.index.companies:
            if key.replace(" ", "") == company.lower() or key in nlp.COMPANY_ALIASES.get(company, []):
                return company
        return name  # unknown: _require_company reports it

    def _require_company(self, company):
        if company not in self.index.companies:
            raise ToolError(f"no documents for company '{company}'. Available: {', '.join(self.index.companies)}")

    def _fact(self, company, fy, metric, quarter=None):
        self._require_company(company)
        fact = self.facts.get((company, int(fy), f"Q{quarter}" if quarter else "FY", metric))
        if not fact:
            raise ToolError(f"no structured figure for {company} {period_label(fy, quarter)} {metric}")
        return fact

    @staticmethod
    def _fact_evidence(f):
        period = f.get("period", "FY")
        quarter = None if period == "FY" else int(period[1])
        return {"company": f["company"], "fy": f["fy"], "period": period, "file": f["file"], "page": f["page"],
                "text": f"{f['company']} {period_label(f['fy'], quarter)} {f['metric']} = {f['value']:,} {f['unit']} "
                        f"(report line: {f['line']})"}

    def latest_year(self, company, quarter=None):
        period = f"Q{quarter}" if quarter else "FY"
        years = [fy for c, fy, p, _ in self.facts if c == company and p == period]
        if not years:
            years = ([fy for fy, q in self.index.quarters(company) if q == quarter] if quarter
                     else self.index.annual_years(company))
        if not years:
            raise ToolError(f"no {'Q%d ' % quarter if quarter else ''}documents for company '{company}'")
        return max(years)

    # ---- tools ---------------------------------------------------------
    def search_filings(self, query: str, company=None, fy=None, k=4, quarter=None):
        if company:
            self._require_company(company)
        quarter = quarter_number(quarter)
        k = min(int(k), 6)
        hits = self.index.search(query, k=k, company=company, fy=fy, mode=self.mode, quarter=quarter)
        topic = next((t for t in TOPIC_SEARCHES if re.search(t[0], str(query), re.I)), None)
        if topic and company:
            wider = self.index.search(f"{company} {topic[1]}", k=20, company=company, fy=fy, mode=self.mode,
                                      quarter=quarter)
            wider.sort(key=lambda c: c["section"] not in topic[2])  # stable: keeps the ranking within each group
            mixed = [c for pair in zip(wider, hits) for c in pair] + hits
            hits = list({c["chunk_id"]: c for c in mixed}.values())[:6]
        if not hits:
            raise ToolError("search returned nothing for that company/period")
        return {"evidence": hits, "values": {}, "note": f"{len(hits)} passages"}

    def role_lookup(self, company, role, fy=None, quarter=None):
        """Who holds a job title: the passages that print a name beside it."""
        company = self._canonical(company)
        self._require_company(company)
        title = ROLE_TITLES.get(str(role).lower())
        if not title:
            raise ToolError(f"unknown role '{role}'")
        quarter = quarter_number(quarter)
        fy = int(fy or self.latest_year(company, quarter))
        name, hits = find_role_holder(self._period_chunks(company, fy, quarter), title)
        if not hits:
            raise ToolError(f"no name found beside the title for {company} {period_label(fy, quarter)}")
        label = f"{company} {period_label(fy, quarter)}"
        note = (f"{label}: the name printed beside the title '{ROLE_LABELS[title]}' is {name} (see the first passages)"
                if name else f"{label}: {len(hits)} passages mention the title '{ROLE_LABELS[title]}'")
        return {"evidence": hits, "values": {}, "note": note}

    def lookup_metric(self, company, metric, fy=None, quarter=None):
        quarter = quarter_number(quarter)
        fy = fy or self.latest_year(company, quarter)
        f = self._fact(company, fy, metric, quarter)
        label = f"{company} {period_label(fy, quarter)} {metric}"
        return {"evidence": [self._fact_evidence(f)], "values": {label: f["value"]},
                "note": f"{label}: {f['value']:,} {f['unit']}"}

    def growth(self, company, metric, fy_from=None, fy_to=None, quarter=None, quarter_from=None):
        """Annual change; or quarterly: same quarter a year earlier by default, any quarter with quarter_from."""
        quarter, quarter_from = quarter_number(quarter), quarter_number(quarter_from)
        if quarter_from and not quarter:
            raise ToolError("quarter_from needs quarter")
        quarter_from = quarter_from or quarter
        fy_to = int(fy_to or self.latest_year(company, quarter))
        default_from = fy_to - 1
        if quarter and quarter_from != quarter:  # sequential: the nearest earlier such quarter
            default_from = fy_to if quarter_from < quarter else fy_to - 1
        start = (int(fy_from or default_from), quarter_from or 0)
        end = (fy_to, quarter or 0)
        if start > end:
            start, end = end, start
        if start == end:
            start = (start[0] - 1, start[1])
        (y0, q0), (y1, q1) = start, end
        a, b = self._fact(company, y0, metric, q0 or None), self._fact(company, y1, metric, q1 or None)
        if a["unit"] != b["unit"]:
            raise ToolError(f"unit mismatch: {a['unit']} vs {b['unit']}")
        la, lb = period_label(y0, q0 or None), period_label(y1, q1 or None)
        diff = b["value"] - a["value"]
        values = {f"{company} {la} {metric}": a["value"], f"{company} {lb} {metric}": b["value"], "change": round(diff, 2)}
        note = f"{company} {metric}: {la} {a['value']:,} -> {lb} {b['value']:,} {b['unit']}; change {diff:,.2f}"
        if a["unit"] == "%":
            note += " percentage points"
        elif a["value"]:
            pct = diff / abs(a["value"]) * 100
            values["growth_percent"] = round(pct, 2)
            note += f"; growth {pct:.2f}%"
            n = y1 - y0
            if not quarter and n > 1 and a["value"] > 0 and b["value"] > 0:
                cagr = ((b["value"] / a["value"]) ** (1 / n) - 1) * 100
                values["cagr_percent"] = round(cagr, 2)
                note += f"; CAGR {cagr:.2f}%"
        return {"evidence": [self._fact_evidence(a), self._fact_evidence(b)], "values": values, "note": note}

    def margin(self, company, kind="net_margin", fy=None, quarter=None):
        quarter = quarter_number(quarter)
        fy = int(fy or self.latest_year(company, quarter))
        period = f"Q{quarter}" if quarter else "FY"
        if (company, fy, period, kind) in self.facts:  # prefer the figure the company itself reports
            return self.lookup_metric(company, kind, fy, quarter)
        if kind != "net_margin":
            raise ToolError(f"{kind} is not reported in the extracted figures and cannot be derived safely")
        p, r = self._fact(company, fy, "net_profit", quarter), self._fact(company, fy, "revenue", quarter)
        if p["unit"] != r["unit"] or not r["value"]:
            raise ToolError("cannot compute margin: unit mismatch or zero revenue")
        m = round(p["value"] / r["value"] * 100, 2)
        label = f"{company} {period_label(fy, quarter)}"
        return {"evidence": [self._fact_evidence(p), self._fact_evidence(r)], "values": {f"{label} net_margin": m},
                "note": f"{label} net margin (computed) = {p['value']:,} / {r['value']:,} = {m}%"}

    def compare(self, companies, metric, fy=None, quarter=None):
        quarter = quarter_number(quarter)
        period = f"Q{quarter}" if quarter else "FY"
        rows, evidence, values, units = [], [], {}, set()
        if fy is None:  # latest year that every company has
            common = set.intersection(*[{y for c, y, p, m in self.facts
                                         if c == co and p == period and m in (metric, "net_profit")} for co in companies])
            if not common:
                raise ToolError("no common period across companies for this metric")
            fy = max(common)
        for company in companies:
            r = (self.margin(company, metric, fy, quarter) if metric in ("net_margin", "operating_margin")
                 else self.lookup_metric(company, metric, fy, quarter))
            value = next(iter(r["values"].values()))
            values.update(r["values"])
            evidence += r["evidence"]
            rows.append((company, value))
            f = self.facts.get((company, int(fy), period, metric))
            units.add(f["unit"] if f else "%")
        converted = ""
        if units == {"INR crore", "INR million"}:  # 1 crore = 10 million
            million = {c for c, _ in rows if self.facts[(c, int(fy), period, metric)]["unit"] == "INR million"}
            rows = [(c, round(v / 10, 1) if c in million else v) for c, v in rows]
            values.update({f"{c} {period_label(fy, quarter)} {metric} in INR crore": v for c, v in rows})
            # the cited passage must show the converted figure too, or a reader cannot check it against the answer
            converted_values = dict(rows)
            evidence = [dict(e, text=f"{e['text']} Equal to {converted_values[e['company']]:,} INR crore.")
                        if e["company"] in million else e for e in evidence]
            units = {"INR crore"}
            converted = f" Converted from INR million to INR crore (1 crore = 10 million): {', '.join(sorted(million))}."
        if len(units) > 1:
            raise ToolError(f"companies report in different units ({', '.join(units)}); not compared")
        rows.sort(key=lambda x: -x[1])
        diff = round(rows[0][1] - rows[-1][1], 2)
        values["difference"] = diff
        note = (f"{period_label(fy, quarter)} {metric}: " + ", ".join(f"{c} {v:,}" for c, v in rows) +
                f" ({units.pop()}). {rows[0][0]} is higher than {rows[-1][0]} by {diff:,}." + converted)
        return {"evidence": evidence, "values": values, "note": note}

    def calculator(self, expression):
        result = round(safe_eval(str(expression)), 4)
        return {"evidence": [], "values": {"result": result}, "note": f"{expression} = {result:,}"}

    def _period_chunks(self, company, fy, quarter=None):
        period = f"Q{quarter}" if quarter else "FY"
        return [c for c in self.index.chunks
                if c["company"] == company and c["fy"] == fy and c.get("period", "FY") == period]

    def tone(self, company, years=None, quarter=None):
        self._require_company(company)
        quarter = quarter_number(quarter)
        if years:
            years = [int(y) for y in years]
        elif quarter:
            years = [fy for fy, q in self.index.quarters(company) if q == quarter][-3:]
        else:
            years = self.index.annual_years(company)[-3:]
        values, lines, evidence = {}, [], []
        for fy in years:
            everything = self._period_chunks(company, fy, quarter)
            chunks = [c for c in everything if c["section"] in ("letter", "mdna", "risk", "board_report")] or everything
            if not chunks:
                continue
            t = nlp.tone_score(" ".join(c["text"] for c in chunks))
            label = period_label(fy, quarter)
            values[f"{company} {label} net_tone"] = t["net_tone"]
            lines.append(f"{label}: net tone {t['net_tone']} ({t['positive']} positive / {t['negative']} cautionary words)")
            best = max(chunks, key=lambda c: nlp.tone_score(c["text"])["positive"] + nlp.tone_score(c["text"])["negative"])
            evidence.append(best)
        if not lines:
            raise ToolError("no commentary found for those periods")
        return {"evidence": evidence, "values": values, "note": f"{company} management tone (lexicon score, -1 to 1). " + "; ".join(lines)}

    def events(self, company, event_type=None, fy=None, quarter=None):
        self._require_company(company)
        quarter = quarter_number(quarter)
        fy = int(fy or self.latest_year(company, quarter))
        found, seen = [], set()
        for c in self._period_chunks(company, fy, quarter):
            first, _, rest = c["text"].partition("\n")
            body = rest if first.startswith(f"{company} | ") else c["text"]  # drop the chunk header line
            for e in nlp.detect_events(body):
                key = e["sentence"][:80].lower()
                if (event_type in (None, e["type"])) and key not in seen:
                    seen.add(key)
                    found.append((e, c))
        if not found:
            raise ToolError(f"no {event_type or 'corporate'} events detected for {company} {period_label(fy, quarter)}")
        # acquisitions: sentences naming the target come before accounting policy text ("assets acquired ...")
        named = r"\b(?:[Ww]e|[Cc]ompany) (?:also |has )?(?:acquired|completed the acquisition of) [A-Z]|\b(?:acquired|acquisition of|acquiring) [A-Z][a-z]{3,}"
        found.sort(key=lambda x: (x[0]["type"] == "acquisition" and not re.search(named, x[0]["sentence"]),
                                  x[1]["section"] not in ("letter", "board_report", "mdna"),
                                  -sum(ch.isdigit() for ch in x[0]["sentence"])))
        top = found[:5]
        evidence = [dict(c, text=f"[{e['type']}] {e['sentence']}") for e, c in top]
        return {"evidence": evidence, "values": {}, "note": f"{len(found)} event sentences detected; showing {len(top)}"}

    def run(self, name, args):
        allowed = ("search_filings", "lookup_metric", "growth", "margin", "compare", "calculator", "tone", "events",
                   "role_lookup")
        if name not in allowed:
            raise ToolError(f"unknown tool '{name}'")
        args = dict(args)
        if "company" in args:
            args["company"] = self._canonical(args["company"])
        if isinstance(args.get("companies"), list):
            args["companies"] = [self._canonical(c) for c in args["companies"]]
        try:
            return getattr(self, name)(**args)
        except TypeError as e:
            raise ToolError(f"bad arguments for {name}: {e}")
