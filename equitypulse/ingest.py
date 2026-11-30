"""
FILE: equitypulse/ingest.py
WHAT IT DOES: Turns your annual reports (PDF, ZIP containing PDF, or TXT) into a clean corpus:
  1. read each page as one "document"
  2. detect company, fiscal year and section
  3. redact PII and strip planted instructions (indirect prompt injection)
  4. split pages into chunks (three strategies, compared in the chunking experiment)
FLOW POSITION: Data preparation, step 1. Followed by facts.py and index.py.
READS: data/annual/*        WRITES: data/index/pages.jsonl, data/index/manifest.json
"""
import io
import json
import re
import zipfile
from pathlib import Path

from . import nlp

MAX_PAGES = 6000  # most pages kept in the corpus; override with EP_MAX_PAGES

# Some PDF fonts (TCS FY2025) store digits and punctuation as other characters: U+03EC..U+03F5 are 0..9
GLYPHS = {**{0x3EC + n: str(n) for n in range(10)}, 0x357: ":", 0x358: ".", 0x36C: "/"}

STATEMENT_TITLE = re.compile(r"consolidated (?:balance sheet|statements? of (?:profit and loss|cash flows?|financial position|income\b))", re.I)
IFRS_COLUMNS = re.compile(r"^[\s\d]*notes (?:as at|year ended) march", re.I)


def is_primary_statement(text: str) -> bool:
    """
    A consolidated balance sheet, profit and loss or cash flow page: the title is at the top or, as PDF
    extraction often puts it, at the very end. Also the IFRS pages that start with their column header.
    """
    flat = " ".join(text.split())
    return bool(STATEMENT_TITLE.search(flat[:400]) or STATEMENT_TITLE.search(flat[-200:]) or IFRS_COLUMNS.search(flat[:200]))


def select_pages(pages, limit):
    """
    Share the cap evenly between reports, so that no company is dropped. Inside a report the consolidated
    statements and the pages with extracted figures come first, then the sections in turn.
    """
    weight = {"mdna": 4, "letter": 4, "risk": 3, "board_report": 2, "financial_statements": 3, "notes": 2,
              "governance": 1, "general": 1, "sustainability": 1}
    from .facts import extract_facts
    fact_pages = {(f["file"], f["page"]) for f in extract_facts(pages)}
    queues = {}
    for index, page in enumerate(pages):
        queues.setdefault(page["file"], []).append(index)
    for name, indexes in queues.items():
        seen, keys = {}, {}
        for index in indexes:
            page = pages[index]
            position = seen[page["section"]] = seen.get(page["section"], 0) + 1
            first = page["period"] != "FY" or (name, page["page"]) in fact_pages or is_primary_statement(page["text"])
            keys[index] = (not first, position / weight.get(page["section"], 1), index)
        queues[name] = sorted(indexes, key=keys.get)
    keep, depth = [], 0
    while len(keep) < limit and any(depth < len(q) for q in queues.values()):
        keep += [q[depth] for q in queues.values() if depth < len(q)][:limit - len(keep)]
        depth += 1
    return [pages[i] for i in sorted(keep)]
CHUNK_STRATEGIES = ("fixed", "page", "section")

SECTIONS = [
    ("financial_statements", r"balance sheet|statement of profit and loss|statement of cash flows|statement of comprehensive income"),
    ("mdna", r"management.{0,3}s? discussion and analysis"),
    ("risk", r"risk management|enterprise risk|key risks"),
    ("letter", r"letter (?:to|from)|dear (?:share|stake)holder|chairman.{0,3}s (?:letter|message)"),
    ("board_report", r"board.{0,3}s report|directors.{0,3} report"),
    ("governance", r"corporate governance"),
    ("notes", r"notes (?:forming part|to the) .{0,30}financial statements"),
    ("sustainability", r"sustainability|environment, social"),
]


def detect_section(text: str, previous="general"):
    head = " ".join(text.split("\n")[:8]).lower()
    for name, pattern in SECTIONS:
        if re.search(pattern, head):
            return name
    return previous


def read_pdf_bytes(data: bytes):
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    for page in reader.pages:
        try:
            yield (page.extract_text() or "").translate(GLYPHS)
        except Exception:  # a single broken page must not stop ingestion
            yield ""


def iter_files(data_dir: Path, log=print):
    """Yield (file_name, [page_text, ...]). A file that cannot be read is reported and skipped, never fatal."""
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.name.lower().startswith(("readme", ".", "~$")):
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                yield path.name, list(read_pdf_bytes(path.read_bytes()))
            elif suffix == ".zip":  # NSE downloads annual reports as zip files; read in memory, never extract to disk
                with zipfile.ZipFile(path) as z:
                    for member in z.namelist():
                        if not member.lower().endswith(".pdf"):
                            continue
                        if z.getinfo(member).file_size >= 150_000_000:
                            log(f"  SKIPPED {path.name}/{member}: larger than 150 MB")
                            continue
                        try:
                            yield f"{path.stem}__{Path(member).name}", list(read_pdf_bytes(z.read(member)))
                        except Exception as e:
                            log(f"  SKIPPED {path.name}/{member}: unreadable ({type(e).__name__}: {str(e)[:120]})")
            elif suffix == ".txt":  # pages separated by form-feed characters
                yield path.name, path.read_text(encoding="utf-8", errors="replace").split("\f")
            else:
                log(f"  IGNORED {path.name}: only PDF, ZIP (of PDFs) and TXT are read")
        except Exception as e:
            log(f"  SKIPPED {path.name}: unreadable ({type(e).__name__}: {str(e)[:120]})")


def identify(file_name: str, pages):
    """Detect (company, fiscal_year) from the file name first, then the first pages."""
    name = re.sub(r"[_\-.]+", " ", file_name)
    front = "\n".join(pages[:6])
    companies = nlp.find_companies(name) or nlp.find_companies(front)
    company = companies[0] if companies else re.split(r"[ _\-.]", file_name)[0]
    years = nlp.find_fiscal_years(re.sub(r"(20\d{2}) (20\d{2}|\d{2})\b", r"\1-\2", name))
    if not years:
        m = re.search(r"annual report\s*(?:for\s*)?(20\d{2}\s*[-–]\s*\d{2,4})", front, re.I)
        years = nlp.find_fiscal_years(m.group(1)) if m else nlp.find_fiscal_years(front)
    return company, (max(years) if years else 0)


DOC_TYPES = [("transcript", r"transcript|earnings (?:conference )?call|conference call"),
             ("presentation", r"investor presentation|analyst presentation|earnings presentation"),
             ("press_release", r"press release"),
             ("results", r"financial results|results for the quarter|quarterly results"),
             ("annual_report", r"annual report")]


def identify_period(file_name: str, pages):
    """
    Return (period, doc_type, fiscal_year or None). period is 'FY' (annual) or 'Q1'..'Q4'.
    period None means: this looks quarterly but the quarter or year cannot be told, so do not load it
    (loading it as annual would put quarterly figures into the annual facts).
    """
    name = re.sub(r"[_\-.]+", " ", file_name).lower()
    front = " ".join(pages[:4])[:6000].lower()
    kind = next((k for k, p in DOC_TYPES if re.search(p, name)), None)
    kind = kind or next((k for k, p in DOC_TYPES if re.search(p, front[:2000])), "other")
    named = re.search(r"(?<![a-z])q([1-4])(?![0-9])", name)
    dated = nlp.find_periods(front)
    # Annual reports often mention "the fourth quarter" in the CEO letter: that must not make them quarterly.
    annual_name = re.search(r"(?<![a-z])ar(?![a-z])|annual", name)
    long_annual = len(pages) > 80 and "annual report" in front
    if not named and (kind == "annual_report" or annual_name or long_annual):
        return "FY", "annual_report", None
    if named:
        quarter = int(named.group(1))
        years = nlp.find_fiscal_years(re.sub(r"(20\d{2}) (20\d{2}|\d{2})\b", r"\1-\2", name))
        years = years or [fy for fy, q in dated if q == quarter and fy]
        return (f"Q{quarter}", kind if kind != "other" else "results", max(years)) if years else (None, kind, None)
    if dated and dated[0][0]:  # a header may list several quarters: the filing is for the latest one
        fy, quarter = max((p for p in dated if p[0]), key=lambda p: p)
        return f"Q{quarter}", kind if kind != "other" else "results", fy
    if re.search(r"(?<![a-z])quarter|transcript|earnings call", name):
        return None, kind, None
    return "FY", kind, None


def build_pages(data_dir: Path, log=print, max_pages=MAX_PAGES):
    """max_pages=0 keeps every page."""
    pages, manifest = [], []
    for file_name, texts in iter_files(data_dir, log):
        company, fy = identify(file_name, texts)
        period, doc_type, period_fy = identify_period(file_name, texts)
        if period is None:
            log(f"  SKIPPED {file_name}: looks quarterly but the quarter/year is unclear. "
                "Rename it like TCS_Q3_FY26_results.pdf")
            manifest.append({"file": file_name, "company": company, "skipped": "quarter or year unclear"})
            continue
        fy = period_fy or fy
        section, kept, pii_total, injected = "general", 0, 0, 0
        if not any(len(t.split()) >= 20 for t in texts):
            log(f"  WARNING {file_name}: no readable text (a scanned PDF needs OCR first)")
        for number, text in enumerate(texts, 1):
            if len(text.split()) < 20:
                continue
            section = detect_section(text, section)
            text, pii = nlp.redact_pii(text)
            text, removed = nlp.strip_injection(text)
            pii_total += sum(pii.values())
            injected += removed
            pages.append({"doc_id": f"{company}-FY{fy}-{file_name}-p{number}", "company": company, "fy": fy,
                          "period": period, "doc_type": doc_type,
                          "file": file_name, "page": number, "section": section, "text": text})
            kept += 1
        manifest.append({"file": file_name, "company": company, "fy": fy, "period": period, "doc_type": doc_type,
                         "pages_total": len(texts),
                         "pages_kept": kept, "pii_redactions": pii_total, "injection_lines_removed": injected})
        log(f"  {file_name}: company={company} FY{fy} {period} {doc_type} pages={kept}/{len(texts)} pii_redacted={pii_total}")
    if max_pages and len(pages) > max_pages:
        total = len(pages)
        pages = select_pages(pages, max_pages)
        log(f"  corpus capped: {total} -> {len(pages)} pages, shared between reports. "
            "Raise EP_MAX_PAGES in .env to keep more.")
        for entry in manifest:
            entry["pages_kept"] = sum(p["file"] == entry["file"] for p in pages)
    if len(pages) > MAX_PAGES:
        log(f"  NOTE: {len(pages)} pages is above the default limit of {MAX_PAGES}; ingest will take longer.")
    return pages, manifest


def _windows(words, size, overlap):
    step = max(size - overlap, 1)
    for i in range(0, len(words), step):
        yield words[i:i + size]
        if i + size >= len(words):
            break


def chunk_pages(pages, strategy="section", size=180, overlap=30):
    """
    fixed   : word windows that ignore line structure (this is what the reference project does)
    page    : one chunk per page (long pages are truncated by the 512-token embedding model)
    section : line-preserving windows with a 'company | FY | section' header, so table rows stay intact
    """
    chunks = []
    for p in pages:
        if strategy == "page":
            bodies = [p["text"]]
        elif strategy == "fixed":
            bodies = [" ".join(w) for w in _windows(p["text"].split(), size, overlap)]
        else:
            bodies, current, count = [], [], 0
            for line in p["text"].split("\n"):
                words = line.split()
                if not words:
                    continue
                if len(words) > size:  # very long paragraph: split by words
                    words_lines = [" ".join(w) for w in _windows(words, size, overlap)]
                else:
                    words_lines = [" ".join(words)]
                for piece in words_lines:
                    n = len(piece.split())
                    if current and count + n > size:
                        bodies.append("\n".join(current))
                        tail, t = [], 0
                        for prev in reversed(current):
                            t += len(prev.split())
                            if t > overlap:
                                break
                            tail.insert(0, prev)
                        current, count = tail, sum(len(x.split()) for x in tail)
                    current.append(piece)
                    count += n
            if current:
                bodies.append("\n".join(current))
        for i, body in enumerate(bodies):
            period = p.get("period", "FY")
            label = f"FY{p['fy']}" if period == "FY" else f"{period} FY{p['fy']}"
            header = f"{p['company']} | {label} | {p['section']}\n" if strategy == "section" else ""
            chunks.append({"chunk_id": f"{p['doc_id']}-c{i}", "company": p["company"], "fy": p["fy"],
                           "period": period, "doc_type": p.get("doc_type", "annual_report"),
                           "file": p["file"], "page": p["page"], "section": p["section"], "text": header + body})
    return chunks


def save_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
