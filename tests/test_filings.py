"""
FILE: tests/test_filings.py
WHAT IT DOES: Regression tests for real filing layouts (TCS / Infosys wording, FICTIONAL numbers),
  ingestion robustness, and settings. No APIs needed.
RUN: python -m pytest -q
"""
import time

import pytest

from equitypulse import backends, facts, ingest, nlp
from equitypulse.clients import EmbeddingClient
from equitypulse.config import Settings
from equitypulse.report import Point


def extract(text, period="Q3"):
    page = dict(company="Acme", fy=2026, period=period, text=text, file="f.pdf", page=1, section="general")
    return {f["metric"]: (f["value"], f["unit"]) for f in facts.extract_facts([page])}


def test_three_month_period_layout():
    got = extract("Audited Consolidated Interim Statement of Financial Results\n(₹ crore)\n"
                  "Three month period ended Year ended\nDecember 31, September 30, December 31,\n2025 2025 2024\n"
                  "Revenue from operations 67,087 65,799 63,973\nPROFIT FOR THE PERIOD 10,720 12,131 12,444\n"
                  "Earnings per equity share:- Basic and diluted (₹) 29.45 33.37 34.21\n")
    assert got == {"revenue": (67087, "INR crore"), "net_profit": (10720, "INR crore"), "eps": (29.45, "INR per share")}


def test_basic_eps_on_its_own_line():
    got = extract("Consolidated results for the quarter ended December 31, 2025\n(in ₹ crore)\n"
                  "Earnings per equity share\nBasic (in ₹ per share) 16.17 17.76 16.43\n")
    assert got["eps"] == (16.17, "INR per share")
    assert "eps" not in extract("For the quarter ended December 31, 2025\nBasic (in $ per share) 0.19 0.20 0.20\n")


@pytest.mark.parametrize("header", [
    "For the three-month periods ended Dec 31, 2024, Sep 30, 2025, and Dec 31, 2025\n(In millions of ₹)\n",
    "Three month periods ended\nDecember 31, September 30, December 31,\n2024 2025 2025\n",
])
def test_oldest_quarter_first_is_not_read(header):
    assert extract(header + "Revenue 600,000 640,000 660,000\n") == {}


def test_year_headings_are_not_redacted_as_id_numbers():
    assert nlp.redact_pii("2025 2025 2024 2025 2025")[1] == {}
    assert nlp.redact_pii("number 4321 8765 2109")[1] == {"AADHAAR": 1}


def test_quarter_dates_in_other_wordings():
    assert nlp.find_periods("three month period ended Dec 31, 2025") == [(2026, 3)]
    assert ingest.identify_period("acme_results.pdf",
                                  ["For the three-month periods ended Dec 31, 2024 ... quarter ended December 31, 2025"]) \
        == ("Q3", "results", 2026)


def test_annual_report_mentioning_a_quarter_stays_annual():
    front = ["cover", "In the fourth quarter of FY25 we closed large deals."]
    assert ingest.identify_period("AR_29213_TCS_2024_2025_A.pdf", front)[0] == "FY"


def test_bad_files_are_skipped_and_readme_ignored(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "README.txt").write_text("Put your annual reports here. " * 10)
    (tmp_path / "notes.docx").write_bytes(b"x")
    (tmp_path / "Acme_AR_2025-26.txt").write_text("Acme annual report. " * 20)
    messages = []
    pages, _ = ingest.build_pages(tmp_path, log=messages.append)
    assert {p["company"] for p in pages} == {"Acme"}
    log = "\n".join(messages)
    assert "SKIPPED broken.pdf" in log and "IGNORED notes.docx" in log and "README" not in log


def test_embedding_calls_respect_the_server_rate_limit(tmp_path):
    assert EmbeddingClient(Settings(results_dir=tmp_path, rate_limit=18)).limiter.rpm == 18
    assert EmbeddingClient(Settings(results_dir=tmp_path, rate_limit=18, emb_rate_limit=60)).limiter.rpm == 60


def test_course_model_is_within_the_cap():
    s = Settings(llm_model="Qwen/Qwen2.5-7B-Instruct-AWQ")
    assert s.model_size == 7 and s.model_compliant


def test_report_accepts_evidence_labels():
    assert Point(text="Revenue grew strongly.", evidence=["E1", "[E2]", 3]).evidence == [1, 2, 3]


def test_silent_trace_collector_does_not_delay_answers(tmp_path):
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    import socket
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(5)  # accepts connections and never replies
    trace = {"trace_id": "t", "started": "2026-01-01T00:00:00+00:00", "system": "x", "question": "q", "duration_ms": 5.0,
             "spans": [{"name": "s", "kind": "tool", "start_ms": 1.0, "duration_ms": 1.0, "status": "ok", "attrs": {}}]}
    start = time.time()
    backends.otel_emit(trace, tmp_path, f"http://127.0.0.1:{server.getsockname()[1]}/v1/traces")
    assert time.time() - start < 2
    server.close()


def test_oldest_year_first_columns_and_us_dollar_column():
    got = facts.extract_facts([dict(company="Acme", fy=2026, period="FY", file="f.pdf", page=1, section="notes",
        text="Notes Year ended March 31, 2024 Year ended March 31, 2025 Year ended March 31, 2026 Year ended March 31, 2026\n"
             "(INR in millions)\nRevenues 24 897,603 890,884 926,240 9,871\n")])
    assert {f["fy"]: f["value"] for f in got} == {2024: 897603, 2025: 890884, 2026: 926240}


def test_odd_digit_glyphs_are_translated():
    assert "2,55,32\u03f0 \u03ee".translate(ingest.GLYPHS) == "2,55,324 2"


def test_page_cap_is_shared_between_reports():
    pages = [dict(company=c, fy=2026, period="FY", section="mdna", file=c + ".pdf", page=n, text="commentary " * 30)
             for c in ("A", "B", "C") for n in range(1, 21)]
    kept = ingest.select_pages(pages, 12)
    assert [sum(p["company"] == c for p in kept) for c in ("A", "B", "C")] == [4, 4, 4]


def test_hcl_is_a_known_company_not_a_refusal():
    from equitypulse.agents import guard
    assert guard("What was HCL revenue in FY25?", ["HCLTech", "TCS"], {}) is None
