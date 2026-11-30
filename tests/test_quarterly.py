"""
FILE: tests/test_quarterly.py
WHAT IT DOES: Quarterly-document support and the 8B limit. FICTIONAL company, local mock API.
RUN: python -m pytest -q
"""
import pytest

from equitypulse import nlp
from equitypulse.agents import Agent, analyse, verify
from equitypulse.clients import APIError, EmbeddingClient, LLMClient
from equitypulse.config import Settings, load_settings, model_size_billions
from equitypulse.index import build_index, load_index
from equitypulse.ingest import identify_period, load_jsonl
from equitypulse.multiagent import MultiAgent
from equitypulse.tools import Toolbox, ToolError
from tests import mock_api

ANNUAL = "\f".join([
    "Acme Limited Annual Report 2025-26\nLetter to shareholders\nDear shareholder, we delivered strong growth and resilient margins "
    "and the board announced a final dividend of 12 per share for the year.",
    "Consolidated Statement of Profit and Loss\n(In ₹ crore)\nParticulars Note FY2026 FY2025\n"
    "Revenue from operations 12 50,000 40,000\nProfit for the year 9,000 8,000\nThese figures are consolidated and audited by "
    "an independent firm of chartered accountants for shareholders.",
    "Risk management\nKey risks include cyber security incidents, talent retention, currency volatility and regulatory change. "
    "The enterprise risk committee reviews these risks every quarter and agrees mitigation plans with management.",
])


def quarter_doc(date, revenue, previous, year_ago, profit):
    return "\f".join([
        f"Acme Limited\nConsolidated financial results for the quarter ended {date}\n(In ₹ crore)\n"
        "Particulars Quarter ended Quarter ended Quarter ended Year ended\n"
        f"Revenue from operations {revenue:,} {previous:,} {year_ago:,} 48,000\n"
        f"Profit for the period {profit:,} 2,000 1,800 8,500\n"
        "These unaudited consolidated results were reviewed by the audit committee and approved by the board.",
        "Management commentary\nRevenue growth in the quarter was driven by strong demand for cloud services and "
        "improved utilisation. Key risks remain pricing pressure and delayed client decisions in some markets.",
    ])


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("q")
    data = tmp / "data"
    data.mkdir()
    (data / "Acme_AR_2025-26.txt").write_text(ANNUAL, encoding="utf-8")
    (data / "Acme_Q2_FY26_results.txt").write_text(quarter_doc("30 September 2025", 12000, 11500, 10000, 2100), encoding="utf-8")
    (data / "Acme_Q3_FY26_results.txt").write_text(quarter_doc("31 December 2025", 12600, 12000, 10500, 2300), encoding="utf-8")
    (data / "Acme_earnings_call_transcript.txt").write_text("Acme earnings call. " + "We discussed the business in detail. " * 8, encoding="utf-8")
    server, url = mock_api.start()
    s = Settings(llm_base_url=url, llm_api_key="test", llm_model="mock-8b", emb_base_url=url, emb_api_key="test",
                 data_dir=data, index_dir=tmp / "index", results_dir=tmp / "results", test_mode=True, rate_limit=1000, tpm_limit=0)
    build_index(s, EmbeddingClient(s), log=lambda *a: None)
    yield s, load_index(s, EmbeddingClient(s))
    server.shutdown()


def agent(env, cls=Agent, **kw):
    s, index = env
    mock_api.STATE.update(planner_bad_once=False, rate_limit_once=False, reviewer_rejects=False,
                          supervisor_bad=False, rogue_tool=False)
    return cls(s, index, LLMClient(s, use_cache=False), **kw)


def test_quarter_parsing():
    assert nlp.find_periods("Q3 FY26 revenue") == [(2026, 3)]
    assert nlp.find_periods("revenue in Q3FY2026") == [(2026, 3)]
    assert nlp.find_periods("from Q2 FY26 to Q3 FY26") == [(2026, 2), (2026, 3)]
    assert nlp.find_periods("quarter ended December 31, 2025") == [(2026, 3)]
    assert nlp.find_periods("quarter and nine months ended 31st December 2025") == [(2026, 3)]
    assert nlp.find_periods("the March quarter 2026") == [(2026, 4)]
    assert nlp.find_periods("third quarter") == [(None, 3)]
    assert nlp.find_periods("revenue in FY26") == []
    assert nlp.find_fiscal_years("FY25 versus 2023-24") == [2025, 2024]


def test_document_period_detection():
    assert identify_period("TCS_Q3_FY26_results.pdf", [""]) == ("Q3", "results", 2026)
    assert identify_period("infy-transcript.pdf", ["Earnings call for the quarter ended 30 June 2025"]) == ("Q1", "transcript", 2026)
    assert identify_period("TCS_AR_2025-26.pdf", ["Annual Report ... quarter ended 31 December 2025"])[0] == "FY"
    assert identify_period("acme_earnings_call.pdf", ["no dates here"])[0] is None


def test_ingest_keeps_periods_apart(env):
    s, index = env
    facts = {(f["fy"], f["period"], f["metric"]): f["value"] for f in index.facts}
    assert facts[(2026, "FY", "revenue")] == 50000
    assert facts[(2026, "Q3", "revenue")] == 12600 and facts[(2026, "Q2", "revenue")] == 12000
    assert (2025, "Q3", "revenue") not in facts  # comparative columns of a quarterly filing are not guessed
    assert index.quarters("Acme") == [(2026, 2), (2026, 3)]
    assert all(p["file"] != "Acme_earnings_call_transcript.txt" for p in load_jsonl(s.index_dir / "pages.jsonl"))


def test_search_does_not_mix_periods(env):
    _, index = env
    assert {h["period"] for h in index.search("revenue risks", k=8, company="Acme", fy=2026)} == {"FY"}
    assert {h["period"] for h in index.search("revenue risks", k=8, company="Acme", quarter=3)} == {"Q3"}
    assert index.search("revenue", company="Acme", fy=2026, quarter=1) == []


def test_quarter_tools(env):
    tools = Toolbox(env[1])
    assert tools.lookup_metric("Acme", "revenue")["values"] == {"Acme FY2026 revenue": 50000}
    assert tools.lookup_metric("Acme", "revenue", quarter="Q3")["values"] == {"Acme Q3 FY2026 revenue": 12600}
    seq = tools.growth("Acme", "revenue", quarter=3, quarter_from=2, fy_to=2026)
    assert seq["values"]["growth_percent"] == 5.0 and "Q2 FY2026" in seq["note"]
    with pytest.raises(ToolError):  # year-ago quarter is not loaded
        tools.growth("Acme", "revenue", quarter=3, fy_to=2026)
    with pytest.raises(ToolError):
        tools.lookup_metric("Acme", "revenue", quarter=7)


@pytest.mark.parametrize("cls", [Agent, MultiAgent])
def test_quarter_question_answered_from_the_quarter(env, cls):
    # the single agent uses the rule planner: the stub's planner reply is a fixed text search
    t = agent(env, cls, **({"planner": "rules"} if cls is Agent else {})).ask("What was Acme revenue in Q3 FY26?")
    assert t["verdict"].startswith("verified"), (t["verdict"], t["answer"])
    assert "12,600" in t["answer"] and "50,000" not in t["answer"]
    assert {x["period"] for x in t["sources"]} == {"Q3"}


def test_sequential_and_follow_up(env):
    a = agent(env, planner="rules")
    assert "5.00%" in a.ask("How did Acme revenue grow from Q2 FY26 to Q3 FY26?")["answer"]
    assert "12,600" in a.ask("What was Acme revenue in Q3 FY26?", session_id="q1")["answer"]
    assert "12,000" in a.ask("What about the previous quarter?", session_id="q1")["answer"]
    assert "12,600" in a.ask("What was Acme revenue in the latest quarter?")["answer"]
    assert "50,000" in a.ask("What was Acme revenue for the full year FY26?", session_id="q1")["answer"]


def test_model_cannot_choose_a_period(env):
    memory = {}
    a = analyse("What was Acme revenue in FY26?", ["Acme"], memory)
    from equitypulse.agents import apply_period
    assert "quarter" not in apply_period("lookup_metric", {"company": "Acme", "quarter": 3}, a)


def test_unloaded_quarter_is_refused(env):
    t = agent(env).ask("What was Acme revenue in Q1 FY26?")
    assert t["verdict"] == "refused" and t["reason"] == "period_not_loaded" and t["llm_calls"] == 0


def test_critic_rejects_wrong_period():
    ev = [{"text": "50,000", "company": "Acme", "period": "FY"}]
    assert verify("Revenue was 50,000 [E1].", ev, [], {}, "", ["Acme"], [3])


@pytest.mark.parametrize("name,ok", [
    ("llama3.1:8b", True), ("qwen2.5:7b", True), ("mistralai/Mistral-7B-Instruct-v0.3", True),
    ("llama3.1:70b", False), ("mixtral-8x7b-32768", False), ("gpt-4o", False), ("llama3.1", False), ("", False),
])
def test_only_models_up_to_8b(name, ok):
    s = Settings(llm_model=name)
    assert s.model_compliant is ok
    if not ok:
        with pytest.raises(SystemExit):
            s.check_model()


def test_declared_size_never_overrides_the_name(tmp_path):
    assert Settings(llm_model="phi-mini", declared_size_b=3.8).model_compliant
    assert not Settings(llm_model="llama3.1:70b", declared_size_b=7).model_compliant
    assert model_size_billions("openai/gpt-oss-20b") == 20
    env_file = tmp_path / ".env"
    env_file.write_text("EP_LLM_MODEL=phi-mini\nEP_LLM_MODEL_SIZE_B=3.8\n")
    assert load_settings(env_file).model_compliant


def test_oversize_served_model_is_rejected(env, monkeypatch):
    s, _ = env
    reply = {"model": "llama-3.3-70b", "choices": [{"message": {"content": "hi"}}]}
    monkeypatch.setattr("equitypulse.clients._post", lambda *a, **k: reply)
    with pytest.raises(APIError, match="above the 8B limit"):
        LLMClient(s, use_cache=False).chat([{"role": "user", "content": "x"}])


def test_full_year_figure_is_never_taken_from_a_quarter(env, tmp_path):
    s, _ = env
    data = tmp_path / "data"
    data.mkdir()
    (data / "Acme_Q1_FY27_results.txt").write_text(quarter_doc("30 June 2026", 13000, 12900, 11800, 2400), encoding="utf-8")
    only = Settings(**{**s.__dict__, "data_dir": data, "index_dir": tmp_path / "index"})
    index = build_index(only, EmbeddingClient(only), log=lambda *a: None)
    t = Agent(only, index, LLMClient(only, use_cache=False)).ask("What was Acme revenue in FY27?")
    assert t["verdict"] == "refused" and t["reason"] == "period_not_loaded" and "Q1 FY2027" in t["answer"]
