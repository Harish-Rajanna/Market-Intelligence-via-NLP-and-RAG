"""
FILE: tests/test_fixes.py
WHAT IT DOES: Regression tests for failures seen with the real reports: role questions, misspelled refusals,
  partial answers, made-up years, company spellings and follow-ups. Pure logic: no APIs, FICTIONAL companies.
"""
from types import SimpleNamespace

from equitypulse.agents import Agent, Step, analyse, answered_part, drop_bad_years
from equitypulse.clients import DiskCache
from equitypulse.tools import Toolbox, find_role_holder


def chunk(i, text, section="board_report"):
    return {"chunk_id": f"c{i}", "section": section, "page": i, "text": f"Acme | FY2025 | {section}\n{text}"}


def test_role_holder_prefers_clearly_written_names():
    chunks = [chunk(1, "Priya Rao Anil Shah Chief Financial Officer", "notes"),  # signature columns
              chunk(2, "Mr. Anil Shah Chief Executive Officer of Globex joined a panel."),
              chunk(3, "Key personnel: Ms. Meera Iyer, Chief Financial Officer, and others.")]
    name, passages = find_role_holder(chunks, "Chief Financial Officer|CFO")
    assert name == "" and passages[0]["chunk_id"] == "c3"  # seen clearly once: shown, but not asserted
    chunks.append(chunk(6, "Signed with Meera Iyer, Chief Financial Officer."))
    assert find_role_holder(chunks, "Chief Financial Officer|CFO")[0] == "Meera Iyer"
    joined = [chunk(4, "Ravi MenonManaging Director & CEO")]  # PDF text with the space lost
    assert find_role_holder(joined, "Chief Executive(?: Officer)?|CEO")[1][0]["chunk_id"] == "c4"
    assert find_role_holder([chunk(5, "The Chief Executive Officer reports to the Board.")], "CEO") == ("", [])


def test_role_holder_is_not_the_next_or_the_former_person():
    title = "Chief Executive(?: Officer)?|CEO"
    listed = "Mr. Ravi Menon, Chief Executive Officer, Ms. Anita Das, Chief Financial Officer"
    assert find_role_holder([chunk(1, listed), chunk(2, listed)], title)[0] == "Ravi Menon"
    former = "We thank the former CEO, and Anil Shah, former Chief Executive Officer."
    assert find_role_holder([chunk(3, former)], title) == ("", [])


def test_refusals_and_partial_answers():
    assert answered_part("The CEO is Ravi Menon [E1]. Insufficient evidence is given on revenue.") == \
        "The CEO is Ravi Menon [E1]."
    assert answered_part("Insuffufficient evidence [E1], [E2].") == ""
    assert answered_part("INSUFFICIENT EVIDENCE [E1] shows revenue. [E2] mentions contracts.") == ""


def test_bad_years_and_company_spellings():
    assert drop_bad_years({"fy": 1, "fy_to": "2026", "years": [1, 2025]}) == {"fy_to": "2026", "years": [2025]}
    tools = Toolbox(SimpleNamespace(companies=["Infosys", "TechMahindra"], facts=[]))
    assert tools._canonical("Tech Mahindra") == "TechMahindra"
    assert tools._canonical("Infosys Limited") == "Infosys"
    assert tools._canonical("Infosys BPM") == "Infosys BPM"  # a subsidiary is not silently mapped


def test_broken_cache_entry_is_ignored_and_replaced(tmp_path):
    cache = DiskCache(tmp_path)
    for broken in ("", '{"choices": ['):
        (tmp_path / "k.json").write_text(broken, encoding="utf-8")
        assert cache.get("k") is None
    cache.put("k", {"ok": 1})
    assert cache.get("k") == {"ok": 1} and not list(tmp_path.glob("*.tmp"))
    assert cache.get("absent") is None


def test_year_before_overrides_the_model():
    memory = {"companies": ["TechMahindra"], "metrics": ["revenue"], "years": [2026]}
    a = analyse("What about the year before?", ["TechMahindra"], memory)
    step = Step(tool="lookup_metric", args={"company": "TechMahindra", "metric": "revenue", "fy": 2024})
    assert Agent._fill_company(step, a)["fy"] == 2025


def test_role_questions_use_text_search_not_events():
    a = analyse("Who is the CEO of Infosys and its revenue", ["Infosys"], {})
    assert "revenue" not in a["role_question"].lower()
    step = Step(tool="events", args={"company": "Infosys", "event_type": "leadership_change"})
    assert Agent._reroute(step, a).tool == "search_filings"
    changed = analyse("Who was appointed CEO of Infosys?", ["Infosys"], {})
    assert Agent._reroute(step, changed).tool == "events"
