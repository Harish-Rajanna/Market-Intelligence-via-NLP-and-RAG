"""
FILE: tests/test_report.py
WHAT IT DOES: The structured research report, on the same FICTIONAL documents as test_quarterly.py.
RUN: python -m pytest -q
"""
import json
from dataclasses import replace

import pytest

from equitypulse import report
from equitypulse.clients import LLMClient
from tests import mock_api
from tests.test_quarterly import env  # noqa: F401  (shared fixture)


def build(env, **kw):
    s, index = env
    mock_api.STATE.update(rate_limit_once=False, reviewer_rejects=False)
    settings = replace(s, **kw.pop("settings", {}))
    return report.generate(settings, index, LLMClient(settings, use_cache=False), "acme", **kw)


def test_annual_report_is_structured_and_cited(env):
    r = build(env)
    assert r.company == "Acme" and r.period == "FY2026"
    revenue = next(f for f in r.figures if f.metric == "Revenue")
    assert revenue.value == 50000 and revenue.previous == 40000 and revenue.change == "+25.00%"
    assert [q["period"] for q in r.quarterly] == ["Q2 FY2026", "Q3 FY2026"]
    ids = {s.id for s in r.sources}
    cited = [i for s in r.sections for p in s.points for i in p.sources] + [i for f in r.figures for i in f.sources]
    assert cited and set(cited) <= ids
    saved = json.loads((env[0].results_dir / "reports" / "Acme_FY2026.json").read_text(encoding="utf-8"))
    report.ResearchReport(**saved)  # the saved JSON matches the schema
    assert (env[0].results_dir / "reports" / "Acme_FY2026.md").read_text(encoding="utf-8").startswith("# Acme research report")


def test_invented_numbers_never_reach_the_report(env):
    r = build(env)
    assert all("424242" not in p.text for s in r.sections for p in s.points)
    assert any("424242" in d for s in r.sections for d in s.dropped)
    assert r.verdict == "verified_partial"


def test_quarter_report_uses_only_that_quarter(env):
    r = build(env, quarter=3)
    assert r.period == "Q3 FY2026" and next(f for f in r.figures if f.metric == "Revenue").value == 12600
    narrative = {i for s in r.sections for p in s.points for i in p.sources}
    assert narrative and all(s.period == "Q3" for s in r.sources if s.id in narrative)


def test_reviewer_can_only_remove(env):
    s, index = env
    mock_api.STATE.update(rate_limit_once=False, reviewer_rejects=True)
    r = report.generate(s, index, LLMClient(s, use_cache=False), "Acme", save=False)
    mock_api.STATE.update(reviewer_rejects=False)
    assert not any(sec.points for sec in r.sections) and r.figures


def test_token_budget_keeps_computed_parts(env):
    r = build(env, settings={"report_token_budget": 10}, save=False)
    assert r.figures and all(s.status == "not_generated" for s in r.sections)


def test_unloaded_periods_are_refused(env):
    for kwargs in ({"fy": 2035}, {"quarter": 1}):
        with pytest.raises(ValueError, match="is loaded"):
            build(env, **kwargs)
    with pytest.raises(ValueError, match="No documents"):
        report.generate(env[0], env[1], None, "Wipro")


def test_point_checks():
    passages = [{"text": "Revenue was 100 crore.", "company": "Acme"}]
    check = lambda text, ev: report.check_point(report.Point(text=text, evidence=ev), passages, "Acme")[1]
    assert check("Revenue was 100 crore.", [1]) == ""
    assert check("Revenue was 100 crore.", [2]) == "no valid citation"
    assert check("Investors should buy the stock now.", [1]) == "investment advice"
    assert check("Revenue was 999 crore.", [1])


def test_markdown_cannot_be_injected():
    assert "](http" not in report._md("see [here](http://x) <script>").replace("\\]", "")


def test_report_stays_within_ten_steps(env):
    r = build(env, save=False)
    traces = (env[0].results_dir / "traces" / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    trace = next(json.loads(t) for t in reversed(traces) if r.trace_id in t)
    assert trace["system"] == "report" and 0 < trace["tool_calls"] <= 10
