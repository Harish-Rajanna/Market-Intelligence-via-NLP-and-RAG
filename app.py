"""
FILE: app.py
WHAT IT DOES: Streamlit web front-end: chatbot, sources, agent steps, research report, trace dashboard
  and evaluation report (view results, run or resume an evaluation).
  Includes per-session rate limiting and answer caching (Track B "Ship it" requirement).
RUN: streamlit run app.py
FLOW POSITION: User interface on top of agents.py.
READS: the index, results/, eval/gold.json
WRITES: traces and session memory (through the agent), evaluation runs and report
"""
import time
import uuid
from dataclasses import replace
from pathlib import Path

import streamlit as st

from equitypulse import evaluate, report
from equitypulse.clients import EmbeddingClient, LLMClient
from equitypulse.config import load_settings
from equitypulse.dashboard import build_dashboard
from equitypulse.index import load_index
from equitypulse.multiagent import make_agent
from equitypulse.tools import period_label

QUESTIONS_PER_MINUTE = 6
ASSETS = Path(__file__).parent / "assets"

st.set_page_config(page_title="Market Intelligence", page_icon=str(ASSETS / "logo_icon.svg"), layout="wide")

# sidebar header: the logo has one variant per theme so the name stays readable
logo = "logo_light.svg" if st.context.theme.type == "light" else "logo_dark.svg"
st.logo(str(ASSETS / logo), size="large", icon_image=str(ASSETS / "logo_icon.svg"))
st.sidebar.caption(":material/verified: Annual report research, backed by evidence")


@st.cache_resource
def get_agents():
    settings = load_settings()
    settings.check_model()
    index = load_index(settings, EmbeddingClient(settings))
    llm = LLMClient(settings)
    return settings, index, {mode: make_agent(settings, index, llm, mode) for mode in ("multi", "single")}


try:
    settings, index, agents = get_agents()
except SystemExit as e:
    st.error(str(e))
    st.stop()

state = st.session_state
state.setdefault("session_id", "ui-" + uuid.uuid4().hex[:12])
state.setdefault("messages", [])
state.setdefault("asked_at", [])
state.setdefault("answers", {})

st.title("Market Intelligence")
st.caption(f"Evidence-verified answers from annual reports: {', '.join(index.companies)} · model {settings.llm_model} · not investment advice")
if not settings.model_compliant:
    st.warning("The configured model is above 8B: this session is NOT Track B compliant.")

modes = ["multi", "single"]
mode = st.sidebar.radio("Agent design", modes, index=modes.index(settings.agent_mode),
                        help="multi: supervisor + specialist agents + LLM critic. single: one planner, fewer LLM calls.")

chat, research, traces, evaluation = st.tabs(["Chat", "Research report", "Trace dashboard", "Evaluation report"])


def render(t):
    st.text(t["answer"])  # plain text: model output is never rendered as HTML or markdown
    st.caption(f"{t['verdict']} · {t['tool_calls']} tool calls · {t['tokens_in'] + t['tokens_out']} tokens · {t['duration_ms'] / 1000:.2f} s")
    if t["sources"]:
        with st.expander("Sources"):
            for src in t["sources"]:
                st.text(f"[{src['id']}] {src['file']} page {src['page']}\n{src['text'][:300]}")
    with st.expander("Agent steps"):
        for span in t["spans"]:
            st.text(f"{span['name']:24s} {span['status']:8s} {span.get('duration_ms', 0)} ms")


with chat:
    if st.button("New conversation"):
        state.messages, state.answers = [], {}
        state.session_id = "ui-" + uuid.uuid4().hex[:12]
    for message in state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.text(message["content"])
            else:
                render(message["content"])
    question = st.chat_input("Ask about revenue, margins, risks, strategy, events ...")
    if question:
        now = time.time()
        state.asked_at = [t for t in state.asked_at if now - t < 60]
        # follow-ups depend on the previous turn, so it is part of the cache key
        previous = next((m["content"] for m in reversed(state.messages) if m["role"] == "user"), "")
        key = (mode, previous.lower(), question.strip().lower())
        if key not in state.answers and len(state.asked_at) >= QUESTIONS_PER_MINUTE:
            st.warning("Rate limit reached. Please wait a minute.")
        else:
            with st.chat_message("user"):
                st.text(question)
            with st.chat_message("assistant"):
                if key in state.answers:
                    result = state.answers[key]
                    st.caption("served from cache")
                else:
                    state.asked_at.append(now)
                    with st.spinner("Planning, retrieving, verifying ..."):
                        result = agents[mode].ask(question, session_id=state.session_id, tag="ui")
                    if result["verdict"] != "error":
                        state.answers[key] = result
                render(result)
            state.messages += [{"role": "user", "content": question}, {"role": "assistant", "content": result}]

with research:
    company = st.selectbox("Company", index.companies)
    annual = [(c["fy"], None) for c in index.chunks if c["company"] == company and c.get("period", "FY") == "FY" and c["fy"]]
    periods = sorted(set(annual), reverse=True) + sorted(index.quarters(company), reverse=True)
    if periods:
        fy, quarter = st.selectbox("Period", periods, format_func=lambda p: period_label(p[0], p[1]))
        if st.button("Generate report"):
            now = time.time()
            state.asked_at = [t for t in state.asked_at if now - t < 60]
            if len(state.asked_at) >= QUESTIONS_PER_MINUTE:
                st.warning("Rate limit reached. Please wait a minute.")
            else:
                state.asked_at.append(now)
                with st.spinner("Collecting figures, retrieving, verifying ..."):
                    state.report = report.generate(replace(settings, agent_mode=mode), index, agents[mode].llm, company, fy, quarter)
    r = state.get("report")
    if r:
        st.subheader(f"{r.company}, {r.period}")
        st.caption(f"{r.verdict} · model {r.model} · not investment advice")
        if r.figures:
            st.dataframe([{"Metric": f.metric, r.period: f"{f.value:,} {f.unit}",
                           "Earlier": f"{f.previous:,} ({f.previous_period})" if f.previous is not None else "-",
                           "Change": f.change or "-", "Sources": ", ".join(f.sources)} for f in r.figures])
        if r.quarterly:
            st.dataframe([{**q, "sources": ", ".join(q["sources"])} for q in r.quarterly])
        for section in r.sections:
            st.markdown(f"**{section.title}**")  # fixed headings only; model text goes through st.text
            for point in section.points:
                st.text(f"- {point.text} [{', '.join(point.sources)}]")
            if not section.points:
                st.text("Not generated." if section.status == "not_generated" else "Insufficient evidence.")
        st.text(r.tone)
        with st.expander("Corporate events"):
            for claim in r.events:
                st.text(f"- {claim.text} [{', '.join(claim.sources)}]")
        with st.expander("Sources"):
            for src in r.sources:
                st.text(f"[{src.id}] {src.file} page {src.page}\n{src.text[:300]}")
        st.download_button("Download report (Markdown)", report.to_markdown(r, settings), "research_report.md", "text/markdown")
        st.download_button("Download report (JSON)", r.model_dump_json(indent=2), "research_report.json", "application/json")

with traces:
    try:
        path, count = build_dashboard(settings)
        html = path.read_text(encoding="utf-8")
        st.caption(f"{count} real executions recorded")
        st.download_button("Download dashboard (HTML)", html, "trace_dashboard.html", "text/html")
        import streamlit.components.v1 as components
        components.html(html, height=900, scrolling=True)
    except SystemExit:
        st.info("No traces yet. Ask a question or run: python -m equitypulse demo")


def run_evaluation(systems, limit, fresh):
    """Run the pending gold questions, showing one line per result. Finished runs are saved as they happen."""
    runs = settings.results_dir / "eval_runs.jsonl"
    if fresh and runs.exists():
        runs.rename(runs.with_name(f"eval_runs_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"))
    pending, _, _ = evaluate.plan_runs(settings, index, systems, limit)
    if not pending:
        st.info("These questions already have results. Tick 'Start fresh' to run them again.")
        return
    bar = st.progress(0.0, text=f"0 of {len(pending)} runs")
    with st.status("Running evaluation ...", expanded=False) as box:
        finished, errors = 0, 0

        def log(line):
            nonlocal finished, errors
            st.text(line.strip())
            if "API error" in line:
                errors += 1
            if "API error" in line or " PASS " in line or " FAIL " in line:
                finished += 1
                bar.progress(min(finished / len(pending), 1.0), text=f"{finished} of {len(pending)} runs")

        evaluate.run_eval(settings, index, agents["multi"].llm, systems, limit=limit, log=log)
        done = finished == len(pending) and not errors
        box.update(label="Evaluation complete" if done else f"Evaluation stopped or had errors ({errors} API errors)",
                   state="complete" if done else "error", expanded=not done)


def show_evaluation(rows):
    if not settings.model_compliant:
        st.warning("These results use a model above 8B: they are NOT Track B compliant.")
    if settings.test_mode or any(r.get("test_data") for r in rows):
        st.warning("These results include test data. Do not report them as real results.")
    summary = evaluate.summarise(rows)
    st.subheader("Comparison")
    if len({r["n"] for r in summary}) > 1:
        st.caption("Systems have run different numbers of questions (column n), so compare with care.")
    percent = {name: st.column_config.ProgressColumn(name.title(), format="percent", min_value=0.0, max_value=1.0)
               for name in ("accuracy", "completion")}
    st.dataframe(summary, hide_index=True, alt="Accuracy, speed and cost for each system",
                 column_config={**percent, "cost/q": st.column_config.NumberColumn("cost/q", format="$%.6f")})
    st.bar_chart([{"System": r["system"], "Accuracy (%)": round(r["accuracy"] * 100, 1)} for r in summary],
                 x="System", y="Accuracy (%)", horizontal=True, alt="Accuracy for each system")
    st.caption(f"Cost assumes ${evaluate.PRICE_IN}/M input and ${evaluate.PRICE_OUT}/M output tokens. "
               "Cached LLM calls make latency look lower than it is.")
    st.subheader("Correct / asked, by question type")
    st.dataframe(evaluate.by_question_type(rows), hide_index=True, alt="Correct answers by question type")
    st.subheader("Failure Taxonomy")
    st.dataframe(evaluate.failure_counts(rows), hide_index=True, alt="Count of each failure type")

    st.subheader("Results by question")
    system = st.selectbox("System", [r["system"] for r in summary], key="eval_system")
    failures = st.toggle("Failures only", key="eval_failures")
    chosen = [r for r in rows if r["system"] == system and not (failures and r["correct"])]
    if chosen:  # a dataframe shows model text as plain text
        st.dataframe([{"ID": r["id"], "Type": r["type"], "Correct": r["correct"], "Result": r["failure"],
                       "Question": r["question"], "Answer": r["answer"]} for r in chosen],
                     hide_index=True, alt="Gold questions and the answers given")
    else:
        st.info("No failures for this system.")


with evaluation:  # last in the script: a long evaluation run must not hold back the other tabs
    st.caption("Accuracy, completion, speed and cost on the gold questions. Answers are scored by code.")
    with st.expander("Run evaluation", expanded=not evaluate.load_runs(settings)):
        with st.form("eval_form"):
            systems = st.multiselect("Systems", evaluate.SYSTEMS, default=["baseline:zero_shot", "agent", "multi"])
            limit = st.number_input("Number of questions (0 = all)", min_value=0, max_value=80, value=20)
            fresh = st.checkbox("Start fresh (earlier results are renamed, not deleted)",
                                help="Use after a code change: questions that already have results are skipped otherwise.")
            start = st.form_submit_button("Run evaluation", type="primary")
        st.caption("This calls your LLM many times. Using other controls stops the run; "
                   "run it again with 'Start fresh' unticked to resume.")
    if start:
        if systems:
            run_evaluation(systems, int(limit), fresh)
        else:
            st.warning("Choose at least one system.")
    rows = evaluate.load_runs(settings)
    if rows:
        show_evaluation(rows)
        _, _, skipped = evaluate.plan_runs(settings, index, [])
        if skipped:
            st.caption(f"{skipped} gold questions are skipped because their report is not loaded.")
        st.download_button("Download report (Markdown)", evaluate.write_report(settings, skipped),
                           "EVALUATION_REPORT.md", "text/markdown")
    else:
        st.info("No evaluation results yet. Run an evaluation above.")
