# End-to-end workflow
*This file: how data and questions move through the system, and what every file does.*

## A. Data preparation (`python -m equitypulse ingest`)
```mermaid
flowchart LR
  R[Annual reports PDF/ZIP] --> I[ingest.py: pages, company, year, section]
  I --> N[nlp.py: PII redaction, injection removal]
  N --> F[facts.py: structured figures]
  N --> C[ingest.py: section-aware chunks]
  C --> E[clients.py: bge-small embeddings]
  E --> X[(index.py: BM25 + vectors + facts)]
  F --> X
```

## B. Answering a question
```mermaid
flowchart TD
  Q[User question] --> G{Guard}
  G -- advice / injection / PII / unknown --> RF[Refuse, no LLM cost]
  G --> A[NLP analysis + memory of last turn]
  A --> P[Planner: LLM JSON plan, validated, 1 retry, rule fallback]
  P --> X[Executor: tools, max 10 steps, replan on error]
  X --> W[Writer: answer from numbered evidence only]
  W --> V{Critic: citations, numbers, company}
  V -- pass --> ANS[Verified answer]
  V -- fail once --> W
  V -- fail twice --> AB[Abstain and show raw tool results]
  ANS --> T[(traces.jsonl)]
  AB --> T
  RF --> T
```

### Worked example (illustrative flow, not a recorded run)
Question: *"By what percentage did Infosys revenue grow from FY24 to FY25?"*
1. Guard: allowed.
2. Analysis: company = Infosys, years = 2024, 2025, metric = revenue.
3. Planner: `growth(Infosys, revenue, 2024, 2025)`.
4. Executor: reads both figures from the facts table and computes the percentage in Python.
5. Writer: states the figures and growth with citations `[E1][E2]`.
6. Critic: every number must appear in the evidence or tool result.
7. Trace saved with timing, tokens, prompts and verdict.

Follow-up *"And for TCS?"* reuses the stored years and metric.

## B2. Multi-agent mode (default)
The guard, memory, tools, writer and traces are the same; planning and checking are done by a team.
```mermaid
flowchart TD
  Q[Question after guard] --> S[Supervisor LLM: assign tasks]
  S --> F[Figures analyst: lookup, growth, margin, compare, calculator]
  S --> R[Filings researcher: search, events]
  S --> C[Commentary analyst: tone, search]
  F --> B[(Shared blackboard: evidence, tool results, findings)]
  R --> B
  C --> B
  B --> W[Writer LLM]
  W --> K{Code critic: numbers, citations, company}
  K -- fail --> W
  K -- pass --> L{LLM reviewer: claims supported?}
  L -- no --> W
  L -- yes --> A[Verified answer]
```
- Only the agents the supervisor assigns are run, one after another, figures first.
- Each specialist can call only its own tools; anything else is rejected in code and recorded in the trace.
- Researcher and commentary analyst write a short cited finding. Figures are passed on exactly as computed.
- The writer gets one revision in total. A second rejection by either critic means abstention.
- If the supervisor's or a specialist's JSON is unusable, rules take over. If the LLM reviewer's reply is
  unusable, the answer rests on the code checks alone and the trace says so.
- Typical model calls: about 4 to 7 per question (more with corrective retries), against 2 for single mode.

## B3. Quarters and reports
Ingestion tags every page with a period (FY or Q1-Q4). The quarter comes from the question, never from the model;
search, tools and the critic then stay within that period.
`report.py` collects figures, tone and events in code, retrieves passages for three sections, has the model draft
bullets as JSON, and keeps only the bullets that pass the checks.

## C. Measuring
`baseline.py` (single prompt) and `agents.py` answer the same questions from `eval/gold.json`;
`evaluate.py` scores them without an LLM judge; `safety.py` attacks the system; `dashboard.py` shows every run.

## File map
| File | What it does |
|---|---|
| RUN.bat / run.sh | one-step setup and run |
| app.py | Streamlit chatbot, research report, trace dashboard and evaluation report tabs |
| equitypulse/config.py | settings, 8B cap, certificate path |
| equitypulse/nlp.py | entities, numbers, PII, injection, tone, events |
| equitypulse/ingest.py | documents to pages and chunks |
| equitypulse/facts.py | structured financial figures |
| equitypulse/clients.py | LLM and embedding calls, cache, retry, rate limit |
| equitypulse/index.py | BM25 + dense + fusion + rerank |
| equitypulse/tools.py | eight financial tools |
| equitypulse/agents.py | guard, planner, executor, writer, critic, memory (single mode) |
| equitypulse/multiagent.py | supervisor, three specialists, LLM reviewer (multi mode) |
| equitypulse/baseline.py | single-prompt baseline, four strategies |
| equitypulse/evaluate.py | recall@k, accuracy, failure taxonomy |
| equitypulse/safety.py | adversarial tests |
| equitypulse/tracing.py | spans, secret scrubbing, OTLP export |
| equitypulse/backends.py | LangGraph, ChromaDB, FlashRank, OpenTelemetry with fallbacks and self-check |
| equitypulse/report.py | structured research report |
| equitypulse/dashboard.py | HTML trace dashboard |
| equitypulse/__main__.py | command line |
| eval/build_gold.py, gold.json | evaluation set |
| tests/ | automated tests (including real filing layouts) and mock API |
| Dockerfile, docker-compose.yml | container deployment |

Each source file starts with a header explaining its purpose, place in the flow, inputs and outputs.
