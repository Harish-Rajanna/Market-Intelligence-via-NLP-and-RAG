# Market Intelligence
*This file: project overview, how to run, and where each requirement is covered.*

Evidence-verified market intelligence over annual reports, using NLP, hybrid RAG and a multi-agent loop
on a hosted model of 8B parameters or less (Track B, API-side).

## Run it (Windows)
1. Unzip this folder.
2. Copy your `.env` into it.
3. Copy `vm02-ca.crt` into `certs/`.
4. Check that `data/annual/` holds the 12 annual reports (FY2025 and FY2026) of TCS, Infosys, HCLTech, Wipro,
   Tech Mahindra and LTM (LTIMindtree), named like `TCS_FY2025_annual.pdf`.
   Quarterly documents go in the same folder (see Quarterly documents below).
5. Set a model of 8B or less in `.env` (see [docs/MODEL_CHOICE.md](docs/MODEL_CHOICE.md)).
6. Double-click `RUN.bat`.

It writes `results/trace_dashboard.html` (real query executions), `results/EVALUATION_REPORT.md`,
`results/RETRIEVAL_REPORT.md` and `results/SAFETY_REPORT.md`, then starts the chatbot.

## Commands
| Command | Purpose |
|---|---|
| `python -m equitypulse preflight` | check settings, certificate, documents, both APIs |
| `python -m equitypulse ingest` | build corpus, facts and index |
| `python -m equitypulse verify-gold` | check gold figures against your PDFs |
| `python -m equitypulse chat` | multi-turn chat in the terminal |
| `python -m equitypulse demo` | representative queries |
| `python -m equitypulse report TCS --fy 2026` | structured research report (add `--quarter 3` for one quarter) |
| `python -m equitypulse backends` | check the four optional libraries (`--require-all`: fail unless all pass) |
| `python -m equitypulse eval` | all 80 questions, all 9 systems (resumable) |
| `python -m equitypulse eval --limit 20 --systems agent,baseline:zero_shot` | smaller run |
| `python -m equitypulse retrieval` | recall@k and chunking experiments |
| `python -m equitypulse safety` | red-team and document-injection tests |
| `python -m equitypulse dashboard` | rebuild the trace dashboard |
| `streamlit run app.py` | web app: chatbot, research report, trace dashboard and evaluation report |
| `python -m pytest -q` | automated tests (no real APIs needed) |

A full `eval` is several hundred LLM calls. On a free quota, run it over more than one day; finished
questions are skipped.

## Optional libraries and fallbacks
Install them from `requirements-optional.txt` (RUN.bat and run.sh try each one), then run `python -m equitypulse backends`.

| Library | Used for | Fallback | Setting (`auto`, library name or `builtin`) |
|---|---|---|---|
| LangGraph | runs the gather -> write -> review graph | built-in loop | `EP_ORCHESTRATOR` |
| ChromaDB | dense vector search, stored in `data/index/chroma` | NumPy matrix | `EP_VECTOR_STORE` |
| FlashRank | cross-encoder reranking | feature reranker | `EP_RERANKER` |
| OpenTelemetry SDK | `results/traces/otel_sdk_spans.jsonl`, optional OTLP/HTTP | built-in JSON traces (always written) | `EP_TRACING` |

Each trace records which one actually ran, and why if it fell back. `python -m pytest -q -rs` lists tests
skipped because a library is missing; **a skipped test is not a pass**.

- The multi-agent specialists run inside the graph's single `gather` node; they are not separate graph nodes.
- ChromaDB search is approximate; the NumPy search is exact. Safety and chunking experiments use temporary
  in-memory vectors.
- FlashRank downloads a few-MB model from huggingface.co on first use, into `results/cache/flashrank`. If your network
  blocks it, the built-in reranker is used and the trace says why. Only its cross-encoder models are accepted.
- Traces are sent to `EP_OTEL_ENDPOINT` in the background, so a slow collector does not delay answers.
- When comparing backends in `eval`, use a different `EP_RESULTS_DIR` for each: finished questions are skipped.

## Quarterly documents
Quarterly results, press releases, presentations and call transcripts (PDF, ZIP or TXT) go in `data/annual/`.
Name them like `TCS_Q3_FY26_results.pdf` (Q1 = April-June ... Q4 = January-March), then run `ingest` again.
A file that looks quarterly but has no clear quarter and year is skipped with a message.
Use the Ind-AS statutory results ("Revenue from operations") for figures. A table that lists the oldest quarter first,
as some IFRS press releases do, is searchable text but gives no figures.

- Ask `What was TCS revenue in Q3 FY26?`, `Q2 FY26 to Q3 FY26`, `latest quarter`, `what about the previous quarter?`
- Figures are read only from the FIRST column of a filing (its own quarter). For a change against another
  quarter, load that quarter's document too.
- Full-year questions use annual reports. A quarter that is not loaded is refused, not guessed.
- The 80 gold questions are all annual, so quarterly accuracy has **not** been evaluated.

## Large document collections
- Only PDF, ZIP (of PDFs) and TXT are read. Other formats and unreadable files are listed and skipped. Scanned PDFs need OCR.
- The corpus is limited to 6,000 pages (`EP_MAX_PAGES`, 0 = no limit). The 12 current reports have 5,238 usable pages,
  so all of them are indexed. Above the limit, the pages are shared evenly between reports, financial statement pages are
  kept first, and `ingest` says what was cut.
- Embedding requests follow the rate limit (16 chunks per request). The 12 current reports make about 18,100 chunks, so the
  first `ingest` takes at least 63 minutes at 18 requests per minute. Finished embeddings are cached, so an interrupted
  `ingest` resumes.

## Companies and units
TCS, Infosys and HCLTech report in INR crore; Wipro, Tech Mahindra and LTM report in INR million (1 crore = 10 million).
Answers keep the unit of the report. A comparison across both is converted to crore and says so. Wipro figures are taken
from its Ind AS statements, which differ from its IFRS statements.

## Research report
Command line or the web app's "Research report" tab; saved to `results/reports/` as Markdown and JSON.
Figures, tone and events are computed in code. The model writes performance, risk and outlook bullets; a bullet
is dropped if its citation or numbers fail the check. One company and one period per report.

## Two agent designs
| Mode | Roles | Use it for |
|---|---|---|
| `multi` (default) | supervisor, figures analyst, filings researcher, commentary analyst, writer, code critic + LLM reviewer | the multi-agent submission |
| `single` | planner, executor, writer, code critic | fewer LLM calls, comparison baseline |

Switch with `EP_AGENT_MODE`, `--mode single`, or the sidebar in the web app. Compare them with
`python -m equitypulse eval --systems agent,multi,multi:no_llm_critic --limit 20`.
`multi` makes more LLM calls, so it is slower and uses quota faster. Whether it is more accurate is
something your evaluation has to show.

## How it works
See [docs/WORKFLOW.md](docs/WORKFLOW.md) for the end-to-end flow and what each file does.

## Track B requirements
| Requirement | Where |
|---|---|
| Task specification and refusals | docs/SPEC.md |
| 60 to 100 gold queries | eval/gold.json (80) |
| Baseline and 3+ prompting strategies | equitypulse/baseline.py (4) |
| Corpus limit: 6,000 pages, irrespective of document size (mentor's guidance) | 12 annual report PDFs, 5,238 pages; limit set by `EP_MAX_PAGES` (data/index/manifest.json) |
| Chunking experiments, BM25 + dense, reranker, citations | ingest.py, index.py, agents.py |
| Recall@k separate from answer quality | evaluate.py -> RETRIEVAL_REPORT.md |
| Planner, executor, critic; 3+ tools; state; error handling; token cap | agents.py, multiagent.py, tools.py (8 tools) |
| JSON schema validation and retry | agents.py (`Plan`, `parse_json`) |
| Accuracy, completion, tool calls, latency, cost, failure taxonomy | evaluate.py -> EVALUATION_REPORT.md |
| Tracing (OpenTelemetry format) and dashboard | tracing.py, dashboard.py |
| Streamlit, container, rate limiting, caching | app.py, Dockerfile, clients.py |
| Responsible AI | docs/RESPONSIBLE_AI.md |

Not included yet: technical report and demo presentation (deferred by choice).

## Differences from the original proposal document
- Orchestration uses LangGraph when installed, with a hand-written loop as fallback.
- Tracing writes OpenTelemetry JSON locally instead of using Langfuse.
- There is no FastAPI service; Streamlit and the command line are the interfaces.
- Vectors use ChromaDB when installed, otherwise a NumPy matrix.
- The proposal says five companies; the project now covers six. Agree the scope with your mentor.
- The figure extractor was adjusted on these 12 reports, so lookup accuracy on them is optimistic compared with unseen reports.

## Acknowledgements
Reference project studied: github.com/sieduck/financial-report-rag (ideas compared in docs/COMPARISON.md; no code copied).
Models and services: bge-small-en-v1.5 (course embedding endpoint), the configured LLM endpoint,
optional LangGraph, ChromaDB, FlashRank and OpenTelemetry. Data: company annual reports, copyright of their publishers. Built with AI assistance (Claude);
follow your programme's rules on declaring it.
