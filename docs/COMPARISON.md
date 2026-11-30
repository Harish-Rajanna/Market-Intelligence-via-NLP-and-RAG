# Compared with the reference project
*This file: what is different from github.com/sieduck/financial-report-rag. These are design differences;
performance claims need your own measured results.*

| Area | Reference project | Market Intelligence |
|---|---|---|
| Retrieval | dense KNN, optional FlashRank | BM25 + dense + rank fusion + reranker, metadata filters |
| Chunking | fixed word windows | three strategies, compared; section-aware default |
| Reasoning | one prompt, one call | supervisor and specialist agents, code critic plus LLM reviewer, abstention |
| Arithmetic | done by the model | done in Python tools |
| NLP | parsing only | entities, figure extraction, PII, injection, tone, events |
| Conversation | single-turn retrieval | follow-up memory |
| Evaluation | LLM judge, 21 questions | 80 questions, deterministic scoring, recall@k, ablations, failure taxonomy |
| Observability | timing and token log | span-level traces, OTLP export, dashboard |
| Safety | abstains when not found | red-team prompts and poisoned-document tests |

Its evaluation notes that reranking did not always help and that retrieval was not measured separately.
This project measures retrieval on its own so that question can be answered for your corpus.

The reference results are not comparable with yours: different documents, questions, models and scoring.
