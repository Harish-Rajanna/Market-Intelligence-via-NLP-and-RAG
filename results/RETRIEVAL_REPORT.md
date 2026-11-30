# Retrieval experiments

Vector store: chroma.

Reranker used: FlashRank cross-encoder + features.

## Retrieval mode (section-aware chunks)

| mode | n | recall@1 | recall@3 | recall@5 | recall@8 | mrr |
|---|---|---|---|---|---|---|
| bm25 | 38 | 0.368 | 0.632 | 0.789 | 0.842 | 0.534 |
| dense | 38 | 0.395 | 0.737 | 0.816 | 0.842 | 0.569 |
| hybrid | 38 | 0.474 | 0.658 | 0.789 | 0.868 | 0.593 |
| hybrid_rerank | 38 | 0.526 | 0.684 | 0.816 | 0.868 | 0.637 |
