"""
FILE: equitypulse/index.py
WHAT IT DOES: Hybrid retrieval.
  BM25 keyword search + dense (bge-small) search -> Reciprocal Rank Fusion -> reranker.
  Dense search uses ChromaDB when installed, otherwise a NumPy matrix. The reranker is FlashRank
  (cross-encoder) when installed, otherwise a transparent feature-based reranker.
  Company / fiscal-year / quarter metadata filters are applied first.
FLOW POSITION: Data preparation step 3 (build) and the `search_filings` tool (query time).
READS: data/index/chunks.jsonl, embeddings.npy, facts.json    WRITES: the same, during build
"""
import json
import math
from collections import Counter, defaultdict

import numpy as np

from . import facts as facts_mod
from . import backends, ingest, nlp

RETRIEVAL_MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        docs = [nlp.tokenize(t) for t in texts]
        self.lengths = [len(d) for d in docs]
        self.avg = sum(self.lengths) / max(len(docs), 1)
        self.postings = defaultdict(list)
        for i, d in enumerate(docs):
            for term, freq in Counter(d).items():
                self.postings[term].append((i, freq))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query):
        out = np.zeros(len(self.lengths))
        for term in set(nlp.tokenize(query)):
            for i, f in self.postings.get(term, []):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                out[i] += self.idf[term] * f * (self.k1 + 1) / (f + norm)
        return out


def feature_rerank(query, chunks, fused):
    """Fallback reranker: fusion score + query-term coverage + metric phrase + statement-section boost."""
    q_terms = set(nlp.tokenize(query))
    metrics = nlp.find_metrics(query)
    top = max(fused) if fused else 1.0
    out = []
    for chunk, f in zip(chunks, fused):
        low = chunk["text"].lower()
        coverage = len(q_terms & set(nlp.tokenize(low))) / max(len(q_terms), 1)
        phrase = any(s in low for m in metrics for s in nlp.METRIC_SYNONYMS[m])
        table = bool(metrics) and chunk["section"] in ("financial_statements", "mdna", "letter") and any(c.isdigit() for c in low)
        out.append(f / top + coverage + 0.4 * phrase + 0.2 * table)
    return out


class HybridIndex:
    def __init__(self, chunks, embeddings=None, embedder=None, facts=None, settings=None, persist=True):
        """`persist=False` (temporary copies: safety test, chunking experiment) keeps vectors in memory."""
        self.chunks, self.embeddings, self.embedder = chunks, embeddings, embedder
        self.settings, self.persist, self._store = settings, persist, None
        self.used = {}  # which implementations served the latest query (copied into the trace)
        self.facts = facts or []
        self.bm25 = BM25([c["text"] for c in chunks])

    @property
    def companies(self):
        return sorted({c["company"] for c in self.chunks})

    def years(self, company=None):
        return sorted({c["fy"] for c in self.chunks if c["fy"] and (company is None or c["company"] == company)})

    def annual_years(self, company=None):
        annual = sorted({c["fy"] for c in self.chunks if c["fy"] and c.get("period", "FY") == "FY"
                         and (company is None or c["company"] == company)})
        return annual or self.years(company)

    def quarters(self, company=None):
        """Loaded quarterly documents as sorted (fiscal_year, quarter) pairs."""
        return sorted({(c["fy"], int(c["period"][1])) for c in self.chunks if c.get("period", "FY") != "FY"
                       and (company is None or c["company"] == company)})

    def _mask(self, company=None, fy=None, quarter=None):
        mask = np.ones(len(self.chunks), dtype=bool)
        if company:
            mask &= np.array([c["company"] == company for c in self.chunks])
        years = np.array([c["fy"] for c in self.chunks])
        periods = np.array([c.get("period", "FY") for c in self.chunks])
        if quarter:  # a quarter question is answered from that quarter's documents only
            mask &= periods == f"Q{quarter}"
            if not mask.any():
                return mask
            return mask & (years == (fy or years[mask].max()))
        annual = periods == "FY"  # without a quarter, annual documents are preferred
        if fy:
            # figures for FY(n) are also printed as comparatives in the FY(n+1) report
            for choice in ((years == fy) & annual, (years == fy + 1) & annual, years == fy):
                if (mask & choice).any():
                    return mask & choice
            return mask & False
        return mask & annual if (mask & annual).any() else mask

    def _vector_store(self):
        if self._store is None:
            s = self.settings
            folder = s.index_dir / "chroma" if s and self.persist else None
            self._store_record = {}
            self._store = backends.make_store(s.vector_store if s else "builtin", folder, self.chunks,
                                              self.embeddings, self._store_record)
        self.used.update(self._store_record)
        return self._store

    def _dense(self, query, idx, pool):
        q = self.embedder.embed([query], is_query=True)[0]
        store = self._vector_store()
        try:
            return store.search(q, idx, {backends.scope_of(self.chunks[i]) for i in idx}, pool)
        except Exception as e:  # a broken vector database must not stop the answer
            backends.note(self.used, "vector_store", "numpy", f"{type(e).__name__}: {str(e)[:160]}")
            return backends.NumpyStore(self.embeddings).search(q, idx, None, pool)

    def ranker(self):
        s, setting = self.settings, self.settings.reranker if self.settings else "auto"
        if not backends.wanted(setting, "flashrank"):
            return None, ""
        if not s:
            return backends.flashrank_ranker()
        return backends.flashrank_ranker(s.rerank_model, s.results_dir / "cache" / "flashrank")

    def _rerank(self, query, order, fused):
        chunks = [self.chunks[i] for i in order]
        feat = feature_rerank(query, chunks, fused)
        ranker, reason = self.ranker()
        if ranker:
            try:
                ce = backends.flashrank_scores(ranker, query, [c["text"] for c in chunks])
                backends.note(self.used, "reranker", "flashrank")
                return [c + 0.25 * f for c, f in zip(ce, feat)]
            except Exception as e:
                reason = f"{type(e).__name__}: {str(e)[:160]}"
        backends.note(self.used, "reranker", "builtin", reason)
        return feat

    def search(self, query, k=5, company=None, fy=None, mode="hybrid_rerank", pool=30, quarter=None):
        idx = np.flatnonzero(self._mask(company, fy, quarter))
        if not len(idx):
            return []
        rankings = []
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            s = self.bm25.scores(query)
            rankings.append([int(i) for i in idx[np.argsort(-s[idx])] if s[i] > 0][:pool])
        if mode in ("dense", "hybrid", "hybrid_rerank") and self.embeddings is not None:
            rankings.append(self._dense(query, idx, pool))
        fused = defaultdict(float)
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                fused[i] += 1.0 / (60 + rank)  # Reciprocal Rank Fusion
        order = sorted(fused, key=lambda i: -fused[i])[:pool]
        scores = [fused[i] for i in order]
        if mode == "hybrid_rerank" and order:
            scores = self._rerank(query, order, scores)
            pairs = sorted(zip(order, scores), key=lambda p: -p[1])
            order, scores = [p[0] for p in pairs], [p[1] for p in pairs]
        return [dict(self.chunks[i], score=round(float(s), 4)) for i, s in list(zip(order, scores))[:k]]


def build_index(settings, embedder, strategy="section", log=print):
    """Ingest -> extract facts -> chunk -> embed -> save."""
    log(f"Reading documents from {settings.data_dir}")
    pages, manifest = ingest.build_pages(settings.data_dir, log=log, max_pages=settings.max_pages)
    if not pages:
        raise SystemExit(f"No readable documents in {settings.data_dir}. Copy your annual report PDFs there.")
    facts = facts_mod.extract_facts(pages)
    chunks = ingest.chunk_pages(pages, strategy)
    documents = sum("skipped" not in m for m in manifest)  # one file is one document
    log(f"{documents} documents, {len(pages)} pages, {len(chunks)} chunks, {len(facts)} structured facts")
    log("Embedding chunks (cached, safe to re-run)...")
    embeddings = embedder.embed([c["text"] for c in chunks], progress=True)
    d = settings.index_dir
    ingest.save_jsonl(d / "pages.jsonl", pages)
    ingest.save_jsonl(d / "chunks.jsonl", chunks)
    np.save(d / "embeddings.npy", embeddings)
    (d / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(
        {"files": manifest, "documents": documents, "pages": len(pages), "chunks": len(chunks), "chunk_strategy": strategy,
         "embedding_model": settings.emb_model, "test_data": settings.test_mode}, indent=2), encoding="utf-8")
    return HybridIndex(chunks, embeddings, embedder, facts, settings)


def load_index(settings, embedder):
    d = settings.index_dir
    if not (d / "chunks.jsonl").exists():
        raise SystemExit("No index yet. Run:  python -m equitypulse ingest")
    facts = json.loads((d / "facts.json").read_text(encoding="utf-8"))
    return HybridIndex(ingest.load_jsonl(d / "chunks.jsonl"), np.load(d / "embeddings.npy"), embedder, facts, settings)
