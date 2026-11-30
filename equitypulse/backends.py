"""
FILE: equitypulse/backends.py
WHAT IT DOES: Optional libraries, each with the original code as fallback.
    orchestrator   LangGraph             -> built-in loop
    vector store   ChromaDB              -> NumPy matrix
    reranker       FlashRank             -> feature reranker
    tracing        OpenTelemetry SDK     -> built-in JSON traces (these are always written)
  Setting values: auto (default: use the library if it works), the library name, or builtin.
  A library that is missing or fails never stops a query; the reason is recorded in the trace.
  `python -m equitypulse backends` runs each real library once and reports PASS / NOT INSTALLED / FAIL.
FLOW POSITION: Used by agents.py, index.py and tracing.py.
"""
import hashlib
import importlib
import json
import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np

log = logging.getLogger("equitypulse")

MODULES = {"langgraph": "langgraph.graph", "chroma": "chromadb", "flashrank": "flashrank", "otel": "opentelemetry.sdk.trace"}
# FlashRank also ships LLM-based list rankers; only its small cross-encoders are allowed here.
CROSS_ENCODERS = ("ms-marco-TinyBERT-L-2-v2", "ms-marco-MiniLM-L-12-v2")


def load(name):
    """Return (module, "") or (None, reason)."""
    try:
        return importlib.import_module(MODULES[name]), ""
    except Exception as e:  # ImportError, or a broken native dependency
        return None, f"{type(e).__name__}: {str(e)[:160]}"


def wanted(setting, name):
    return setting in ("auto", name)


def note(record, part, used, reason=""):
    """Remember which implementation actually ran (stored in each trace)."""
    record[part] = used if not reason else f"{used} (fallback: {reason})"
    if reason:
        log.debug("%s: using %s because %s", part, used, reason)


# ---------------------------------------------------------------- LangGraph
def run_steps(setting, nodes, start, ctx, record):
    """
    Run a small state machine. `nodes` maps name -> function(ctx) -> next node name or None.
    The same node functions run under LangGraph and under the built-in loop, so behaviour cannot drift.
    """
    reason, started = "", []
    if wanted(setting, "langgraph"):
        graph_mod, reason = load("langgraph")
        if graph_mod:
            try:
                app = _compile(graph_mod, nodes, start, started)
            except Exception as e:
                reason = f"{type(e).__name__}: {str(e)[:160]}"
            else:
                note(record, "orchestrator", "langgraph")
                try:
                    app.invoke({"ctx": ctx, "step": start}, {"recursion_limit": 25})
                    return ctx
                except Exception as e:
                    if started:  # a step already ran: do not repeat LLM calls, report the error
                        raise
                    reason = f"{type(e).__name__}: {str(e)[:160]}"
    note(record, "orchestrator", "builtin", reason)
    step, count = start, 0
    while step:
        count += 1
        if count > 25:
            raise RuntimeError("state machine did not terminate")
        step = nodes[step](ctx)
    return ctx


def _compile(graph_mod, nodes, start, started):
    from typing import Any, TypedDict

    class GraphState(TypedDict):
        ctx: Any
        step: Any

    def wrap(name):
        def node(state):
            started.append(name)
            following = nodes[name](state["ctx"])
            return {"ctx": state["ctx"], "step": following}
        return node

    builder = graph_mod.StateGraph(GraphState)
    for name in nodes:
        builder.add_node(name, wrap(name))
    builder.add_edge(graph_mod.START, start)
    targets = {name: name for name in nodes}
    targets["__done__"] = graph_mod.END
    for name in nodes:
        builder.add_conditional_edges(name, lambda state: state["step"] or "__done__", targets)
    return builder.compile()


# ---------------------------------------------------------------- vector store
class NumpyStore:
    name = "numpy"

    def __init__(self, embeddings):
        self.embeddings = embeddings

    def search(self, query_vector, rows, scopes, n):
        sims = self.embeddings[rows] @ query_vector
        return [int(i) for i in rows[np.argsort(-sims)]][:n]


class ChromaStore:
    """
    Persistent ChromaDB collection holding our own embeddings (Chroma never calls an embedding model).
    `scope` = company|fy|period, so Chroma's metadata filter selects exactly the rows the index mask selects.
    """
    name = "chroma"

    def __init__(self, folder, chunks, embeddings):
        chromadb, reason = load("chroma")
        if not chromadb:
            raise ImportError(reason)
        from chromadb.config import Settings as ChromaSettings
        client = chromadb.PersistentClient(path=str(folder), settings=ChromaSettings(anonymized_telemetry=False))
        digest = hashlib.sha256(json.dumps([[c["chunk_id"], scope_of(c), c["text"]] for c in chunks]).encode())
        digest.update(np.ascontiguousarray(embeddings, dtype=np.float32).tobytes())
        name = "ep-" + digest.hexdigest()[:24]  # changes whenever the corpus changes
        self.collection = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"},
                                                          embedding_function=None)
        if self.collection.count() != len(chunks):
            for start in range(0, len(chunks), 500):
                part = range(start, min(start + 500, len(chunks)))
                self.collection.upsert(ids=[str(i) for i in part],
                                       embeddings=[embeddings[i].tolist() for i in part],
                                       metadatas=[{"scope": scope_of(chunks[i])} for i in part])
        for old in client.list_collections():  # drop collections of earlier corpora
            old_name = getattr(old, "name", old)
            if str(old_name).startswith("ep-") and old_name != name:
                client.delete_collection(old_name)

    def search(self, query_vector, rows, scopes, n):
        result = self.collection.query(query_embeddings=[query_vector.tolist()], n_results=min(n, len(rows)),
                                       where={"scope": {"$in": sorted(scopes)}}, include=["distances"])
        return [int(i) for i in result["ids"][0]]


def scope_of(chunk):
    return f"{chunk['company']}|{chunk['fy']}|{chunk.get('period', 'FY')}"


def make_store(setting, folder, chunks, embeddings, record):
    reason = ""
    if folder and wanted(setting, "chroma"):
        try:
            store = ChromaStore(Path(folder), chunks, embeddings)
            note(record, "vector_store", "chroma")
            return store
        except Exception as e:
            reason = f"{type(e).__name__}: {str(e)[:160]}"
    note(record, "vector_store", "numpy", reason)
    return NumpyStore(embeddings)


# ---------------------------------------------------------------- reranker
_rankers = {}


def flashrank_ranker(model="ms-marco-TinyBERT-L-2-v2", cache_dir=None):
    """Return (ranker, "") or (None, reason). The model (a few MB) is downloaded on first use."""
    if model not in CROSS_ENCODERS:
        return None, f"model {model!r} is not an allowed cross-encoder {CROSS_ENCODERS}"
    key = (model, str(cache_dir))
    if key not in _rankers:
        flashrank, reason = load("flashrank")
        if not flashrank:
            _rankers[key] = (None, reason)
        else:
            try:
                kwargs = {"model_name": model, "max_length": 512, "log_level": "WARNING"}
                if cache_dir:
                    kwargs["cache_dir"] = str(cache_dir)
                _rankers[key] = (flashrank.Ranker(**kwargs), "")
            except Exception as e:  # model download blocked, corrupt cache ...
                if cache_dir:  # FlashRank never re-downloads over a half-extracted folder: remove it
                    shutil.rmtree(Path(cache_dir) / model, ignore_errors=True)
                    (Path(cache_dir) / f"{model}.zip").unlink(missing_ok=True)
                _rankers[key] = (None, f"{type(e).__name__}: {str(e)[:160]}")
    return _rankers[key]


def flashrank_scores(ranker, query, texts):
    from flashrank import RerankRequest
    passages = [{"id": i, "text": t} for i, t in enumerate(texts)]
    ranked = ranker.rerank(RerankRequest(query=query, passages=passages))
    scores = {r["id"]: float(r["score"]) for r in ranked}
    return [scores[i] for i in range(len(texts))]


# ---------------------------------------------------------------- OpenTelemetry SDK
_providers = {}


def otel_emit(trace, results_dir, endpoint=""):
    """
    Replay one finished trace through the OpenTelemetry SDK with its real timestamps.
    Writes results/traces/otel_sdk_spans.jsonl; with `endpoint`, also sends OTLP/HTTP (needs
    opentelemetry-exporter-otlp-proto-http). Prompts are span attributes: only send to a collector you trust.
    """
    from datetime import datetime

    from opentelemetry import trace as api
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult

    path = Path(results_dir) / "traces" / "otel_sdk_spans.jsonl"
    key = (str(path), endpoint)
    if key not in _providers:
        class JsonlExporter(SpanExporter):
            def export(self, spans):
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    for span in spans:
                        f.write(json.dumps(json.loads(span.to_json()), ensure_ascii=False) + "\n")
                return SpanExportResult.SUCCESS

            def shutdown(self):
                pass

        provider = TracerProvider(resource=Resource.create({"service.name": "equitypulse-ai"}))
        provider.add_span_processor(SimpleSpanProcessor(JsonlExporter()))
        if endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            # Batch processor: sends from a background thread, so a slow or dead collector never delays an answer
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=5)))
        _providers[key] = provider
    tracer = _providers[key].get_tracer("equitypulse")
    base = int(datetime.fromisoformat(trace["started"]).timestamp() * 1e9)
    root = tracer.start_span(f"query:{trace['system']}", start_time=base)
    for name in ("trace_id", "question", "system", "verdict", "model", "model_compliant", "test_data"):
        root.set_attribute(f"equitypulse.{name}", str(trace.get(name, "")))
    parent = api.set_span_in_context(root)
    for s in trace["spans"]:
        start = base + int(s["start_ms"] * 1e6)
        child = tracer.start_span(s["name"], context=parent, start_time=start)
        child.set_attribute("equitypulse.kind", s["kind"])
        for k, v in s["attrs"].items():
            child.set_attribute(k, v if isinstance(v, (str, bool, int, float)) else json.dumps(v, default=str))
        if s["status"] == "error":
            child.set_status(api.Status(api.StatusCode.ERROR))
        child.end(end_time=start + int(s.get("duration_ms", 0) * 1e6))
    root.end(end_time=base + int(trace["duration_ms"] * 1e6))
    return path


# ---------------------------------------------------------------- self check
def _check_langgraph(tmp):
    record, ctx = {}, {"n": 0, "path": []}

    def first(c):
        c["path"].append("a")
        c["n"] += 1
        return "b"

    def second(c):
        c["path"].append("b")
        return "a" if c["n"] < 2 else None

    run_steps("langgraph", {"a": first, "b": second}, "a", ctx, record)
    assert record["orchestrator"] == "langgraph", record["orchestrator"]
    assert ctx["path"] == ["a", "b", "a", "b"], ctx["path"]


def _check_chroma(tmp):
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(40, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    chunks = [{"chunk_id": str(i), "company": "A" if i % 2 else "B", "fy": 2025, "text": str(i)} for i in range(40)]
    rows = np.array([i for i in range(40) if i % 2])
    store = ChromaStore(Path(tmp) / "chroma", chunks, vectors)
    got = store.search(vectors[7], rows, {"A|2025|FY"}, 5)
    exact = NumpyStore(vectors).search(vectors[7], rows, None, 5)
    assert got[0] == 7 and set(got) <= set(rows.tolist()), got
    assert len(set(got) & set(exact)) >= 4, (got, exact)


def _check_flashrank(tmp, model="ms-marco-TinyBERT-L-2-v2", cache_dir=None):
    ranker, reason = flashrank_ranker(model, cache_dir)
    assert ranker, reason
    scores = flashrank_scores(ranker, "What are the cyber security risks?",
                              ["The board declared a final dividend.", "Cyber security attacks are a key risk."])
    assert scores[1] > scores[0], scores


def _check_otel(tmp):
    trace = {"trace_id": "t", "started": "2026-01-01T00:00:00+00:00", "system": "check", "question": "q",
             "duration_ms": 5.0, "spans": [{"name": "tool:x", "kind": "tool", "start_ms": 1.0, "duration_ms": 2.0,
                                            "status": "error", "attrs": {"args": {"a": 1}}}]}
    path = otel_emit(trace, tmp)
    spans = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {s["name"] for s in spans} == {"tool:x", "query:check"}, spans
    assert len({s["context"]["trace_id"] for s in spans}) == 1, "spans are not in one trace"


CHECKS = {"langgraph": _check_langgraph, "chroma": _check_chroma, "flashrank": _check_flashrank, "otel": _check_otel}


def self_check(log=print, settings=None):
    """Run each real library once. Returns {name: status}. With settings, FlashRank uses the app's model folder."""
    results = {}
    for name, check in CHECKS.items():
        module, reason = load(name)
        if not module:
            results[name] = "NOT INSTALLED"
            log(f"  {name:10s} NOT INSTALLED  ({reason}) -> built-in fallback will be used")
            continue
        try:
            # ignore_cleanup_errors: Windows keeps ChromaDB files open until the process ends
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                if name == "flashrank" and settings:  # test exactly the model and folder the app will use
                    check(tmp, settings.rerank_model, settings.results_dir / "cache" / "flashrank")
                else:
                    check(tmp)
            results[name] = "PASS"
            log(f"  {name:10s} PASS")
        except Exception as e:
            results[name] = "FAIL"
            log(f"  {name:10s} FAIL  {type(e).__name__}: {str(e)[:300]}")
    return results
