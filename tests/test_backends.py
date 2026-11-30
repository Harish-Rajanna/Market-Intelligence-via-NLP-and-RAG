"""
FILE: tests/test_backends.py
WHAT IT DOES: (1) Fallback tests: pretend a library is missing or broken; the app must still answer.
  (2) Real-library tests: run only where the library is installed (otherwise SKIPPED, not passed).
RUN: python -m pytest -q -rs        (-rs lists what was skipped and why)
"""
from dataclasses import replace

import numpy as np
import pytest

from equitypulse import backends
from equitypulse.agents import Agent
from equitypulse.clients import LLMClient
from equitypulse.index import HybridIndex
from tests import mock_api
from tests.test_quarterly import env  # noqa: F401  (shared fixture)

BUILTIN = dict(orchestrator="builtin", vector_store="builtin", reranker="builtin", tracing_backend="builtin")
QUESTION = "What was Acme revenue in FY26?"


def ask(env, **settings):
    s, index = env
    s = replace(s, **settings)
    local = HybridIndex(index.chunks, index.embeddings, index.embedder, index.facts, s)
    mock_api.STATE.update(rate_limit_once=False, planner_bad_once=False)
    return Agent(s, local, LLMClient(s, use_cache=False), planner="rules").ask(QUESTION + " What are the risks?")


def missing(monkeypatch, *names):
    real = backends.load
    monkeypatch.setattr(backends, "load", lambda n: (None, "ModuleNotFoundError: simulated") if n in names else real(n))
    monkeypatch.setattr(backends, "_rankers", {})


def test_all_libraries_missing(env, monkeypatch):
    missing(monkeypatch, "langgraph", "chroma", "flashrank", "otel")
    t = ask(env)
    assert t["verdict"].startswith("verified") and "50,000" in t["answer"]
    used = t["backends"]
    for part, fallback in (("orchestrator", "builtin"), ("vector_store", "numpy"), ("reranker", "builtin"), ("tracing", "builtin")):
        assert used[part].startswith(fallback) and "simulated" in used[part], used


def test_builtin_can_be_forced(env):
    used = ask(env, **BUILTIN)["backends"]
    assert used == {"orchestrator": "builtin", "vector_store": "numpy", "reranker": "builtin", "tracing": "builtin"}


def test_vector_database_failure_during_a_query(env, monkeypatch):
    class Broken:
        def __init__(self, *a):
            pass

        def search(self, *a):
            raise RuntimeError("database is locked")

    monkeypatch.setattr(backends, "ChromaStore", Broken)
    t = ask(env, vector_store="chroma")
    assert t["verdict"].startswith("verified") and "database is locked" in t["backends"]["vector_store"]


def test_reranker_failure_during_a_query(env, monkeypatch):
    monkeypatch.setattr(backends, "flashrank_ranker", lambda *a, **k: (object(), ""))
    monkeypatch.setattr(backends, "flashrank_scores", lambda *a: (_ for _ in ()).throw(RuntimeError("onnx failed")))
    t = ask(env, reranker="flashrank")
    assert t["verdict"].startswith("verified") and "onnx failed" in t["backends"]["reranker"]


def test_tracing_failure_keeps_the_answer(env, monkeypatch):
    monkeypatch.setattr(backends, "load", lambda n: (object(), ""))
    monkeypatch.setattr(backends, "otel_emit", lambda *a: (_ for _ in ()).throw(RuntimeError("exporter down")))
    t = ask(env, orchestrator="builtin", vector_store="builtin", reranker="builtin", tracing_backend="otel")
    assert t["verdict"].startswith("verified") and "exporter down" in t["backends"]["tracing"]


def test_state_machine_builtin():
    seen, ctx, record = [], {}, {}
    nodes = {"a": lambda c: seen.append("a") or "b", "b": lambda c: seen.append("b")}
    backends.run_steps("builtin", nodes, "a", ctx, record)
    assert seen == ["a", "b"]
    with pytest.raises(RuntimeError, match="did not terminate"):
        backends.run_steps("builtin", {"a": lambda c: "a"}, "a", {}, {})


def test_llm_reranker_models_are_refused():
    ranker, reason = backends.flashrank_ranker("rank_zephyr_7b_v1_full")
    assert ranker is None and "cross-encoder" in reason


# ---------------------------------------------------------------- real libraries
def test_real_langgraph_gives_the_same_answer(env):
    pytest.importorskip("langgraph")
    backends._check_langgraph(None)
    a, b = ask(env, **BUILTIN), ask(env, **{**BUILTIN, "orchestrator": "langgraph"})
    assert b["backends"]["orchestrator"] == "langgraph"
    assert (a["answer"], a["verdict"], [x["name"] for x in a["spans"]]) == \
           (b["answer"], b["verdict"], [x["name"] for x in b["spans"]])


def test_real_chroma_matches_numpy(env, tmp_path):
    pytest.importorskip("chromadb")
    backends._check_chroma(tmp_path)
    s, index = env
    store = backends.ChromaStore(tmp_path / "db", index.chunks, index.embeddings)
    rows = np.arange(len(index.chunks))
    scopes = {backends.scope_of(c) for c in index.chunks}
    got = store.search(index.embeddings[0], rows, scopes, len(rows))
    assert got[0] == 0 or np.isclose(index.embeddings[got[0]] @ index.embeddings[0], 1.0)
    t = ask(env, **{**BUILTIN, "vector_store": "chroma"})
    assert t["backends"]["vector_store"] == "chroma", t["backends"]


def test_real_flashrank(env):
    pytest.importorskip("flashrank")
    if not backends.flashrank_ranker()[0]:
        pytest.skip("FlashRank installed but its model could not be downloaded: " + backends.flashrank_ranker()[1])
    backends._check_flashrank(None)
    t = ask(env, **{**BUILTIN, "reranker": "flashrank"})
    assert t["backends"]["reranker"] == "flashrank", t["backends"]


def test_real_opentelemetry(env, tmp_path):
    pytest.importorskip("opentelemetry.sdk")
    backends._check_otel(tmp_path)
    t = ask(env, **{**BUILTIN, "tracing_backend": "otel"})
    assert t["backends"]["tracing"] == "otel", t["backends"]
