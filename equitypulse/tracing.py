"""
FILE: equitypulse/tracing.py
WHAT IT DOES: Observability. Every query becomes one trace made of timed spans
  (guard, planner, each tool, each LLM call, verifier). Also exports OpenTelemetry (OTLP/JSON)
  so the same traces can be loaded into any OTel-compatible viewer.
FLOW POSITION: Wraps every step in agents.py and baseline.py. Read by dashboard.py.
WRITES: results/traces/traces.jsonl, results/traces/otlp_traces.json
"""
import hashlib
import json
import re
import time
import uuid
from datetime import datetime, timezone

from . import backends

SECRET_RE = re.compile(r"\b(?:sk|gsk)[-_][A-Za-z0-9_\-]{12,}")


def scrub(value):
    """Remove anything that looks like an API key before it can reach disk."""
    if isinstance(value, str):
        return SECRET_RE.sub("[SECRET]", value)[:6000]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return value


class Tracer:
    def __init__(self, settings, question, system="agent", session_id="", tag=""):
        self.s = settings
        self.t0 = time.perf_counter()
        self.trace = {"trace_id": uuid.uuid4().hex, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "question": scrub(question), "system": system, "session_id": session_id, "tag": tag,
                      "model": settings.llm_model, "embedding_model": settings.emb_model,
                      "model_compliant": settings.model_compliant, "test_data": settings.test_mode, "backends": {}, "spans": []}

    def start(self, name, kind, **attrs):
        span = {"span_id": uuid.uuid4().hex[:16], "name": name, "kind": kind,
                "start_ms": round((time.perf_counter() - self.t0) * 1000, 1), "status": "ok", "attrs": scrub(attrs)}
        self.trace["spans"].append(span)
        return span

    def end(self, span, status="ok", **attrs):
        span["duration_ms"] = round((time.perf_counter() - self.t0) * 1000 - span["start_ms"], 1)
        span["status"] = status
        span["attrs"].update(scrub(attrs))

    def finish(self, result: dict):
        llm = [s for s in self.trace["spans"] if s["kind"] == "llm"]
        self.trace.update(scrub(result))
        self.trace.update(
            duration_ms=round((time.perf_counter() - self.t0) * 1000, 1), llm_calls=len(llm),
            tool_calls=sum(s["kind"] == "tool" for s in self.trace["spans"]),
            tokens_in=sum(s["attrs"].get("tokens_in", 0) for s in llm),
            tokens_out=sum(s["attrs"].get("tokens_out", 0) for s in llm),
            cached_llm_calls=sum(bool(s["attrs"].get("cached")) for s in llm))
        self._mirror_to_otel()
        path = self.s.results_dir / "traces" / "traces.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.trace, ensure_ascii=False) + "\n")
        return self.trace


    def _mirror_to_otel(self):
        """Send the finished trace through the OpenTelemetry SDK; a failure never loses the answer."""
        record, reason = self.trace["backends"], ""
        if backends.wanted(self.s.tracing_backend, "otel"):
            module, reason = backends.load("otel")
            if module:
                try:
                    backends.otel_emit(self.trace, self.s.results_dir, self.s.otel_endpoint)
                    backends.note(record, "tracing", "otel")
                    return
                except Exception as e:
                    reason = f"{type(e).__name__}: {str(e)[:160]}"
        backends.note(record, "tracing", "builtin", reason)


def export_otlp(traces, path):
    """Convert saved traces to the OpenTelemetry OTLP/JSON format."""
    attr = lambda k, v: {"key": k, "value": {"stringValue": str(v)}}
    spans = []
    for t in traces:
        base = int(datetime.fromisoformat(t["started"]).timestamp() * 1e9)
        root = hashlib.sha1(t["trace_id"].encode()).hexdigest()[:16]
        spans.append({"traceId": t["trace_id"], "spanId": root, "name": f"query:{t['system']}", "kind": 1,
                      "startTimeUnixNano": str(base), "endTimeUnixNano": str(base + int(t["duration_ms"] * 1e6)),
                      "attributes": [attr("question", t["question"]), attr("verdict", t.get("verdict", ""))]})
        for s in t["spans"]:
            start = base + int(s["start_ms"] * 1e6)
            spans.append({"traceId": t["trace_id"], "spanId": s["span_id"], "parentSpanId": root, "name": s["name"],
                          "kind": 1, "startTimeUnixNano": str(start),
                          "endTimeUnixNano": str(start + int(s.get("duration_ms", 0) * 1e6)),
                          "status": {"code": 2 if s["status"] == "error" else 1},
                          "attributes": [attr(k, v) for k, v in s["attrs"].items()]})
    doc = {"resourceSpans": [{"resource": {"attributes": [attr("service.name", "equitypulse-ai")]},
                              "scopeSpans": [{"scope": {"name": "equitypulse"}, "spans": spans}]}]}
    path.write_text(json.dumps(doc), encoding="utf-8")
