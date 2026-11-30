"""
FILE: equitypulse/baseline.py
WHAT IT DOES: The "before" system required by Track B: one prompt, one LLM call, dense retrieval only,
  no tools, no critic (similar to the reference project). Four prompting strategies are compared:
  zero_shot, few_shot_json (structured output), chain_of_thought, decomposition.
FLOW POSITION: Evaluation only. Run before judging what the agent adds.
READS: HybridIndex        WRITES: traces
"""
from .agents import EVIDENCE_CHARS, parse_json
from .tracing import Tracer

STRATEGIES = {
    "zero_shot": "Answer the question using only the context. Cite passages like [E1]. If the context lacks the answer, say INSUFFICIENT EVIDENCE.",
    "few_shot_json": 'Reply with JSON only: {"answer": "...", "citations": ["E1"]}. Use only the context.\n'
                     'Example: {"answer": "Revenue was 1,234 crore [E2].", "citations": ["E2"]}\n'
                     'Example: {"answer": "INSUFFICIENT EVIDENCE", "citations": []}',
    "chain_of_thought": "Think step by step using only the context. Then write a last line starting 'FINAL:' with the answer and citations like [E1].",
    "decomposition": "First list the facts the question needs. Then find each in the context with its citation. Then write a last line starting 'FINAL:' with the answer.",
}


def ask(question, settings, index, llm, strategy="zero_shot", tag=""):
    tracer = Tracer(settings, question, f"baseline:{strategy}", tag=tag)
    span = tracer.start("tool:dense_search", "tool", args={"query": question})
    try:
        hits = index.search(question, k=4, mode="dense")
        tracer.end(span, evidence=[f"{h['file']} p{h['page']}" for h in hits])
        context = "\n\n".join(f"[E{i}] {h['text'][:EVIDENCE_CHARS]}" for i, h in enumerate(hits, 1))
        reply = llm.chat([{"role": "system", "content": STRATEGIES[strategy]},
                          {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"}],
                         tracer, "llm:baseline", max_tokens=600, json_mode=strategy == "few_shot_json")
        verdict, answer = "unverified", reply
        if strategy == "few_shot_json":
            try:
                answer = str(parse_json(reply)["answer"])
            except (ValueError, KeyError, TypeError):
                verdict = "bad_json"
        elif "FINAL:" in reply:
            answer = reply.split("FINAL:")[-1].strip()
        if "INSUFFICIENT EVIDENCE" in answer.upper():
            verdict = "abstained"
    except Exception as e:
        hits, answer, verdict = [], f"{type(e).__name__}: {str(e)[:200]}", "error"
    sources = [{"id": f"E{i}", "company": h["company"], "fy": h["fy"], "period": h.get("period", "FY"), "file": h["file"], "page": h["page"],
                "text": h["text"][:500]} for i, h in enumerate(hits, 1)]
    tracer.trace["backends"].update(index.used)
    return tracer.finish({"answer": answer, "verdict": verdict, "reason": "", "sources": sources, "tool_errors": [], "first_problems": []})
