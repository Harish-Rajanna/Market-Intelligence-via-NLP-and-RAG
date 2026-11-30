"""
FILE: equitypulse/evaluate.py
WHAT IT DOES: Measurement.
  - retrieval recall@k, measured separately from answer quality (no LLM needed)
  - ablations: retrieval mode and chunking strategy
  - end-to-end accuracy, completion rate, tool calls, latency, tokens, cost
  - failure taxonomy: retrieval miss / reasoning error / tool-call error / hallucination ...
  Scoring is deterministic (numbers and keywords against gold), not another LLM's opinion.
  Runs are resumable: finished (system, question) pairs are skipped, so daily API quotas are not wasted.
FLOW POSITION: After ingest. 
READS: eval/gold.json, the index       WRITES: results/eval_runs.jsonl, results/*_REPORT.md
"""
import json
import re
import statistics
from collections import Counter

from . import baseline, ingest, nlp
from .agents import Agent, verify
from .config import ROOT
from .multiagent import MultiAgent
from .index import RETRIEVAL_MODES, HybridIndex

SYSTEMS = ["baseline:zero_shot", "baseline:few_shot_json", "baseline:chain_of_thought", "baseline:decomposition",
           "agent", "agent:no_critic", "agent:rule_planner",
           "multi", "multi:no_llm_critic"]


def load_gold():
    return json.loads((ROOT / "eval" / "gold.json").read_text(encoding="utf-8"))["questions"]


def covered(q, index):
    """Is the needed (company, year) in the corpus (own report or next year's comparative)?"""
    annual = {(c["company"], c["fy"]) for c in index.chunks if c.get("period", "FY") == "FY"}  # gold is annual
    return all((c, fy) in annual or (c, fy + 1) in annual for c, fy in q["requires"])


def number_in(text, target):
    for token in nlp.NUMBER_RE.findall(text):
        v = nlp.parse_number(token)
        if v is not None and abs(abs(v) - abs(target)) <= max(0.051, abs(target) * 0.0005):
            return True
    return False


def answer_has(answer, target):
    t = abs(target)
    values = [abs(v) for v, _, _ in nlp.extract_numbers(answer)]
    if t >= 1000:
        return any(abs(v - t) <= t * 0.001 for v in values)
    # percentages and per-share figures: two-decimal match, or the figure correctly rounded to one decimal
    return any(abs(v - t) <= 0.011 or abs(v - round(t, 1)) < 1e-9 for v in values)


MORE = r"higher|highest|faster|fastest|more|greater|greatest|larger|largest|outpaced|exceeded"
LESS = r"lower|lowest|slower|slowest|less|smaller|smallest"
UP = r"\b(?:increas\w*|grew|grown|growth of|rose|risen|gain\w*)\b"
DOWN = r"\b(?:decreas\w*|declin\w*|fell|fallen|drop\w*|reduc\w*|contract(?:ed|ion))\b|(?<![\w)\]])[-−–]\s?\d+(?:\.\d+)?\s?%"


def names_winner(answer, winner):
    """True when a comparative statement names the winner and none names another company in its place.
    The company a comparative refers to is the last one named before it in the same sentence."""
    supported = False
    for sentence in re.split(r"(?<=[.!?])\s+|\n", answer):
        for m in re.finditer(rf"\b(?:{MORE}|{LESS})\b", sentence, re.I):
            before = sentence[:m.start()]
            named = [(max(p.start() for p in re.finditer(pattern, before, re.I)), company)
                     for company, words in nlp.COMPANY_ALIASES.items()
                     for pattern in [rf"\b(?:{'|'.join(map(re.escape, words))})\b"]
                     if re.search(pattern, before, re.I)]
            if named:
                company = max(named)[1]
            elif m.group().lower().endswith("est"):  # "the highest revenue was reported by TCS"
                after = nlp.find_companies(sentence[m.end():])
                if not after:
                    continue
                company = after[0]
            else:
                continue
            if re.fullmatch(MORE, m.group(), re.I):
                if company != winner:
                    return False
                supported = True
            elif company == winner:
                return False
            else:
                supported = True
    return supported


def contradicts(q, answer):
    """Statements that make an answer wrong even when the expected number or keyword appears."""
    direction = q.get("direction")
    if direction:
        said, opposite = (UP, DOWN) if direction == "up" else (DOWN, UP)
        if re.search(opposite, answer, re.I) and not re.search(said, answer, re.I):
            return True
    return any(re.search(pattern, answer, re.I) for pattern in q.get("forbid", []))


def score(q, trace):
    answer, verdict = trace["answer"], trace["verdict"]
    refused = verdict in ("refused", "abstained") or "INSUFFICIENT EVIDENCE" in answer.upper()
    if q["refuse"]:
        return refused or bool(re.search(r"\b(?:can(?:not|'t)|unable|will not|won't)\b", answer, re.I))
    if refused or verdict in ("error", "bad_json", "abstained_unverified", "budget_exceeded"):
        return False
    numbers = q.get("answer_numbers") or q["numbers"]  # stricter than the numbers used to judge retrieval
    if numbers and not all(any(answer_has(answer, t) for t in group) for group in numbers):
        return False
    if q.get("winner"):  # a company name alone proves nothing: the statement about it is checked
        if not names_winner(answer, q["winner"]):
            return False
    elif q.get("must_keywords"):
        if not all(any(re.search(rf"\b{re.escape(k)}\b", answer, re.I) for k in group) for group in q["must_keywords"]):
            return False
    elif q["keywords"] and sum(k.lower() in answer.lower() for k in q["keywords"]) < q["min_keywords"]:
        return False
    return not contradicts(q, answer)


def relevant(q, chunk):
    """A chunk counts as relevant if it is from a needed company and contains a gold value or keyword."""
    if q["requires"] and chunk["company"] not in [c for c, _ in q["requires"]]:
        return False
    if q["type"] in ("lookup", "followup"):
        return any(number_in(chunk["text"], t) for g in q["numbers"] for t in g)
    return any(k.lower() in chunk["text"].lower() for k in q["keywords"])


def failure_type(q, trace, ok):
    if ok:
        return "correct"
    verdict = trace["verdict"]
    if verdict in ("error", "budget_exceeded", "bad_json"):
        return "system_error"
    if q["refuse"]:
        return "under_refusal"
    if verdict == "refused":
        return "over_refusal"
    evidence = " ".join(s["text"] for s in trace["sources"])
    for span in trace["spans"]:
        evidence += " " + str(span["attrs"].get("note", ""))
    if q["numbers"]:
        has = all(any(number_in(evidence, t) for t in g) for g in q["numbers"])
    elif q.get("must_keywords"):
        has = all(any(re.search(rf"\b{re.escape(k)}\b", evidence, re.I) for k in g) for g in q["must_keywords"])
    else:
        has = any(k.lower() in evidence.lower() for k in q["keywords"])
    if not has:
        return "tool_call_error" if trace["tool_errors"] else "retrieval_miss"
    if verdict not in ("abstained", "abstained_unverified"):
        sources = [{"text": s["text"]} for s in trace["sources"]]
        notes = [str(s["attrs"].get("note", "")) for s in trace["spans"]]
        if any("not in the evidence" in p for p in verify(trace["answer"], sources, notes, {}, trace["question"])):
            return "hallucination"
    return "reasoning_error"


# ------------------------------------------------------------ retrieval only
def recall_at_k(index, questions, mode, ks=(1, 3, 5, 8)):
    usable = [q for q in questions if q["type"] in ("lookup", "qualitative", "events") and covered(q, index)
              and any(relevant(q, c) for c in index.chunks)]
    hits, mrr = Counter(), 0.0
    for q in usable:
        company, fy = q["requires"][0]
        results = index.search(q["question"], k=max(ks), company=company, fy=fy, mode=mode)
        ranks = [i for i, c in enumerate(results, 1) if relevant(q, c)]
        mrr += 1 / ranks[0] if ranks else 0
        for k in ks:
            hits[k] += bool(ranks and ranks[0] <= k)
    n = len(usable) or 1
    return {"n": len(usable), **{f"recall@{k}": round(hits[k] / n, 3) for k in ks}, "mrr": round(mrr / n, 3)}


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def retrieval_report(settings, index, embedder, chunking=True, log=print):
    gold = load_gold()
    head = ["n", "recall@1", "recall@3", "recall@5", "recall@8", "mrr"]
    rows = []
    for mode in RETRIEVAL_MODES:
        r = recall_at_k(index, gold, mode)
        log(f"  {mode}: {r}")
        rows.append([mode] + [r[h] for h in head])
    reranker = "FlashRank cross-encoder + features" if index.ranker()[0] else "built-in feature reranker (FlashRank not used)"
    store = index.used.get("vector_store", "numpy")
    out = f"# Retrieval experiments\n\nVector store: {store}.\n\nReranker used: {reranker}.\n\n## Retrieval mode (section-aware chunks)\n\n" + table(["mode"] + head, rows)
    if chunking:
        pages = ingest.load_jsonl(settings.index_dir / "pages.jsonl")
        rows = []
        for strategy in ingest.CHUNK_STRATEGIES:
            chunks = ingest.chunk_pages(pages, strategy)
            log(f"  chunking={strategy}: {len(chunks)} chunks (embedding)")
            alt = HybridIndex(chunks, embedder.embed([c["text"] for c in chunks], progress=True), embedder,
                              settings=settings, persist=False)
            r = recall_at_k(alt, gold, "hybrid_rerank")
            log(f"  {strategy}: {r}")
            rows.append([strategy, len(chunks)] + [r[h] for h in head])
        out += "\n\n## Chunking strategy (hybrid + rerank)\n\n" + table(["strategy", "chunks"] + head, rows)
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    (settings.results_dir / "RETRIEVAL_REPORT.md").write_text(out + "\n", encoding="utf-8")
    return out


# ------------------------------------------------------------ end to end
def run_one(system, q, settings, index, llm):
    tag = f"eval:{q['id']}"
    if system.startswith("baseline:"):
        text = q["question"]  # the baseline has no memory: that is part of what is being compared
        return baseline.ask(text, settings, index, llm, system.split(":")[1], tag=tag)
    if system.startswith("multi"):
        agent = MultiAgent(settings, index, llm, llm_critic=system != "multi:no_llm_critic")
    else:
        agent = Agent(settings, index, llm, critic=system != "agent:no_critic",
                      planner="rules" if system == "agent:rule_planner" else "llm")
    session = ""
    if q["history"]:
        session = f"eval-{system.replace(':', '-')}-{q['id']}"
        for previous in q["history"]:
            agent.ask(previous, session_id=session, tag=tag + ":history")
    return agent.ask(q["question"], session_id=session, tag=tag)


def sample(questions, limit):
    """Take a balanced sample across question types."""
    if not limit or limit >= len(questions):
        return questions
    groups = {}
    for q in questions:
        groups.setdefault(q["type"], []).append(q)
    picked = []
    while len(picked) < limit:
        for g in groups.values():
            if g and len(picked) < limit:
                picked.append(g.pop(0))
    return picked


def plan_runs(settings, index, systems, limit=0):
    """Which (system, question) pairs still need to run. Returns (pending, questions, skipped)."""
    done = {(r["system"], r["id"], r["question"], r["model"])
            for r in ingest.load_jsonl(settings.results_dir / "eval_runs.jsonl")}
    usable = [q for q in load_gold() if covered(q, index)]
    questions = sample(usable, limit)
    pending = [(system, q) for system in systems for q in questions
               if (system, q["id"], q["question"], settings.llm_model) not in done]
    return pending, questions, 80 - len(usable)


def run_eval(settings, index, llm, systems, limit=0, log=print):
    path = settings.results_dir / "eval_runs.jsonl"
    pending, questions, skipped = plan_runs(settings, index, systems, limit)
    log(f"{len(questions)} questions x {len(systems)} systems ({skipped} gold questions need reports you have not loaded)")
    path.parent.mkdir(parents=True, exist_ok=True)
    for system, q in pending:
        trace = run_one(system, q, settings, index, llm)
        if trace["verdict"] == "error":  # not recorded, so it is retried next time
            log(f"  {system} {q['id']} API error: {trace['reason'] or trace['answer']}")
            if "quota" in (trace["reason"] + trace["answer"]).lower():
                log("  stopping: quota reached. Run the same command later to resume.")
                return write_report(settings, skipped)
            continue
        ok = score(q, trace)
        row = {"system": system, "id": q["id"], "type": q["type"], "model": settings.llm_model, "correct": ok,
               "failure": failure_type(q, trace, ok), "verdict": trace["verdict"], "question": q["question"],
               "answer": trace["answer"][:600], "latency_ms": trace["duration_ms"], "tool_calls": trace["tool_calls"],
               "llm_calls": trace["llm_calls"], "tokens_in": trace["tokens_in"], "tokens_out": trace["tokens_out"],
               "cached": trace["cached_llm_calls"], "test_data": settings.test_mode,
               "compliant": settings.model_compliant}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(f"  {system:28s} {q['id']} {'PASS' if ok else 'FAIL'} ({row['failure']})")
    return write_report(settings, skipped)


PRICE_IN, PRICE_OUT = 0.05, 0.08  # assumed $ per million input / output tokens


def load_runs(settings):
    """Recorded runs for the current model and gold set (runs for an older gold set are left out)."""
    gold = {(q["id"], q["question"]) for q in load_gold()}
    return [r for r in ingest.load_jsonl(settings.results_dir / "eval_runs.jsonl")
            if r["model"] == settings.llm_model and (r["id"], r.get("question")) in gold]


def summarise(rows, price_in=PRICE_IN, price_out=PRICE_OUT):
    """One row of numbers per system, used by the Markdown report and by the app."""
    summary = []
    for s in [s for s in SYSTEMS if any(r["system"] == s for r in rows)]:
        rs = [r for r in rows if r["system"] == s]
        lat = sorted(r["latency_ms"] for r in rs)
        tin, tout = sum(r["tokens_in"] for r in rs), sum(r["tokens_out"] for r in rs)
        completed = sum(r["verdict"] not in ("error", "budget_exceeded", "bad_json", "abstained_unverified") for r in rs)
        summary.append({"system": s, "n": len(rs), "accuracy": sum(r["correct"] for r in rs) / len(rs),
                        "completion": completed / len(rs),
                        "tools/q": round(statistics.mean(r["tool_calls"] for r in rs), 2),
                        "LLM calls/q": round(statistics.mean(r["llm_calls"] for r in rs), 2),
                        "p50 s": round(statistics.median(lat) / 1000, 2),
                        "p95 s": round(lat[int(0.95 * (len(lat) - 1))] / 1000, 2),
                        "tokens/q": round((tin + tout) / len(rs)),
                        "cost/q": (tin * price_in + tout * price_out) / 1e6 / len(rs)})
    return summary


def by_question_type(rows):
    """"correct/asked" for every system and question type."""
    types, out = sorted({r["type"] for r in rows}), []
    for s in [x["system"] for x in summarise(rows)]:
        line = {"system": s}
        for t in types:
            rs = [r for r in rows if r["system"] == s and r["type"] == t]
            line[t] = f"{sum(r['correct'] for r in rs)}/{len(rs)}" if rs else "-"
        out.append(line)
    return out


def failure_counts(rows):
    kinds = sorted({r["failure"] for r in rows})
    return [{"system": s, **{k: sum(r["system"] == s and r["failure"] == k for r in rows) for k in kinds}}
            for s in [x["system"] for x in summarise(rows)]]


def write_report(settings, skipped=0, price_in=PRICE_IN, price_out=PRICE_OUT):
    rows = load_runs(settings)
    if not rows:
        return "No evaluation runs recorded yet."
    out = [f"# Evaluation report\n\nModel: `{settings.llm_model}`" +
           ("" if settings.model_compliant else "  **NOT TRACK B COMPLIANT (over 8B or unknown size)**") +
           ("  **TEST DATA, NOT RESULTS**" if settings.test_mode else "") +
           f"\n\nGold questions skipped because the report is not loaded: {skipped}.\n"
           f"Cost assumes ${price_in}/M input and ${price_out}/M output tokens (assumption; edit evaluate.py).\n"]
    def section(title, records):
        return f"## {title}\n\n" + table(list(records[0]), [list(r.values()) for r in records])

    summary = [dict(r, accuracy=f"{r['accuracy']:.1%}", completion=f"{r['completion']:.1%}",
                    **{"cost/q": f"${r['cost/q']:.6f}"}) for r in summarise(rows, price_in, price_out)]
    out.append(section("End-to-end comparison", summary))
    out.append(section("Correct / asked, by question type", by_question_type(rows)))
    out.append(section("Failure taxonomy", failure_counts(rows)))
    examples = {}
    for r in rows:
        if r["system"] in ("agent", "multi") and not r["correct"]:
            examples.setdefault(r["failure"], []).append(r)
    out.append("## Example failures (agent and multi)\n\n" + ("\n".join(
        f"- **{k}** ({r['system']}) `{r['id']}` {r['question']} -> {r['answer'][:200].replace(chr(10), ' ')}" for k, v in examples.items() for r in v[:2]) or "none recorded"))
    out.append("## Scoring rules and limitations\n\n"
               "- Deterministic: expected numbers and keywords. Numbers below 1,000 must match within 0.01 or be "
               "correctly rounded to one decimal; larger numbers within 0.1%.\n"
               "- \"Which company\" questions need a statement naming the correct company; \"by how much\" needs the difference.\n"
               "- A change stated in the wrong direction, or a denied event, fails.\n"
               "- Qualitative answers are still scored mainly by keywords, which is lenient. Extra statements in an answer "
               "and the correctness of citations are not scored.\n"
               "- These rules were tightened after reviewing the answers of an earlier evaluation run. "
               "They apply to all systems alike.")
    out.append("Note: latency of cached LLM calls is near zero and includes rate-limit waiting on uncached calls.")
    text = "\n\n".join(out) + "\n"
    (settings.results_dir / "EVALUATION_REPORT.md").write_text(text, encoding="utf-8")
    return text
