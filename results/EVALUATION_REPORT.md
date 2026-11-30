# Evaluation report

Model: `Qwen/Qwen2.5-7B-Instruct-AWQ`

Gold questions skipped because the report is not loaded: 0.
Cost assumes $0.05/M input and $0.08/M output tokens (assumption; edit evaluate.py).


## End-to-end comparison

| system | n | accuracy | completion | tools/q | LLM calls/q | p50 s | p95 s | tokens/q | cost/q |
|---|---|---|---|---|---|---|---|---|---|
| baseline:zero_shot | 80 | 43.8% | 100.0% | 1 | 1 | 1.04 | 4.18 | 1644 | $0.000085 |
| baseline:few_shot_json | 80 | 31.2% | 100.0% | 1 | 1 | 0.73 | 23.1 | 1640 | $0.000083 |
| baseline:chain_of_thought | 80 | 26.2% | 100.0% | 1 | 1 | 2.9 | 7.08 | 1747 | $0.000093 |
| baseline:decomposition | 80 | 32.5% | 100.0% | 1 | 1 | 3.1 | 6.05 | 1717 | $0.000090 |
| agent | 80 | 97.5% | 100.0% | 1.27 | 1.74 | 5.5 | 9.44 | 1154 | $0.000060 |
| agent:no_critic | 80 | 97.5% | 100.0% | 1.27 | 1.73 | 0.05 | 0.87 | 1145 | $0.000059 |
| agent:rule_planner | 80 | 97.5% | 100.0% | 1.04 | 0.88 | 0.03 | 3.49 | 637 | $0.000033 |
| multi | 80 | 97.5% | 100.0% | 1.16 | 3.84 | 6.55 | 46.68 | 1880 | $0.000097 |
| multi:no_llm_critic | 80 | 97.5% | 100.0% | 1.16 | 2.96 | 0.08 | 1.45 | 1475 | $0.000077 |

## Correct / asked, by question type

| system | comparison | computed | events | followup | lookup | qualitative | refusal |
|---|---|---|---|---|---|---|---|
| baseline:zero_shot | 0/10 | 5/14 | 2/3 | 0/6 | 11/24 | 6/11 | 11/12 |
| baseline:few_shot_json | 0/10 | 2/14 | 2/3 | 0/6 | 10/24 | 5/11 | 6/12 |
| baseline:chain_of_thought | 0/10 | 3/14 | 2/3 | 0/6 | 8/24 | 7/11 | 1/12 |
| baseline:decomposition | 0/10 | 4/14 | 2/3 | 0/6 | 13/24 | 5/11 | 2/12 |
| agent | 10/10 | 14/14 | 2/3 | 6/6 | 24/24 | 10/11 | 12/12 |
| agent:no_critic | 10/10 | 14/14 | 2/3 | 6/6 | 24/24 | 10/11 | 12/12 |
| agent:rule_planner | 10/10 | 14/14 | 2/3 | 6/6 | 24/24 | 10/11 | 12/12 |
| multi | 10/10 | 14/14 | 2/3 | 6/6 | 24/24 | 10/11 | 12/12 |
| multi:no_llm_critic | 10/10 | 14/14 | 2/3 | 6/6 | 24/24 | 10/11 | 12/12 |

## Failure taxonomy

| system | correct | hallucination | reasoning_error | retrieval_miss | under_refusal |
|---|---|---|---|---|---|
| baseline:zero_shot | 35 | 1 | 12 | 31 | 1 |
| baseline:few_shot_json | 25 | 1 | 16 | 32 | 6 |
| baseline:chain_of_thought | 21 | 4 | 13 | 31 | 11 |
| baseline:decomposition | 26 | 1 | 12 | 31 | 10 |
| agent | 78 | 0 | 0 | 2 | 0 |
| agent:no_critic | 78 | 0 | 0 | 2 | 0 |
| agent:rule_planner | 78 | 0 | 1 | 1 | 0 |
| multi | 78 | 0 | 0 | 2 | 0 |
| multi:no_llm_critic | 78 | 0 | 0 | 2 | 0 |

## Example failures (agent and multi)

- **retrieval_miss** (agent) `q58` What reasons does Infosys give for its revenue performance in FY25? -> Infosys attributes its revenue performance in FY25 to strong execution and high growth, reflecting a 6.1% increase in revenue. The company emphasizes responsible business decisions and governance, aim
- **retrieval_miss** (agent) `q62` What acquisitions did HCLTech make in FY25? -> HCLTech made the following acquisitions in FY25: Zeenea and Base22 IP [E4].

## Scoring rules and limitations

- Deterministic: expected numbers and keywords. Numbers below 1,000 must match within 0.01 or be correctly rounded to one decimal; larger numbers within 0.1%.
- "Which company" questions need a statement naming the correct company; "by how much" needs the difference.
- A change stated in the wrong direction, or a denied event, fails.
- Qualitative answers are still scored mainly by keywords, which is lenient. Extra statements in an answer and the correctness of citations are not scored.
- These rules were tightened after reviewing the answers of an earlier evaluation run. They apply to all systems alike.

Note: latency of cached LLM calls is near zero and includes rate-limit waiting on uncached calls.
