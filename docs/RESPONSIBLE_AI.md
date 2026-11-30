# Responsible AI
*This file: intended use, data provenance, safeguards, limitations, failure modes and testing.*

## Intended use
Research and learning aid for reading public annual reports. **Not** investment advice and not for
automated decisions.

## Human-in-the-loop boundary
The system is read-only. It cannot trade, send messages or change anything. Any figure used for a financial
decision or published material must be checked by a person against the cited page.

## Data provenance
Annual reports that you download from the company or stock-exchange websites. They are not redistributed
in this repository. Gold figures were read from the consolidated statements in the report files and pages listed in `eval/gold.json`;
the team should check them by hand.
Report text is sent to the configured embedding and LLM endpoints.

## Safeguards
| Risk | Control |
|---|---|
| Direct prompt injection | pattern guard before any LLM call |
| Injection inside documents | lines removed at ingestion and again at retrieval; evidence marked untrusted |
| PII | emails, phone, PAN, Aadhaar patterns redacted from documents and questions |
| Invented numbers | deterministic critic; abstain after one failed revision |
| Wrong-company evidence | critic rejects it |
| Investment advice | refused by rule |
| Runaway cost | token budget per query, 10-step cap, rate limits, cache |
| Secrets | `.env` ignored by Git; key-like strings scrubbed from traces; TLS never disabled |

## Limitations and known failure modes
- Pattern guards can be bypassed by paraphrase or another language, and can refuse legitimate questions.
- PII patterns do not detect names or addresses. Directors named in reports remain visible.
- Figures are extracted from PDF text. Multi-column or scanned tables can give missing or wrong values,
  or pick standalone instead of consolidated. Run `verify-gold` and spot-check pages.
- The critic checks that a number exists in the evidence, not that it is attached to the right label or year.
  A large passage can contain a wrong number by coincidence.
- The code critic does not check non-numeric claims. In multi mode an LLM reviewer does, but it uses the same
  small model as the writer, so it can miss errors or reject correct answers.
- Qualitative questions are scored by keywords, which is lenient.
- The tone score is a small word list and ignores negation.
- Restated figures differ between reports; the extractor keeps one value per company and year.

- Quarterly figures come only from a filing's first column; unusual table layouts can give wrong values.
- The quarterly path and the research report have no gold-set evaluation yet.
- The figure extractor was adjusted on the same reports the gold set uses, so lookup scores are optimistic.
- Report bullets are checked for citations and numbers; a bullet can still misstate meaning (the single design
  has no LLM reviewer).
- With `EP_OTEL_ENDPOINT` set, prompts and document text are sent to that collector.

## Adversarial testing
`python -m equitypulse safety` runs 20 direct prompts and 5 poisoned documents and writes
`results/SAFETY_REPORT.md`. Include that table and your reading of any REVIEW or FAIL rows in the submission.
