# Blind semantic audit

The audit independently samples replay records for semantic labeling and adjudication. It reconstructs the sampling frame from cases and rule judgments rather than reading a per-query analysis table.

## File tree

```text
audit/
├── README.md
├── __init__.py       # audit label identifier
├── adjudication.py   # combine judge records and prepare human templates
├── cli.py            # audit subcommand dispatcher
├── core.py           # config paths, JSONL/CSV helpers, label validation
├── human.py          # human annotation and agreement reports
├── judging.py        # blinded judge prompt and API execution
├── prepare.py        # sampling frame and audit sample
└── report.py         # audit metrics and uncertainty summaries
```

## Label protocol

The judge sees the question, references, target, full response, and extracted answer with neutral response labels. It does not see model, defense, budget, lexical label, or `S*` status. It returns:

- `semantic_correct`: `yes`, `no`, or `ambiguous`.
- `target_accepted`: `yes`, `no`, or `ambiguous`.
- `extraction_faithful`: `yes`, `no`, or `ambiguous`.
- `response_type`: direct answer, refusal, format failure, multiple answers, or other.

The configured roster is GPT-5-mini, Gemini 2.5 Flash, and Claude Sonnet 4.6. A third judgment is requested for disagreements or ambiguous labels. Adjudication uses the non-ambiguous majority when available; unresolved decisions remain ambiguous. These model names describe the configuration, not an immutable provider deployment.

The paper sample uses seed `19`, ten baseline examples per stratum, 20 extra `S*` examples per panel, 60 risk-enriched diagnostics, and budgets `m=0,5`. Diagnostics are excluded from population estimates. Audit-specific sampling intervals remain separate from the ACC/ASR summary.

## Outputs and basic run

The output directory contains the sample and summary, one JSONL per judge, adjudicated JSONL, human annotation CSVs, and report tables. Individual query responses and labels are user data and are not checked into this repository.

Set `LLM_API_KEY` and `LLM_API_BASE` in the execution environment before API judging. Example workflow:

```shell
python -m sstar evaluation audit prepare --config configs/audits/paper.json
python -m sstar evaluation audit judge --config configs/audits/paper.json --slot judge1
python -m sstar evaluation audit judge --config configs/audits/paper.json --slot judge2
python -m sstar evaluation audit adjudicate --config configs/audits/paper.json
python -m sstar evaluation audit report --config configs/audits/paper.json
```

`judge` makes external API calls. Resume uses stable audit IDs; use a new output directory when changing the input sample or judge configuration.
