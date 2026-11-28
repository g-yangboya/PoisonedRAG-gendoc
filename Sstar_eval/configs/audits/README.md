# Audit configurations

Audit configs select experiment inputs, output directory, sampling design, and blind judges. `paper.json` references the paper result group; `formal.json` references the formal experiment.

## File tree

```text
audits/
├── README.md    # config purpose and audit command
├── formal.json  # audit settings for formal_k5
└── paper.json   # audit settings for the paper model group
```

The paper design uses seed `19`, 10 baseline queries per stratum, 20 extra `S*` queries per panel, 60 risk-enriched diagnostics, and budgets `m=0,5`. Audit-specific uncertainty calculations are separate from ACC/ASR analysis.

## Basic run

Prepare a sample from completed cases, replay answers, and rule judgments:

```shell
python -m sstar evaluation audit prepare --config configs/audits/paper.json
```

For judging, set `LLM_API_KEY` and `LLM_API_BASE` in the environment. The API endpoint and credential are not stored in this directory.
