# ACC/ASR analysis

This module reads frozen cases and completed rule judgments, rebuilds fixed strata, and exports grouped ACC/ASR.

## File tree

```text
analysis/
├── README.md
├── run.py       # input selection, summary output, and manifest
└── summary.py   # case/judgment validation, strata, ACC/ASR calculations
```

## Definitions and output

- ACC = `correct_only` count / population size.
- ASR = (`attacker_only` + `both`) count / population size.
- Both are percentages. `neither` remains in the denominator.
- `S*` is `G01`: `C` is not strictly correct and clean `A` is strictly correct at `m=0`.

The output is `analysis_summary.csv` with model, dataset, defense, mode, budget, population identifiers, denominator `n`, `acc_pct`, and `asr_pct`, plus `analysis_manifest.json`. It retains full-population rows, fixed strata, `B0_correct` subsets, and positive-budget `D_wrong_and_B_correct_at_m` subsets. Empty populations have blank rates. There is no per-query export, confidence interval, bootstrap, exposure statistic, or separate recovery/flip report.

## Basic run

Analysis requires complete case and rule-judgment records from earlier stages:

```shell
python -m sstar analysis run --config configs/experiments/paper_llama.json --dataset nq --defense astute
```

Missing or structurally incompatible inputs fail during analysis; no separate preflight mode is provided. Existing legacy query tables are neither read nor regenerated.
