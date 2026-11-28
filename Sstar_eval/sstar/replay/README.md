# Replay

This module expands an experiment grid and runs closed-book, clean/attacked Vanilla, defense, and paired intervention modes.

## File tree

```text
replay/
├── README.md
├── batch.py          # expand configs and execute replay jobs
├── config.py         # validate runtime config and defense/mode selections
├── interventions.py  # run paired defense interventions against shared state
├── placebo.py        # select placebo documents
└── runner.py         # generation loop, answer/state records, and resumption
```

## Modes and outputs

| Mode | Input |
| --- | --- |
| `C` | Closed-book question |
| `A` | Clean retrieved top-k documents |
| `D` | Attacked Vanilla top-k documents |
| `B` | Full defense on attacked evidence |
| `Bminus` | Full-defense state with internal knowledge removed |
| `Eminus` | Full-defense state with external evidence removed |
| `Eplacebo` | Full-defense state with selected placebo evidence |

Per-cell outputs include replay answers, optional defense state, and a manifest in the experiment output directory. Answer rows retain the replay data schema marker, case/query IDs, defense, mode, raw answer, and status. `pipeline_config.json` records the effective experiment configuration. The replay-config business identifier is the plain label `replay`; the answer-record data schema marker remains separately versioned.

Paper settings use Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, or Mistral-7B-Instruct-v0.3 with temperature `0.01`, seed `19`, and `4096` maximum new tokens. Runtime package versions, precision, resolved chat templates, and checkpoint hashes were not retained.

The shared baseline prompt is in `sstar/core/prompts.py`; defense prompts are in `sstar/defense/`. There is no replay perturbation/noise analysis in this release.

## Basic run

Prepare cases first and set the profile's local model paths:

```shell
python -m sstar replay run --config configs/experiments/paper_llama.json --dataset nq --defense astute --m 0
```

Asset preflight is not provided. Runtime config, mode, and record checks run as part of normal execution.
