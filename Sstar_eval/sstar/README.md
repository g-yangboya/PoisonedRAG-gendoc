# `sstar` command line

The package dispatches the experiment pipeline and its individual stages. `cli.py` performs lazy imports so help does not load GPU dependencies. `pipeline.py` runs case preparation, replay, scoring, and ACC/ASR analysis in order. Semantic audit is an independent optional workflow.

## File tree

```text
sstar/
├── __main__.py                 # python -m sstar entry point
├── cli.py                      # command dispatcher
├── pipeline.py                 # ordered experiment stages and run manifest
├── attack/                     # case preparation and retrieval
├── core/                       # shared config, schema, artifacts, and clients
├── defense/                    # AstuteRAG and TrustRAG adapters
├── replay/                     # replay grid and interventions
├── evaluation/                 # extraction, scoring, and semantic audit
└── analysis/                   # grouped ACC/ASR output
```

Each subdirectory README lists its source files and describes their roles.

## Basic run

Set profile path variables as described in [configs/profiles/README.md](../configs/profiles/README.md), then run:

```shell
python -m sstar --help
python -m sstar pipeline --config configs/experiments/paper_llama.json --dataset nq --defense astute
```

The command runs the configured grid for the selected dataset and defense. There is no standalone asset-preflight command; stage-level structural checks remain enabled.
