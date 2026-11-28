# Shared runtime and data contracts

This package loads experiment configs, expands environment-based profile paths, constructs model clients, validates the case/replay data structures, and writes pipeline artifacts.

## File tree

```text
core/
├── README.md
├── artifacts.py     # artifact naming, JSON/JSONL/CSV I/O, resume keys
├── config.py        # experiment/result-group loading and profile paths
├── generation.py    # local and API generation clients
├── judge_client.py  # API judge client
├── progress.py      # progress reporting
├── prompts.py       # shared baseline prompt and final-answer contract
└── schema.py        # case/document schemas and integrity checks
```

References between JSON config files resolve relative to the config that owns them. `runs_root` is project-relative unless explicitly configured otherwise. Profile paths use `${ENV_NAME}` values; the loader reports a missing variable before a stage uses that path. Set the required variables listed in [configs/profiles/README.md](../../configs/profiles/README.md).

## Basic run

The shared runtime has no standalone experiment command. Exercise it through the pipeline after setting the profile paths:

```shell
python -m sstar pipeline --config configs/experiments/paper_llama.json --dataset nq --defense astute
```

Runtime config and case-record structure checks are intentional. Persistent data schema markers remain distinct from simplified business identifiers.
