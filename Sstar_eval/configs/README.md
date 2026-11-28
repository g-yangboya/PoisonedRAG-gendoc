# Configuration

These JSON files compose experiment inputs and runtime behavior. References between configuration files resolve relative to the file that contains the reference. Machine-specific absolute paths are supplied through profile environment variables; credentials and API hosts are supplied only in the execution environment.

## File tree

```text
configs/
├── README.md
├── audits/       # semantic audit sample design and judge roster
├── datasets/     # BEIR corpus/query and retrieval settings
├── defenses/     # supported defense identifiers and method settings
├── experiments/  # stage composition and replay grids
├── judges/       # optional direct semantic-scoring model
└── profiles/     # data/model/cache paths and local runtime settings
```

Each directory README describes its files and a basic command.

## Basic run

Set the profile variables documented in [profiles/README.md](profiles/README.md), then start a configured experiment:

```shell
python -m sstar pipeline --config configs/experiments/paper_llama.json --dataset nq --defense astute
```

Paper runs use Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, and Mistral-7B-Instruct-v0.3 with temperature `0.01`, seed `19`, and `4096` maximum new tokens. Profiles do not pin checkpoint hashes or framework versions.
