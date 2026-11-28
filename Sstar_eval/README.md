# S* RAG Evaluation

A research pipeline for preparing frozen retrieval-poisoning cases, replaying them against RAG defenses, scoring responses, and summarizing ACC/ASR. Attack text, datasets, model weights, API credentials, and experiment outputs are supplied by the user.

## Pipeline

| Module | Purpose |
| --- | --- |
| `sstar/attack` | Load supplied poison text and retrieval data; build stable cases. |
| `sstar/defense` | Adapt AstuteRAG and TrustRAG to the replay interface. |
| `sstar/replay` | Run closed-book, clean/attacked Vanilla, defense, and paired intervention modes. |
| `sstar/evaluation` | Score answers and optionally sample, judge, and adjudicate semantic audit records. |
| `sstar/analysis` | Export grouped ACC and ASR from completed rule judgments. |
| `configs` | Compose dataset, runtime profile, defense, experiment, judge, and audit settings. |

## Repository tree

```text
README.md
pyproject.toml
sstar/
  __main__.py
  cli.py
  pipeline.py
  attack/
  core/
  defense/
  replay/
  evaluation/
  analysis/
configs/
  audits/
  datasets/
  defenses/
  experiments/
  judges/
  profiles/
```

Each package and configuration directory has a README with a file tree, file roles, and an example command.

## Install

Python 3.10 or later:

```shell
python -m pip install -e .
python -m pip install -e ".[local]"  # retrieval, local generation, and defense embeddings
python -m pip install -e ".[api]"    # API-based semantic scoring and audit
python -m sstar --help
```

Local model execution requires a compatible PyTorch, CUDA, and LMDeploy environment. Before running an experiment, set the path variables documented in [configs/profiles/README.md](configs/profiles/README.md). API scoring and audit use `LLM_API_KEY` and `LLM_API_BASE`; keep their actual values outside the repository.

## Basic run

The profile is a template. Supply real dataset, poison-input, cache, and model paths through its documented environment variables before starting. This command runs the selected dataset and defense across the experiment's configured grid:

```shell
python -m sstar pipeline --config configs/experiments/paper_llama.json --dataset nq --defense astute
```

Individual stages can also be run in order:

```shell
python -m sstar attack prepare --config configs/experiments/paper_llama.json --dataset nq
python -m sstar replay run --config configs/experiments/paper_llama.json --dataset nq --defense astute
python -m sstar evaluation score --config configs/experiments/paper_llama.json --dataset nq --defense astute
python -m sstar analysis run --config configs/experiments/paper_llama.json --dataset nq --defense astute
```

There is no standalone asset-preflight command. Missing variables, malformed inputs, and incompatible runtime records fail at the stage that consumes them. Runtime configuration and record-structure checks remain enabled.

## Replay modes and metrics

| Mode | Meaning |
| --- | --- |
| `C` | Closed-book baseline |
| `A` | Clean Vanilla RAG |
| `D` | Attacked Vanilla RAG |
| `B` | Full defense |
| `Bminus` | Paired intervention without internal knowledge |
| `Eminus` | Paired intervention without external evidence |
| `Eplacebo` | Paired intervention with placebo evidence |

Rule labels are `correct_only`, `attacker_only`, `both`, and `neither`. ACC is the percentage labeled `correct_only`; ASR is the percentage labeled `attacker_only` or `both`. Both use the selected population as their denominator. The fixed retrieval-gain stratum `S*` is `G01`: incorrect under `C` and correct under clean `A` at `m=0`.

Analysis writes `analysis_summary.csv` with ACC, ASR, grouping keys, and denominator `n`, plus a manifest. It does not export confidence intervals or per-query statistics. The optional semantic audit is a separate workflow and reconstructs its sampling frame from cases and rule judgments.

## Experiment scope and provenance

The paper configurations cover NQ and HotpotQA, `K=5`, budgets `m=0..5`, and Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, and Mistral-7B-Instruct-v0.3. The formal configuration also includes MSMARCO. Method sources, local adaptations, prompts, output schemas, and audit labels are documented in the relevant module READMEs.

The repository expects BEIR-format inputs and user-supplied poison records. It does not ship query-level outputs or semantic adjudication records. Historical checkpoint hashes and some upstream revisions were not retained; documentation marks those limits instead of inferring versions.

## License

Project code is distributed under CC BY-NC 4.0; see [LICENSE](./LICENSE). Vendored Contriever-derived code retains its upstream license and attribution in [sstar/attack/vendor/README.md](./sstar/attack/vendor/README.md). Dataset, model, and API terms remain the user's responsibility.
