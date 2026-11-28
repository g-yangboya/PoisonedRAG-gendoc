# Experiment configurations

An experiment composes a runtime profile, dataset configs, defense configs, generation settings, and a replay grid. The grid defines `top_k`, poisoning budgets, and replay modes. `model_id` is an artifact filename alias; `model_name` is the full recorded model identity.

## File tree

```text
experiments/
├── README.md          # experiment fields and examples
├── formal_k5.json     # formal extension with MSMARCO
├── paper_llama.json   # Llama paper run
├── paper_mistral.json # Mistral paper run
├── paper_qwen.json    # Qwen paper run
└── paper_results.json # ordered result group for summary analysis
```

The paper configs use `top_k=5`, `m=0..5`, modes `C/A/D/B/Bminus/Eminus/Eplacebo`, temperature `0.01`, seed `19`, and a `4096`-token generation limit. The supported defenses are AstuteRAG and TrustRAG. `paper_results.json` selects the paper model group; it does not run generation.

## Basic run

Set profile paths and required inputs before running:

```shell
python -m sstar pipeline --config configs/experiments/paper_llama.json --dataset nq --defense astute
```
