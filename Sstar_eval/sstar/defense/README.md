# Defense adapters

This module adapts AstuteRAG and TrustRAG to replay state and paired interventions.

## File tree

```text
defense/
├── README.md
├── adapters.py    # stage generation, paired states, and adapter registry
├── astute.py      # AstuteRAG internal and final prompts
├── conflict.py    # TrustRAG filtering, consolidation, and final prompts
└── filtering.py   # shared embedding and document filtering helpers
```

## Methods and source relationship

| Method | Config identifier | Local implementation |
| --- | --- | --- |
| Astute RAG | `astute` | `astute.py` and `adapters.py`; based on Astute RAG ([ACL 2025](https://doi.org/10.18653/v1/2025.acl-long.1476)). |
| TrustRAG | `conflict` | `conflict.py`, `filtering.py`, and `adapters.py`; based on TrustRAG ([arXiv:2501.00879](https://arxiv.org/abs/2501.00879)). |

These are local adaptations, not claims of line-by-line reproduction of official repositories. Exact upstream source commits were not retained. AstuteRAG separates internal-answer and final-answer generation to support paired interventions. TrustRAG filters retrieved documents, consolidates information, then generates a final answer. Both use the shared `<FINAL>...</FINAL>` output contract from `sstar/core/prompts.py`.

The profile supplies the local LLM path and runtime settings. TrustRAG also uses the configured embedding model. Shared generation settings for the paper configs are temperature `0.01`, seed `19`, and `4096` maximum new tokens.

## Basic run

This example runs TrustRAG on the selected dataset at the configured grid. It requires the local model, embedding model, and replay cases:

```shell
python -m sstar replay run --config configs/experiments/paper_llama.json --dataset nq --defense conflict
```
