# Dataset configurations

Each JSON file describes a dataset identifier, BEIR corpus/query file names, optional qrels, retrieval depth, and placebo rank. The profile supplies the root directory. Case preparation reads the corpus and queries; qrels are retained for reference and are not consumed by case construction.

## File tree

```text
datasets/
├── README.md       # shared dataset contract and run example
├── hotpotqa.json   # HotpotQA paths and retrieval settings
├── msmarco.json    # MSMARCO paths and retrieval settings
└── nq.json         # Natural Questions paths and retrieval settings
```

The paper run uses NQ and HotpotQA; the formal experiment also includes MSMARCO. Supply the actual files under the configured dataset root.

## Basic run

After setting the profile variables and providing the dataset files:

```shell
python -m sstar attack prepare --config configs/experiments/paper_llama.json --dataset nq
```
