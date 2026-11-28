# Vendored Contriever code

This folder contains a limited local adaptation of [facebookresearch/contriever](https://github.com/facebookresearch/contriever). The upstream license is CC BY-NC 4.0; retain the accompanying [LICENSE](./LICENSE), copyright notices, and disclaimer. The exact copied upstream commit was not recorded.

## File tree

```text
vendor/
├── README.md       # source, scope, and attribution
├── LICENSE         # upstream license
├── contriever.py   # Contriever/XLMRetriever loading and encoding
└── utils.py        # retained Hugging Face loading helper
```

Training, distributed execution, and unrelated evaluation helpers are not included. This folder has no standalone CLI; it is called by the attack preparation stage.

## Basic use

After supplying the Contriever model path and dataset/profile variables, run the parent module:

```shell
python -m sstar attack prepare --config configs/experiments/paper_llama.json --dataset nq
```
