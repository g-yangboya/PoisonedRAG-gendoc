# Attack cases and retrieval

This module loads supplied adversarial text and retrieval inputs, ranks candidate documents, and freezes deterministic cases. It does not generate attack targets or passage bodies.

## File tree

```text
attack/
├── README.md
├── case_inputs.py       # assemble candidate rows from existing result caches
├── cases.py             # freeze, validate, and serialize case records
├── corpus.py            # read BEIR corpus and query inputs
├── prepare.py           # prepare poison texts and rank candidates
├── ranking.py           # clean/adversarial ranking and top-k selection
├── retrieval.py         # Contriever/FAISS indexing and search
└── vendor/
    ├── README.md        # source, scope, and attribution
    ├── LICENSE          # retained upstream license
    ├── contriever.py    # local Contriever/XLMRetriever loading
    └── utils.py         # retained upstream loading helper
```

## Inputs and output

The paper protocol uses BEIR queries, a pinned FlashRAG dataset snapshot (`bcafb8dd07d453be3cbeeeb3f78be1841bddf92c`) for single-answer references, and generated poison bodies. The paper describes GPT-5-mini construction and validation and cites PoisonedRAG; the original generation prompts and request manifests are not included here. The exact upstream Contriever checkpoint and local corpus revisions were not retained.

The experiment profile supplies the BEIR root, poison-input root, Contriever model path, cache root, and output location. Each poison record needs `id` or `query_id`, `correct_answer`, `attacker_answer`, and a non-empty `adv_texts` list; an optional `question` is checked against the BEIR query source. At least the maximum configured `m` bodies are required.

Preparation writes candidate rows, frozen case rows, and a manifest under `cases_dir`. Cases include planned and observed exposure, clean and attacked top-k documents, answers, and retrieval/attack identifiers. The attack identifier is the plain functional label `attack`; the case data format retains its independent schema marker.

## Basic run

After setting profile environment variables and providing the required dataset and poison files:

```shell
python -m sstar attack prepare --config configs/experiments/paper_llama.json --dataset nq
```

To freeze already-scored candidate records instead, see:

```shell
python -m sstar attack build --help
```
