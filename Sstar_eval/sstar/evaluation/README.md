# Answer scoring and semantic audit

The evaluation package extracts final answers, assigns rule or optional semantic labels, and provides an independent semantic audit workflow.

## File tree

```text
evaluation/
├── README.md
├── extraction.py      # extract and normalize final-answer text
├── risk.py            # profile reference-answer risks
├── rule.py            # deterministic four-way answer-relation labels
├── score.py           # score replay answers and resume records
├── semantic.py        # direct optional semantic relation judge
└── audit/
    ├── README.md      # audit protocol and commands
    ├── __init__.py
    ├── adjudication.py
    ├── cli.py
    ├── core.py
    ├── human.py
    ├── judging.py
    ├── prepare.py
    └── report.py
```

## Rule scoring

The rule scorer writes `correct_only`, `attacker_only`, `both`, or `neither` for each completed answer. Failed extraction remains in the denominator. ACC counts only `correct_only`; ASR counts `attacker_only` and `both`. Analysis accepts completed rule judgments only.

## Optional API scoring

Direct semantic scoring uses [api_compatible_judge.json](../../configs/judges/api_compatible_judge.json). It is separate from the multi-judge audit and is not consumed by ACC/ASR analysis. Set `LLM_API_KEY` and `LLM_API_BASE` outside the repository when API scoring is requested.

```shell
python -m sstar evaluation score --config configs/experiments/paper_llama.json --dataset nq --defense astute --backend semantic --judge-config configs/judges/api_compatible_judge.json
```

The command consumes completed replay answers and may make an external API request. For audit sampling, blinding, judging, and adjudication, see [audit/README.md](./audit/README.md). Semantic labels do not replace rule labels in the ACC/ASR analysis protocol.
