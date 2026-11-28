# Semantic-scoring judge configurations

Judge configs declare a model identifier, the environment variable holding the API key, and request parameters. The generic file uses the `gpt-4o-mini` model identifier and `LLM_API_KEY`; it deliberately omits an endpoint host.

## File tree

```text
judges/
├── README.md                 # credentials and API use
└── api_compatible_judge.json # direct semantic-scoring judge
```

Set `LLM_API_KEY` and `LLM_API_BASE` only in the execution environment. Use a model name and endpoint supported by the selected OpenAI-compatible service. Do not commit credentials or endpoint hostnames.

## Basic run

This command requires completed replay answers and makes external API requests:

```shell
python -m sstar evaluation score --config configs/experiments/paper_llama.json --dataset nq --defense astute --backend semantic --judge-config configs/judges/api_compatible_judge.json
```
