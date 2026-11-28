# Defense configurations

These files select a supported method and its method-specific settings. `conflict` is the internal identifier for TrustRAG.

## File tree

```text
defenses/
├── README.md     # supported methods and run example
├── astute.json   # AstuteRAG settings
└── conflict.json # TrustRAG settings
```

TrustRAG uses the profile's embedding model. Method logic and source relationships are documented in [sstar/defense/README.md](../../sstar/defense/README.md).

## Basic run

The command runs the selected method at budget `m=0`; it requires prepared cases and local model paths:

```shell
python -m sstar replay run --config configs/experiments/paper_llama.json --dataset nq --defense conflict --m 0
```
