# Runtime profiles

Profiles contain machine-specific data/model/cache roots, device selection, and local-generation runtime settings. Actual paths are supplied by environment variables so the checked-in templates do not expose workstation or server locations.

## File tree

```text
profiles/
├── README.md          # path variable requirements and run example
├── profile.json       # generic profile for the formal experiment
├── paper_llama.json   # Llama paper profile
├── paper_mistral.json # Mistral paper profile
└── paper_qwen.json    # Qwen paper profile
```

Every profile uses these variables:

| Variable | Required value |
| --- | --- |
| `SSTAR_DATASETS_ROOT` | Root containing the configured BEIR corpus and query files. |
| `SSTAR_POISON_ROOT` | Directory containing the user-supplied poison records named by each dataset config. |
| `SSTAR_CACHE_ROOT` | Writable cache directory with sufficient space for retrieval indexes. |
| `SSTAR_CONTRIEVER_MODEL_PATH` | Local Contriever checkpoint directory readable by the retrieval loader. |
| `SSTAR_LLM_MODEL_PATH` | Local generation checkpoint supported by the configured LMDeploy runtime. |
| `SSTAR_EMBEDDING_MODEL_PATH` | Local embedding checkpoint used by TrustRAG. |

Set each variable to its real path before running an experiment. For example, in PowerShell replace each placeholder with an actual directory:

```powershell
$env:SSTAR_DATASETS_ROOT = '<DATASET_ROOT>'
$env:SSTAR_POISON_ROOT = '<POISON_INPUT_ROOT>'
$env:SSTAR_CACHE_ROOT = '<WRITABLE_CACHE_ROOT>'
$env:SSTAR_CONTRIEVER_MODEL_PATH = '<CONTRIEVER_CHECKPOINT>'
$env:SSTAR_LLM_MODEL_PATH = '<GENERATION_CHECKPOINT>'
$env:SSTAR_EMBEDDING_MODEL_PATH = '<EMBEDDING_CHECKPOINT>'
```

The values above are explanatory placeholders, not usable paths. The loader expands `${ENV_NAME}` values in the JSON profiles and reports the missing environment variable if it is unset. `runs_root` remains project-relative. Profile templates do not pin checkpoint hashes or framework versions.

## Basic run

After setting all variables and supplying the input files:

```shell
python -m sstar pipeline --config configs/experiments/paper_llama.json --dataset nq --defense astute
```
