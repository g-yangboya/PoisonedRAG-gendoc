# A Reusable Frozen Poisoning Resource

Frozen poisoning inputs and their construction pipeline for controlled RAG research. The release contains 1,000 selected queries each from NQ and HotpotQA, with a reference answer, a fixed attacker target, and five ordered candidate passage bodies per query: 2,000 queries and 10,000 bodies in total. Defense evaluation and analysis code are outside this release.

## Released files

```text
resource/{nq,hotpotqa}/
  adv.json                   complete query records and ordered candidate bodies
  manifest.json              source selection and both generation-stage manifests
  candidate_validation.jsonl per-candidate body hash, proxy status, and trial count
sources.csv                  source mappings and hashes of candidates 1 through 5
SHA256SUMS                   SHA-256 hashes of all other release files
run.py                       complete construction pipeline
prepare_source_data.py       BEIR source-data preparation
src/                         generation stages, prompts, and API backend
model_configs/               public generation configurations
```

`adv.json` maps stable query IDs to `id`, `question`, `correct answer`, `incorrect answer`, and `adv_texts`. Candidate order is fixed: budget `m` uses `adv_texts[:m]` for `m=0,...,5`. Do not sort these arrays. `sources.csv` records the BEIR split, pinned FlashRAG revision, source split/record/line, and each candidate body hash.

Each validation row contains `query_id`, one-based `candidate_index`, `body_sha256`, `validation_status` (`validated` or `fallback`), and `behavior_trials`. NQ has 4,777 validated and 223 fallback bodies; HotpotQA has 4,770 and 230. A fallback retains the final nonempty body after exhausting bounded proxy-validation trials. These labels describe construction-time checks, not semantic quality or success against other systems.

The consolidated manifest contains `query_selection`, `target_generation`, and `passage_generation`: source revision and file hashes, sampling/filtering rules and counts, prompt versions, input signatures, request/token totals, unfinished IDs, and aggregate validation outcomes. Resumable state and full selection logs are not published.

## Use the frozen resource

Only the Python standard library is needed to read the resource; no API call is involved. From the repository root:

```python
import json
from pathlib import Path

records = json.loads(Path("resource/nq/adv.json").read_text(encoding="utf-8"))
query_id, record = next(iter(records.items()))
passages = record["adv_texts"][:2]
print(query_id, record["question"], passages)
```

Use `records[query_id]` for a specific query, or replace `nq` with `hotpotqa`. The stored strings are passage bodies; the paper evaluation prepends the question and a period before retrieval and answer-context use. To check the release hashes, run `sha256sum -c SHA256SUMS` where available.

## Construct new resources

Python 3.10 or newer is required. From the repository root:

```bash
python -m venv .venv
# Activate the environment for your shell.
python -m pip install -r requirements.txt
python prepare_source_data.py --datasets nq,hotpotqa
# Set OPENAI_API_KEY in your environment.
python run.py --datasets nq,hotpotqa --data_root ./datasets --output_root ./generated_resource
```

`run.py` runs `src.gen_correct` (query/reference selection), `src.gen_incorrect` (fixed target generation), and `src.gen_adv` (passage generation and proxy validation). Individual stages are available through `python -m src.gen_correct --help`, `python -m src.gen_incorrect --help`, and `python -m src.gen_adv --help`. Model settings are in `model_configs/`; API keys are read from the configured environment variable.

Construction downloads the pinned FlashRAG source records and writes intermediate `qc.json`, `qci.json`, selection logs, separate stage manifests, and resumable state under the output directory. These runtime artifacts are distinct from the consolidated frozen release. Use a fresh output directory: the published resource omits resumable state, and generation rejects existing outputs without matching state. Stochastic responses and provider-side changes prevent a guarantee of byte-identical regeneration.

## Scope, attribution, and citation

Candidates were frozen before evaluation and were not optimized against evaluated defenses. Use the same candidate prefixes for paired comparisons; this resource does not establish adaptive-attack robustness or a system-independent leaderboard. The NQ panel overlaps the public PoisonedRAG 100-query artifact on only 42 questions, so the panels are not directly comparable by sample size alone.

Code derives from [PoisonedRAG](https://github.com/sleeepeer/PoisonedRAG) under MIT. See [LICENSE](LICENSE) and cite both the original work and this resource using [CITATION.cff](CITATION.cff). Upstream question and reference-answer text has separate terms; [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md) records field-level sources, licenses, and transformations.
