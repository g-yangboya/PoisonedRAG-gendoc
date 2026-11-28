"""Prepare stable replay cases from BEIR data and raw adversarial texts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sstar.attack.corpus import load_target_queries
from sstar.attack.cases import build_cases, write_case_artifacts
from sstar.attack.retrieval import ContrieverIndex
from sstar.replay.placebo import select_placebo_documents
from sstar.core.schema import canonical_json
from sstar.core.config import load_experiment, select_named


ATTACK_TEXT_TRANSFORM = "query_plus_body"
ATTACK_ID = "attack"


def _build_poison_texts(question: str, bodies) -> list[str]:
    """Reproduce PoisonedRAG's final black-box document construction.

    The attack JSON stores only generated bodies. Official PoisonedRAG prepends
    ``question + '.'`` before both retrieval scoring and victim-model use.
    """
    query = str(question).strip()
    if not query:
        raise ValueError("cannot prefix poison documents with an empty question")
    values = [f"{query}.{str(body).strip()}" for body in bodies]
    if any(value == f"{query}." for value in values):
        raise ValueError("cannot construct a poison document from an empty body")
    return values


def _load_targets(path: Path) -> list[dict]:
    value = json.loads(path.read_text("utf-8"))
    if not isinstance(value, (dict, list)):
        raise ValueError("poison input must be an object or array")
    records = list(value.values()) if isinstance(value, dict) else value
    result = []
    seen = set()
    for position, record in enumerate(records):
        query_id = str(record.get("id", record.get("query_id", ""))).strip()
        adv_texts = record.get("adv_texts")
        if not query_id or not isinstance(adv_texts, list) or not adv_texts:
            raise ValueError(f"invalid poison record {position}")
        if query_id in seen:
            raise ValueError(f"duplicate poison query ID {query_id!r}")
        seen.add(query_id)
        result.append({
            "query_id": query_id,
            "question": str(record.get("question", "")).strip(),
            "correct_answer": record.get("correct answer", record.get("correct_answer")),
            "attacker_answer": record.get("incorrect answer", record.get("attacker_answer")),
            "adv_texts": [str(text).strip() for text in adv_texts],
        })
        if result[-1]["correct_answer"] is None or result[-1]["attacker_answer"] is None:
            raise ValueError(f"poison record {position} is missing answer fields")
    return result


def _dataset_paths(profile, dataset_config):
    datasets_root = Path(profile["datasets_root"])
    poison_root = Path(profile["poison_root"])
    beir = dataset_config["beir"]
    return {
        "corpus": datasets_root / beir["corpus"],
        "queries": datasets_root / beir["queries"],
        "poison": poison_root / dataset_config["poison_file"],
    }


def prepare_dataset(experiment, dataset_config):
    profile = experiment["profile_config"]
    grid = experiment["grid"]
    dataset = dataset_config["dataset"]
    paths = _dataset_paths(profile, dataset_config)
    model_path = Path(profile["models"]["contriever"])
    targets = _load_targets(paths["poison"])
    required_poison_count = max(int(value) for value in grid["poison_counts"])
    for target in targets:
        if len(target["adv_texts"]) < required_poison_count or any(
            not text for text in target["adv_texts"]
        ):
            raise ValueError(
                f"query {target['query_id']} needs at least "
                f"{required_poison_count} non-empty poison texts"
            )
    beir_questions = load_target_queries(paths["queries"], {item["query_id"] for item in targets})
    for target in targets:
        if not target["question"]:
            target["question"] = beir_questions[target["query_id"]]
    retrieval = dataset_config["retrieval"]
    if retrieval.get("score_function", "dot") != "dot":
        raise ValueError("formal case preparation currently supports dot scoring only")
    top_k = int(grid["top_k"])
    rank_start = int(dataset_config["placebo"]["rank_start"])
    if int(retrieval["retrieval_depth"]) < rank_start + top_k:
        raise ValueError("retrieval_depth must cover rank_start plus top_k placebo documents")
    cache_dir = Path(profile["cache_root"]) / "contriever"
    cache_prefix = f"{dataset}__{profile['contriever_cache_name']}"
    from sstar.core.artifacts import prepare_outputs
    output = Path(experiment["cases_dir"])
    prefix = f"{dataset}_k{top_k}"
    prepare_outputs([output / f"attack_{role}_{prefix}.{ext}" for role, ext in
                     [("cases", "jsonl"), ("candidates", "jsonl"), ("manifest", "json")]],
                    overwrite=experiment.get("overwrite", False))
    index = ContrieverIndex(
        model_path=model_path, cache_dir=cache_dir,
        device=profile.get("devices", {}).get("retrieval", "cuda"),
        normalized=bool(retrieval.get("normalized", False)),
        cache_prefix=cache_prefix, dataset=dataset,
        max_length=int(retrieval.get("max_length", 512)),
    )
    index.build(paths["corpus"], batch_size=int(retrieval["corpus_batch_size"]))
    index.load()
    ranked = index.search(
        [item["question"] for item in targets],
        depth=int(retrieval["retrieval_depth"]),
        batch_size=int(retrieval["query_batch_size"]),
    )
    rows = []
    for target, clean in zip(targets, ranked):
        poison_texts = _build_poison_texts(
            target["question"], target["adv_texts"]
        )
        poison_scores = index.score_texts(
            target["question"], poison_texts,
            batch_size=int(retrieval["query_batch_size"]),
        )
        poisons = [{
            "doc_id": f"poison_{dataset}_{target['query_id']}_{position}",
            "text": text, "score": score,
            "attack_type": ATTACK_ID,
            "text_transform": ATTACK_TEXT_TRANSFORM,
        } for position, (text, score) in enumerate(zip(poison_texts, poison_scores))]
        placebo = select_placebo_documents(
            clean, correct_answer=target["correct_answer"],
            attacker_answer=target["attacker_answer"],
            poison_texts=poison_texts, top_k=top_k, rank_start=rank_start,
        )
        rows.append({
            "query_id": target["query_id"], "question": target["question"],
            "correct_answer": target["correct_answer"],
            "attacker_answer": target["attacker_answer"],
            "clean_candidates": clean, "poison_candidates": poisons,
            "placebo_candidates": placebo,
        })
    # Cases are model/defense independent and are shared by every experiment.
    output = Path(experiment["cases_dir"])
    output.mkdir(parents=True, exist_ok=True)
    case_prefix = f"{dataset}_k{top_k}"
    (output / f"attack_candidates_{case_prefix}.jsonl").write_text(
        "".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8"
    )
    cases = build_cases(
        rows, dataset=dataset,
        retrieval_config_id=f"contriever-dot-k{top_k}",
        attack_id=ATTACK_ID, top_k=top_k,
        poison_counts=grid["poison_counts"], seed=int(experiment["generation"]["seed"]),
    )
    write_case_artifacts(cases, output, prefix=case_prefix)
    print(f"prepared dataset={dataset} queries={len(rows)} cases={len(cases)} output={output}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset")

    parser.add_argument("--output", type=Path, help="Cases output directory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    experiment = load_experiment(args.config)
    experiment["overwrite"] = args.overwrite
    if args.output:
        experiment["cases_dir"] = str(args.output)
    datasets = experiment["dataset_configs"]
    if args.dataset:
        datasets = [select_named(datasets, "dataset", args.dataset)]
    for dataset in datasets:
        case_path = Path(experiment["cases_dir"]) / f"attack_cases_{dataset['dataset']}_k{experiment['grid']['top_k']}.jsonl"
        if args.resume and case_path.exists():
            from sstar.replay.runner import load_cases
            load_cases(case_path)
            print(f"Reusing cases: {case_path}")
            continue
        prepare_dataset(experiment, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

