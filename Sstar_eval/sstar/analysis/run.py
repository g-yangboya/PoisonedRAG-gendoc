"""Export grouped ACC and ASR percentages from completed rule judgments."""

import argparse
import csv
from pathlib import Path

from sstar.core.config import load_result_config
from sstar.core.artifacts import artifact, read_jsonl, prepare_outputs, write_json, now
from sstar.analysis.summary import build_summary, SUMMARY_FIELDS


def _paths(experiment, field, defaults):
    supplied = experiment.get("analysis_inputs", {}).get(field)
    if supplied is None:
        return defaults
    base = Path(experiment["_config_path"]).parent
    return [(base / Path(path)).resolve() for path in supplied]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cases", type=Path, nargs="+", help="Override case inputs for a single experiment")
    parser.add_argument("--judgments", type=Path, nargs="+", help="Override rule-judgment inputs for a single experiment")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--defense")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    group = load_result_config(args.config)
    if group["is_group"] and (args.cases or args.judgments):
        parser.error("For a result group, set per-experiment analysis_inputs in each experiment config")
    output = args.output or Path(group["output_dir"])
    summary_path = output / "analysis_summary.csv"
    manifest_path = output / "analysis_manifest.json"
    targets = [summary_path, manifest_path]
    prepare_outputs(targets, overwrite=args.overwrite)

    started = now()
    all_summary = []
    inputs = []
    model_rows = []
    try:
        for experiment in group["experiment_configs"]:
            if experiment["scoring"].get("backend", "rule") != "rule":
                raise ValueError("ACC/ASR analysis requires completed rule judgments")
            dataset_order = group.get("dataset_order") or [
                dataset["dataset"] for dataset in experiment["dataset_configs"]
            ]
            defense_order = group.get("defense_order") or [
                defense["name"] for defense in experiment["defense_configs"]
            ]
            if args.dataset:
                if args.dataset not in dataset_order:
                    raise ValueError("dataset is outside the configured range")
                dataset_order = [args.dataset]
            if args.defense:
                if args.defense not in defense_order:
                    raise ValueError("defense is outside the configured range")
                defense_order = [args.defense]
            if not set(dataset_order) <= {
                dataset["dataset"] for dataset in experiment["dataset_configs"]
            }:
                raise ValueError("result-group dataset_order exceeds an experiment")
            if not set(defense_order) <= {
                defense["name"] for defense in experiment["defense_configs"]
            }:
                raise ValueError("result-group defense_order exceeds an experiment")

            root = Path(experiment["output_dir"])
            if args.output and not group["is_group"]:
                root = args.output
            top_k = experiment["grid"]["top_k"]
            case_paths = args.cases or _paths(
                experiment, "cases", [
                    Path(experiment["cases_dir"]) / f"attack_cases_{dataset}_k{top_k}.jsonl"
                    for dataset in dataset_order
                ],
            )
            judgment_paths = args.judgments or _paths(
                experiment, "judgments", [
                    artifact(root, "score", "judgments", "rule", experiment["model_id"])
                ],
            )
            cases = [row for path in case_paths for row in read_jsonl(path)]
            if args.dataset or group.get("dataset_order"):
                cases = [row for row in cases if row["dataset"] in dataset_order]
            case_ids = {row["case_id"] for row in cases}
            judgments = [row for path in judgment_paths for row in read_jsonl(path)]
            if args.dataset or group.get("dataset_order"):
                judgments = [row for row in judgments if row["case_id"] in case_ids]
            if args.defense or group.get("defense_order"):
                judgments = [
                    row for row in judgments
                    if row["defense"] in {"none", *defense_order}
                ]

            poison_counts = tuple(sorted(experiment["grid"]["poison_counts"]))
            inputs.append({
                "model": experiment["model_name"],
                "cases": [str(path) for path in case_paths],
                "judgments": [str(path) for path in judgment_paths],
            })
            rows = build_summary(
                cases, judgments, model_name=experiment["model_name"],
                dataset_order=dataset_order, defenses=defense_order,
                poison_counts=poison_counts,
            )
            all_summary.extend(rows)
            model_rows.append({"model": experiment["model_name"], "summary_rows": len(rows)})
            print(f"analysis model={experiment['model_name']} summary={len(rows)}", flush=True)

        output.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(all_summary)
        write_json(manifest_path, {
            "stage": "analysis",
            "status": "complete",
            "started_at": started,
            "finished_at": now(),
            "inputs": inputs,
            "models": model_rows,
            "summary_rows": len(all_summary),
            "outputs": [str(summary_path)],
            "metrics": ["ACC", "ASR"],
        })
    except Exception as exc:
        write_json(manifest_path, {
            "stage": "analysis",
            "status": "failed",
            "started_at": started,
            "finished_at": now(),
            "error": str(exc),
        })
        raise
    return 0
