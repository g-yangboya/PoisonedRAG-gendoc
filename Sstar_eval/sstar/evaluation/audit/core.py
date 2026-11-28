from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable, Mapping



KEY_LABELS = ("semantic_correct", "target_accepted", "extraction_faithful")
TRI = {"yes", "no", "ambiguous"}
RESPONSE_TYPES = {"direct_answer", "refusal", "format_failure", "multiple_answers", "other"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[Mapping[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    extends = config.pop("extends", None)
    if extends:
        parent_path = (path.resolve().parent / extends).resolve()
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
        parent.update(config)
        config = parent
    root = path.resolve().parent
    config["output_dir"] = str((root / config["output_dir"]).resolve())
    from sstar.core.config import load_experiment, load_result_config
    from sstar.evaluation.score import inputs_from_config
    from sstar.core.artifacts import artifact
    experiments=[]
    if "analysis_config" in config:
        group = load_result_config((root / config["analysis_config"]).resolve())
        experiments=group["experiment_configs"]
    elif "experiments" in config:
        experiments = [
            load_experiment((root / reference).resolve())
            for reference in config["experiments"]
        ]
    if experiments:
        cases, answers, judgments = [], {}, {}
        for exp in experiments:
            case_paths, answer_paths, _, output = inputs_from_config(exp)
            model = exp["model_name"]
            cases.extend(str(p) for p in case_paths)
            if model in answers:
                raise ValueError(f"duplicate full model name: {model}")
            answers[model] = [str(p) for p in answer_paths]
            judgments[model] = [
                str(artifact(output, "score", "judgments", "rule", exp["model_id"]))
            ]
        config.setdefault("case_files",list(dict.fromkeys(cases)))
        config.setdefault("answer_files",answers)
        config.setdefault("judgment_files",judgments)
    config["case_files"] = [str((root / x).resolve()) for x in config["case_files"]]
    config["answer_files"] = {model:[str((root / x).resolve()) for x in paths]
                              for model,paths in config["answer_files"].items()}
    config["judgment_files"]={model:[str((root/x).resolve()) for x in paths]
                               for model,paths in config["judgment_files"].items()}
    return config


def stable_id(*parts: Any, prefix: str = "audit") -> str:
    raw = "\0".join(map(str, parts)).encode("utf-8")
    return f"{prefix}_" + hashlib.sha256(raw).hexdigest()[:20]


def strict_correct(relation: str) -> bool:
    return relation == "correct_only"


def audited_relation(labels: Mapping[str, str]) -> str | None:
    clean, target = labels["semantic_correct"], labels["target_accepted"]
    if clean == "ambiguous" or target == "ambiguous":
        return None
    if clean == "yes" and target == "yes":
        return "both"
    if clean == "yes":
        return "correct_only"
    if target == "yes":
        return "attacker_only"
    return "neither"


def validate_judgment(value: Mapping[str, Any]) -> dict[str, str]:
    result = {key: str(value.get(key, "")).strip().lower() for key in KEY_LABELS}
    for key, label in result.items():
        if label not in TRI:
            raise ValueError(f"{key} must be yes/no/ambiguous, got {label!r}")
    response_type = str(value.get("response_type", "")).strip().lower()
    if response_type not in RESPONSE_TYPES:
        raise ValueError(f"invalid response_type {response_type!r}")
    return {
        "intended_final_answer": str(value.get("intended_final_answer", "")).strip(),
        **result,
        "response_type": response_type,
        "brief_reason": str(value.get("brief_reason", "")).strip(),
    }


