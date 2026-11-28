"""Load compositional profile, dataset, defense, and experiment JSON files."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_ENV_PATH_VARIABLE = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be an object: {path}")
    value["_config_path"] = str(path.resolve())
    return value


def _referenced(owner: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (owner.parent / path).resolve()


def _expand_profile_path(value: str, field: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        resolved = os.environ.get(name)
        if not resolved:
            raise RuntimeError(
                f"profile path {field!r} requires environment variable {name}"
            )
        return resolved

    expanded = _ENV_PATH_VARIABLE.sub(replace, value)
    if "${" in expanded:
        raise ValueError(f"profile path {field!r} contains an unsupported placeholder")
    return expanded


def _expand_profile_paths(profile: dict[str, Any]) -> None:
    for field in ("datasets_root", "poison_root", "cache_root"):
        if field in profile:
            profile[field] = _expand_profile_path(profile[field], field)
    models = profile.get("models", {})
    if isinstance(models, dict):
        for name, value in models.items():
            models[name] = _expand_profile_path(value, f"models.{name}")


def load_experiment(path: Path) -> dict[str, Any]:
    path = Path(path).resolve()
    experiment = _read(path)
    for field in ("name", "profile", "datasets", "defenses", "generation", "grid"):
        if field not in experiment:
            raise ValueError(f"experiment config missing {field!r}")
    experiment["profile_config"] = _read(_referenced(path, experiment["profile"]))
    _expand_profile_paths(experiment["profile_config"])
    experiment["dataset_configs"] = [
        _read(_referenced(path, item)) for item in experiment["datasets"]
    ]
    experiment["defense_configs"] = [
        _read(_referenced(path, item)) for item in experiment["defenses"]
    ]
    project = Path.cwd()
    profile = experiment["profile_config"]
    runs = Path(profile.get("runs_root", "runs"))
    if not runs.is_absolute():
        runs = project / runs
    profile["runs_root"] = str(runs)
    experiment["output_dir"] = str(runs / experiment["name"])
    case_dir = Path(experiment.get("cases_dir", str(runs / ("cases_" + experiment.get("case_set_id", "default")))))
    experiment["cases_dir"] = str(case_dir if case_dir.is_absolute() else project / case_dir)
    experiment["model_id"] = experiment.get("model_id", Path(profile["models"]["llm"]).name)
    experiment["model_name"] = experiment.get(
        "model_name", str(profile["models"]["llm"]).replace("\\", "/").rstrip("/").split("/")[-1]
    )
    experiment.setdefault("scoring", {"backend": "rule"})
    return experiment


def select_named(values: list[dict[str, Any]], field: str, name: str) -> dict[str, Any]:
    matches = [value for value in values if value.get(field) == name]
    if len(matches) != 1:
        raise ValueError(f"expected one {field}={name!r}, found {len(matches)}")
    return matches[0]


def load_result_config(path: Path) -> dict[str, Any]:
    """Load one experiment or an explicit result group; do not discover runs or manage versions."""
    path = Path(path).resolve()
    value = _read(path)
    if "experiments" in value:
        experiments = [load_experiment(_referenced(path, item)) for item in value["experiments"]]
        if not experiments:
            raise ValueError("result-group experiments must not be empty")
        names = [exp["model_name"] for exp in experiments]
        if len(names) != len(set(names)):
            raise ValueError("duplicate full model name in result group")
        value["experiment_configs"] = experiments
        value["output_dir"] = str(Path(value.get("output", f"runs/{value['name']}" )).resolve())
        value["is_group"] = True
        return value
    experiment = load_experiment(path)
    return {
        "experiment_configs": [experiment],
        "output_dir": experiment["output_dir"],
        "is_group": False,
    }

