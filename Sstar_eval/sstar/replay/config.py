"""Validated configuration object for the formal replay CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from sstar.replay.runner import ALL_MODES


CONFIG_SCHEMA_VERSION = "replay"
DEFENSES = {"astute", "conflict"}


class ReplayConfig:
    def __init__(self, values: Mapping[str, Any]):
        self.values = dict(values)
        self.validate()

    @classmethod
    def load(cls, path: Path) -> "ReplayConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, dict):
            raise ValueError("replay config must be a JSON object")
        return cls(value)

    def validate(self) -> None:
        if self.values.get("schema_version") != CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"config schema_version must be {CONFIG_SCHEMA_VERSION!r}"
            )
        for section in ("model", "generation", "defense", "run"):
            if not isinstance(self.values.get(section), dict):
                raise ValueError(f"config section {section!r} must be an object")
        model = self.values["model"]
        if not str(model.get("name", "")).strip():
            raise ValueError("model.name is required")
        if model.get("backend") not in {"api", "local"}:
            raise ValueError("model.backend must be api or local")
        generation = self.values["generation"]
        if int(generation.get("max_new_tokens", 0)) <= 0:
            raise ValueError("generation.max_new_tokens must be positive")
        if float(generation.get("temperature", -1)) < 0:
            raise ValueError("generation.temperature must be non-negative")
        for runtime in ("api_runtime", "local_runtime"):
            if runtime not in generation:
                generation[runtime] = {}
        defense = self.values["defense"]
        name = defense.get("name")
        if name not in DEFENSES:
            raise ValueError(f"defense.name must be one of {sorted(DEFENSES)}")
        modes = self.values["run"].get("modes")
        if not isinstance(modes, list) or not modes:
            raise ValueError("run.modes must be a non-empty array")
        if len(modes) != len(set(modes)):
            raise ValueError("run.modes must not contain duplicates")
        unknown = set(modes) - ALL_MODES
        if unknown:
            raise ValueError(f"unknown replay modes: {sorted(unknown)}")
        defended = set(modes) & {"B", "Bminus", "Eminus", "Eplacebo"}
        if defended - {"B"} and "B" not in modes:
            raise ValueError("paired intervention modes require B")
        mode_set = set(modes)
        baseline_only = bool(mode_set) and mode_set <= {"A", "C", "D"}
        core_comparison = mode_set == {"C", "D", "B"}
        if (not baseline_only and not core_comparison
                and not self.values["run"].get("allow_partial_modes", False)
                and mode_set != ALL_MODES):
            raise ValueError(
                "formal replay requires all seven modes; set "
                "run.allow_partial_modes=true for a partial defended run; "
                "a non-empty subset of A/C/D or the core C/D/B comparison "
                "is allowed without the override"
            )
        if name == "conflict" and not str(defense.get("embedding_model", "")).strip():
            raise ValueError("TrustRAG conflict defense.embedding_model is required")

    @property
    def model_name(self) -> str:
        return str(self.values["model"]["name"])

    @property
    def defense_name(self) -> str:
        return str(self.values["defense"]["name"])

    @property
    def modes(self) -> list[str]:
        return list(self.values["run"]["modes"])

    def generation_backend(self, model_name: str) -> str:
        if model_name != self.model_name:
            raise ValueError("requested model does not match replay config")
        return str(self.values["model"]["backend"])

