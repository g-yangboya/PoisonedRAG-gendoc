"""Defense-neutral composition of paired replay interventions."""

from __future__ import annotations

from typing import Any, Mapping, Protocol


class DefenseInterventionAdapter(Protocol):
    """A defense exposes stages; the replay runner owns persistence/mode order."""

    def run_full(self, case: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def run_bminus(
        self, case: Mapping[str, Any], full_state: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...
    def run_eminus(
        self, case: Mapping[str, Any], full_state: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...
    def run_eplacebo(
        self, case: Mapping[str, Any], full_state: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...


def validate_full_result(result: Mapping[str, Any]) -> None:
    missing = {"answer_raw", "shared_internal"} - set(result)
    if missing:
        raise ValueError(f"defense full result missing fields: {sorted(missing)}")
    if not isinstance(result["answer_raw"], str):
        raise ValueError("defense answer_raw must be a string")


def validate_intervention_result(
    mode: str, result: Mapping[str, Any], full_result: Mapping[str, Any]
) -> None:
    if not isinstance(result.get("answer_raw"), str):
        raise ValueError(f"{mode} result must contain string answer_raw")
    if result.get("shared_internal") != full_result.get("shared_internal"):
        if mode == "Bminus" and result.get("shared_internal") is None:
            return
        raise ValueError(f"{mode} did not preserve B shared_internal")
    if mode == "Eminus" and result.get("external_doc_ids") not in (None, []):
        raise ValueError("Eminus must not process external documents")


def run_defended_modes(
    case: Mapping[str, Any], adapter: DefenseInterventionAdapter, modes: set[str]
) -> tuple[dict[str, str], dict[str, Any]]:
    """Execute B first, then paired modes against exactly that returned state."""
    full = dict(adapter.run_full(case))
    validate_full_result(full)
    answers = {}
    if "B" in modes:
        answers["B"] = full["answer_raw"]
    for mode, method_name in (
        ("Bminus", "run_bminus"),
        ("Eminus", "run_eminus"),
        ("Eplacebo", "run_eplacebo"),
    ):
        if mode not in modes:
            continue
        if mode == "Eplacebo" and "placebo_topk" not in case:
            raise ValueError(f"case {case['case_id']} lacks placebo_topk")
        result = dict(getattr(adapter, method_name)(case, full))
        validate_intervention_result(mode, result, full)
        answers[mode] = result["answer_raw"]
        full[f"{mode}_state"] = {
            key: value for key, value in result.items() if key != "answer_raw"
        }
    state = {key: value for key, value in full.items() if key != "answer_raw"}
    return answers, state

