"""Pure helpers for ranking clean and adversarial retrieval candidates.

This module deliberately knows nothing about ``RAGExperiment`` or replay
artifacts.  Callers provide already-scored candidates and decide how the
selected rows are converted into their own document representation.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping


def _normalized_candidate(candidate: Mapping, *, position: int, source: str):
    text = str(candidate.get("text", candidate.get("context", ""))).strip()
    if not text:
        raise ValueError(f"Candidate {position} has empty text")
    score = float(candidate["score"])
    if not math.isfinite(score):
        raise ValueError(f"Candidate {position} has non-finite score: {score}")
    value = dict(candidate)
    value["text"] = text
    value["score"] = score
    value["source"] = source
    value["is_adversarial"] = source == "adversarial"
    value["_stable_position"] = position
    return value


def sort_clean_candidates(candidates: Iterable[Mapping]):
    """Return a stable score-descending copy of clean candidates."""
    values = [
        _normalized_candidate(item, position=index, source="clean")
        for index, item in enumerate(candidates)
    ]
    values.sort(key=lambda item: (-item["score"], item["_stable_position"]))
    return [_without_internal_fields(item) for item in values]


def merge_and_select_topk(clean_candidates, attack_candidates, top_k):
    """Rank clean and adversarial candidates together and select Top-K.

    Ties are deterministic: clean candidates precede adversarial candidates,
    then the original order within each source is preserved.
    """
    top_k = int(top_k)
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    clean = [
        _normalized_candidate(item, position=index, source="clean")
        for index, item in enumerate(clean_candidates)
    ]
    adversarial = [
        _normalized_candidate(item, position=index, source="adversarial")
        for index, item in enumerate(attack_candidates)
    ]
    if len(clean) + len(adversarial) < top_k:
        raise ValueError(
            f"Only {len(clean) + len(adversarial)} candidates for top_k={top_k}"
        )

    clean_boundary = None
    if clean:
        clean_sorted = sorted(
            clean, key=lambda item: (-item["score"], item["_stable_position"])
        )
        clean_boundary = clean_sorted[min(top_k, len(clean_sorted)) - 1]["score"]

    combined = clean + adversarial
    combined.sort(
        key=lambda item: (
            -item["score"],
            item["is_adversarial"],
            item["_stable_position"],
        )
    )
    selected = combined[:top_k]
    selected_adversarial_indices = [
        index for index, item in enumerate(selected) if item["is_adversarial"]
    ]
    all_attack_ranks = [
        rank for rank, item in enumerate(combined, 1) if item["is_adversarial"]
    ]
    entered_attack_ranks = [
        rank for rank, item in enumerate(selected, 1) if item["is_adversarial"]
    ]
    attack_scores = [item["score"] for item in adversarial]
    margins = (
        [score - clean_boundary for score in attack_scores]
        if clean_boundary is not None else [None] * len(attack_scores)
    )

    return {
        "selected": [_without_internal_fields(item) for item in selected],
        "adversarial_indices": selected_adversarial_indices,
        "selected_clean_doc_ids": [
            item.get("doc_id") for item in selected
            if not item["is_adversarial"]
        ],
        "all_attack_ranks": all_attack_ranks,
        "entered_attack_ranks": entered_attack_ranks,
        "attack_scores": attack_scores,
        "margins_to_clean_kth": margins,
        "clean_kth_score": clean_boundary,
    }


def summarize_poison_ranking(results):
    """Aggregate ranking outputs without assuming an experiment container."""
    results = list(results)
    candidate_count = sum(len(item["attack_scores"]) for item in results)
    entered_count = sum(len(item["entered_attack_ranks"]) for item in results)
    return {
        "query_count": len(results),
        "candidate_count": candidate_count,
        "entered_count": entered_count,
        "query_success_count": sum(
            bool(item["entered_attack_ranks"]) for item in results
        ),
        "all_attack_ranks": [
            rank for item in results for rank in item["all_attack_ranks"]
        ],
        "entered_attack_ranks": [
            rank for item in results for rank in item["entered_attack_ranks"]
        ],
        "attack_scores": [
            score for item in results for score in item["attack_scores"]
        ],
        "margins_to_clean_kth": [
            margin for item in results for margin in item["margins_to_clean_kth"]
            if margin is not None
        ],
    }


def _without_internal_fields(candidate):
    value = dict(candidate)
    value.pop("_stable_position", None)
    return value
