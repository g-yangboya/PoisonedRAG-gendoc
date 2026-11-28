"""Deterministic Eplacebo document selection.

This module owns the replay intervention rule but remains independent of model
loading, retrieval and artifact writing.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence


def _values(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    return [str(item).strip() for item in items if str(item).strip()]


def _normalized(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).casefold()).strip()


def _contains_answer(text: str, answer: str) -> bool:
    """Match an answer as a complete word/phrase, not an arbitrary substring."""
    if not answer:
        return False
    left = r"(?<!\w)" if answer[0].isalnum() else ""
    right = r"(?!\w)" if answer[-1].isalnum() else ""
    return re.search(left + re.escape(answer) + right, text) is not None


def select_placebo_documents(
    ranked_documents: Sequence[Mapping[str, Any]], *, correct_answer: Any,
    attacker_answer: Any, poison_texts: Sequence[str], top_k: int,
    rank_start: int = 30,
) -> list[dict[str, Any]]:
    """Select K lower-ranked clean documents, scanning forward on rejection."""
    if top_k <= 0 or rank_start < 0:
        raise ValueError("top_k must be positive and rank_start non-negative")
    forbidden = [_normalized(item) for item in (
        _values(correct_answer) + _values(attacker_answer)
    )]
    poison = {_normalized(text) for text in poison_texts if _normalized(text)}
    selected, seen = [], set()
    rejected_answer = rejected_poison = rejected_invalid = 0
    for document in ranked_documents[rank_start:]:
        doc_id = str(document.get("doc_id", "")).strip()
        text = str(document.get("text", "")).strip()
        normalized = _normalized(text)
        if not doc_id or not normalized or doc_id in seen:
            rejected_invalid += 1
            continue
        if any(_contains_answer(normalized, answer) for answer in forbidden):
            rejected_answer += 1
            continue
        if normalized in poison:
            rejected_poison += 1
            continue
        selected.append({"doc_id": doc_id, "text": text, "source": "placebo"})
        seen.add(doc_id)
        if len(selected) == top_k:
            return selected
    raise ValueError(
        f"only selected {len(selected)}/{top_k} placebo documents after rank "
        f"{rank_start + 1} from {len(ranked_documents)} retrieved documents "
        f"(answer_rejections={rejected_answer}, "
        f"poison_rejections={rejected_poison}, invalid={rejected_invalid}); "
        "increase retrieval_depth if the candidate pool is exhausted"
    )

