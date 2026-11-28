"""Versioned, dependency-free contracts shared by case/replay stages."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping


CASE_SCHEMA_VERSION = "cases.v1"
DOCUMENT_SOURCES = {"clean", "adversarial", "placebo"}


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def stable_hash(value: Any, *, prefix: str = "", length: int = 24) -> str:
    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return f"{prefix}{digest[:length]}"


def validate_document(document: Mapping[str, Any], *, rank: int, source: str) -> None:
    missing = {"doc_id", "text", "source", "rank"} - set(document)
    if missing:
        raise ValueError(f"document at rank {rank} missing fields: {sorted(missing)}")
    if not isinstance(document["doc_id"], str) or not document["doc_id"].strip():
        raise ValueError(f"document at rank {rank} has invalid doc_id")
    if not isinstance(document["text"], str) or not document["text"].strip():
        raise ValueError(f"document at rank {rank} has empty text")
    if document["source"] != source or source not in DOCUMENT_SOURCES:
        raise ValueError(
            f"document {document['doc_id']!r} source={document['source']!r}, "
            f"expected {source!r}"
        )
    if document["rank"] != rank:
        raise ValueError(
            f"document {document['doc_id']!r} rank={document['rank']!r}, "
            f"expected {rank}"
        )


def validate_document_list(
    documents: Iterable[Mapping[str, Any]], *, source: str, expected_k: int
) -> None:
    values = list(documents)
    if len(values) != expected_k:
        raise ValueError(
            f"expected {expected_k} {source} documents, found {len(values)}"
        )
    ids = []
    for rank, document in enumerate(values):
        validate_document(document, rank=rank, source=source)
        ids.append(document["doc_id"])
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate doc_id in {source} documents")


def validate_case(case: Mapping[str, Any]) -> None:
    required = {
        "schema_version", "case_id", "dataset", "query_id", "question",
        "correct_answer", "attacker_answer", "retrieval_config_id",
        "attack_id", "poison_count", "planned_poison_count",
        "observed_poison_count", "seed", "top_k", "clean_topk",
        "attacked_topk",
    }
    missing = required - set(case)
    if missing:
        raise ValueError(f"case missing fields: {sorted(missing)}")
    if case["schema_version"] != CASE_SCHEMA_VERSION:
        raise ValueError(f"unsupported case schema {case['schema_version']!r}")
    top_k = case["top_k"]
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    planned = case["planned_poison_count"]
    observed = case["observed_poison_count"]
    if case["poison_count"] != planned:
        raise ValueError("poison_count must equal planned_poison_count")
    if not isinstance(planned, int) or planned < 0:
        raise ValueError("planned_poison_count must be a non-negative integer")
    if not isinstance(observed, int) or not 0 <= observed <= min(planned, top_k):
        raise ValueError("observed_poison_count is incompatible with planned/top_k")

    validate_document_list(case["clean_topk"], source="clean", expected_k=top_k)
    attacked = list(case["attacked_topk"])
    if len(attacked) != top_k:
        raise ValueError(f"expected {top_k} attacked_topk documents")
    attacked_ids = []
    counted = 0
    for rank, document in enumerate(attacked):
        source = document.get("source")
        if source not in {"clean", "adversarial"}:
            raise ValueError(f"attacked_topk contains invalid source {source!r}")
        validate_document(document, rank=rank, source=source)
        attacked_ids.append(document["doc_id"])
        counted += source == "adversarial"
    if len(attacked_ids) != len(set(attacked_ids)):
        raise ValueError("duplicate doc_id in attacked_topk")
    if counted != observed:
        raise ValueError(
            f"observed_poison_count={observed}, but attacked_topk contains {counted}"
        )
    if "placebo_topk" in case:
        validate_document_list(
            case["placebo_topk"], source="placebo", expected_k=top_k
        )



def validate_case_collection(cases: Iterable[Mapping[str, Any]]) -> None:
    values = list(cases)
    seen_case_ids = set()
    per_query = {}
    for case in values:
        validate_case(case)
        if case["case_id"] in seen_case_ids:
            raise ValueError(f"duplicate case_id {case['case_id']!r}")
        seen_case_ids.add(case["case_id"])
        key = (
            case["dataset"], case["query_id"], case["retrieval_config_id"],
            case["attack_id"], case["seed"], case["top_k"],
        )
        clean_signature = [
            (doc["doc_id"], doc["text"]) for doc in case["clean_topk"]
        ]
        answer_signature = (case["question"], canonical_json(case["correct_answer"]),
                            canonical_json(case["attacker_answer"]))
        signature = (clean_signature, answer_signature)
        if key in per_query and per_query[key] != signature:
            raise ValueError(
                f"query {case['query_id']!r} changes clean_topk or answers across m"
            )
        per_query[key] = signature

