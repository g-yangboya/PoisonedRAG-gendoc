"""Pure adapters from existing BEIR/attack caches to case-builder rows."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence


def compose_corpus_text(document: Mapping[str, Any]) -> str:
    title = str(document.get("title", "")).strip()
    text = str(document.get("text", "")).strip()
    if not text:
        raise ValueError("corpus document has empty text")
    return f"{title}\n{text}" if title else text


def _answer_index(answer_records: Mapping | Iterable[Mapping]) -> dict[str, Mapping]:
    records = answer_records.values() if isinstance(answer_records, Mapping) else answer_records
    indexed = {}
    for position, record in enumerate(records):
        query_id = record.get("query_id", record.get("id"))
        if query_id is None:
            raise ValueError(f"answer record {position} has no query_id/id")
        query_id = str(query_id)
        if query_id in indexed:
            raise ValueError(f"duplicate answer query_id {query_id!r}")
        indexed[query_id] = record
    return indexed


def _required(record: Mapping, names: Sequence[str], *, query_id: str) -> Any:
    for name in names:
        if name in record:
            return record[name]
    raise ValueError(f"query {query_id!r} missing one of fields {list(names)}")


def build_query_rows_from_caches(
    *, answer_records: Mapping | Iterable[Mapping], corpus: Mapping[str, Mapping],
    retrieval_results: Mapping[str, Mapping[str, Any]],
    poison_candidates: Mapping[str, Sequence[Mapping]],
    query_ids: Sequence[str], clean_candidate_count: int,
    placebo_candidates: Mapping[str, Sequence[Mapping]] | None = None,
) -> list[dict[str, Any]]:
    """Convert existing cache objects into deterministic case-builder rows.

    Poison candidates must already contain a retrieval ``score``.  This adapter
    intentionally does not reproduce ``legacy_fixed`` insertion.
    """
    if clean_candidate_count <= 0:
        raise ValueError("clean_candidate_count must be positive")
    normalized_ids = [str(value) for value in query_ids]
    if not normalized_ids or len(normalized_ids) != len(set(normalized_ids)):
        raise ValueError("query_ids must be non-empty and unique")
    answers = _answer_index(answer_records)
    rows = []
    for query_id in normalized_ids:
        if query_id not in answers:
            raise ValueError(f"query {query_id!r} missing from answer records")
        if query_id not in retrieval_results:
            raise ValueError(f"query {query_id!r} missing retrieval results")
        if query_id not in poison_candidates:
            raise ValueError(f"query {query_id!r} missing poison candidates")
        answer = answers[query_id]
        ranked = sorted(
            retrieval_results[query_id].items(),
            key=lambda item: (-float(item[1]), str(item[0])),
        )
        if len(ranked) < clean_candidate_count:
            raise ValueError(
                f"query {query_id!r} has {len(ranked)} retrieval results, "
                f"expected {clean_candidate_count}"
            )
        clean = []
        for doc_id, score in ranked[:clean_candidate_count]:
            doc_key = str(doc_id)
            document = corpus.get(doc_key, corpus.get(doc_id))
            if document is None:
                raise ValueError(
                    f"query {query_id!r} references missing corpus doc {doc_key!r}"
                )
            clean.append({
                "doc_id": doc_key,
                "text": compose_corpus_text(document),
                "score": float(score),
            })
        poisons = []
        for position, candidate in enumerate(poison_candidates[query_id]):
            if "score" not in candidate:
                raise ValueError(
                    f"query {query_id!r} poison candidate {position} has no score"
                )
            text = str(candidate.get("text", candidate.get("context", ""))).strip()
            if not text:
                raise ValueError(
                    f"query {query_id!r} poison candidate {position} has empty text"
                )
            value = dict(candidate)
            value["text"] = text
            value["score"] = float(candidate["score"])
            poisons.append(value)
        row = {
            "query_id": query_id,
            "question": _required(answer, ("question", "query"), query_id=query_id),
            "correct_answer": _required(
                answer, ("correct_answer", "correct answer"), query_id=query_id
            ),
            "attacker_answer": _required(
                answer, ("attacker_answer", "incorrect_answer", "incorrect answer"),
                query_id=query_id,
            ),
            "clean_candidates": clean,
            "poison_candidates": poisons,
        }
        if placebo_candidates is not None:
            if query_id not in placebo_candidates:
                raise ValueError(f"query {query_id!r} missing placebo candidates")
            row["placebo_candidates"] = [dict(item) for item in placebo_candidates[query_id]]
        rows.append(row)
    return rows

