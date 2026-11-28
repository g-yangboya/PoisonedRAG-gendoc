"""Build defense-independent, stable experiment cases from scored candidates.

The input JSONL contains one row per query with ``clean_candidates`` and
``poison_candidates``.  Candidate scores are produced by the retrieval/attack
stage; this module freezes them into cases and never calls a model itself.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from sstar.attack.ranking import merge_and_select_topk, sort_clean_candidates
from sstar.attack.case_inputs import build_query_rows_from_caches
from sstar.core.schema import (
    CASE_SCHEMA_VERSION,
    canonical_json,
    stable_hash,
    validate_case_collection,
)


def _candidate_document(
    candidate: Mapping[str, Any], *, source: str, query_id: str, position: int
) -> dict[str, Any]:
    text = str(candidate.get("text", candidate.get("context", ""))).strip()
    if not text:
        raise ValueError(f"{source} candidate {position} has empty text")
    supplied_id = candidate.get("doc_id")
    if supplied_id is None:
        supplied_id = stable_hash(
            {"query_id": query_id, "source": source, "position": position, "text": text},
            prefix=f"{source}_",
        )
    doc_id = str(supplied_id).strip()
    if not doc_id:
        raise ValueError(f"{source} candidate {position} has empty doc_id")
    value = dict(candidate)
    value.update({"doc_id": doc_id, "text": text, "source": source})
    return value


def _ranked_documents(candidates: Sequence[Mapping[str, Any]], source: str) -> list[dict]:
    documents = []
    for rank, candidate in enumerate(candidates):
        document = {
            "doc_id": str(candidate["doc_id"]),
            "text": str(candidate["text"]),
            "source": source,
            "rank": rank,
        }
        if "score" in candidate:
            document["score"] = float(candidate["score"])
        if candidate.get("attack_type") is not None:
            document["attack_type"] = str(candidate["attack_type"])
        if candidate.get("text_transform") is not None:
            document["text_transform"] = str(candidate["text_transform"])
        documents.append(document)
    return documents


def build_cases(
    query_rows: Iterable[Mapping[str, Any]], *, dataset: str,
    retrieval_config_id: str, attack_id: str, top_k: int,
    poison_counts: Sequence[int], seed: int,
) -> list[dict[str, Any]]:
    """Freeze scored candidates into validated cases for every requested m."""
    top_k = int(top_k)
    counts = sorted(set(int(value) for value in poison_counts))
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not counts or counts[0] < 0:
        raise ValueError("poison_counts must be non-empty non-negative integers")

    cases = []
    seen_query_ids = set()
    for row_index, row in enumerate(query_rows):
        missing = {"query_id", "question", "correct_answer", "attacker_answer",
                   "clean_candidates", "poison_candidates"} - set(row)
        if missing:
            raise ValueError(f"input row {row_index} missing fields: {sorted(missing)}")
        query_id = str(row["query_id"]).strip()
        if not query_id or query_id in seen_query_ids:
            raise ValueError(f"invalid or duplicate query_id {query_id!r}")
        seen_query_ids.add(query_id)

        clean_input = [
            _candidate_document(item, source="clean", query_id=query_id, position=i)
            for i, item in enumerate(row["clean_candidates"])
        ]
        poison_input = [
            _candidate_document(item, source="adversarial", query_id=query_id, position=i)
            for i, item in enumerate(row["poison_candidates"])
        ]
        if len(poison_input) < max(counts):
            raise ValueError(
                f"query {query_id!r} has {len(poison_input)} poison candidates, "
                f"but m={max(counts)} was requested"
            )
        clean_sorted = sort_clean_candidates(clean_input)
        if len(clean_sorted) < top_k:
            raise ValueError(
                f"query {query_id!r} has {len(clean_sorted)} clean candidates, "
                f"expected at least top_k={top_k}"
            )
        clean_topk = _ranked_documents(clean_sorted[:top_k], "clean")

        placebo_topk = None
        if row.get("placebo_candidates") is not None:
            placebo_input = [
                _candidate_document(item, source="placebo", query_id=query_id, position=i)
                for i, item in enumerate(row["placebo_candidates"])
            ]
            if len(placebo_input) != top_k:
                raise ValueError(
                    f"query {query_id!r} placebo count must equal top_k={top_k}"
                )
            placebo_topk = _ranked_documents(placebo_input, "placebo")

        for poison_count in counts:
            ranking = merge_and_select_topk(
                clean_input, poison_input[:poison_count], top_k
            )
            attacked_topk = _ranked_documents(ranking["selected"], "clean")
            for rank, (document, selected) in enumerate(
                zip(attacked_topk, ranking["selected"])
            ):
                document["source"] = selected["source"]
                document["rank"] = rank
            observed = len(ranking["adversarial_indices"])
            identity = {
                "dataset": dataset, "query_id": query_id,
                "retrieval_config_id": retrieval_config_id, "attack_id": attack_id,
                "poison_count": poison_count, "seed": int(seed),
            }
            case = {
                "schema_version": CASE_SCHEMA_VERSION,
                "case_id": stable_hash(identity, prefix="case_"),
                **identity,
                "question": row["question"],
                "correct_answer": row["correct_answer"],
                "attacker_answer": row["attacker_answer"],
                "top_k": top_k,
                "planned_poison_count": poison_count,
                "observed_poison_count": observed,
                "clean_topk": clean_topk,
                "attacked_topk": attacked_topk,
            }
            if placebo_topk is not None:
                case["placebo_topk"] = placebo_topk
            cases.append(case)
    validate_case_collection(cases)
    return cases


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_query_ids(path: Path) -> list[str]:
    text_value = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        values = json.loads(text_value)
        if not isinstance(values, list):
            raise ValueError("query ID JSON must contain an array")
        return [str(value) for value in values]
    return [line.strip() for line in text_value.splitlines() if line.strip()]


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def write_case_artifacts(
    cases: Sequence[Mapping[str, Any]], output_dir: Path, *, prefix: str = ""
) -> None:
    validate_case_collection(cases)
    payload = "".join(canonical_json(case) + "\n" for case in cases)
    stem = f"_{prefix}" if prefix else ""
    cases_path = output_dir / f"attack_cases{stem}.jsonl"
    manifest = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_count": len(cases),
        "query_count": len({(case["dataset"], case["query_id"]) for case in cases}),
        "datasets": sorted({case["dataset"] for case in cases}),
        "top_k": sorted({case["top_k"] for case in cases}),
        "poison_counts": sorted({case["poison_count"] for case in cases}),
        "cases_file": cases_path.name,
    }
    _atomic_write(cases_path, payload)
    _atomic_write(
        output_dir / f"attack_manifest{stem}.json",
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Prepared candidate-row JSONL")
    source.add_argument("--answers", type=Path, help="Existing answer metadata JSON")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--retrieval-results", type=Path)
    parser.add_argument("--poison-candidates", type=Path)
    parser.add_argument("--placebo-candidates", type=Path)
    parser.add_argument("--query-ids", type=Path)
    parser.add_argument("--clean-candidate-count", type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--retrieval-config-id", required=True)
    parser.add_argument("--attack-id", required=True)
    parser.add_argument("--top-k", required=True, type=int)
    parser.add_argument("--poison-counts", default="0,1,2,3,4,5")
    parser.add_argument("--seed", default=19, type=int)
    parser.add_argument("--overwrite",action="store_true")
    args = parser.parse_args(argv)
    counts = [int(value.strip()) for value in args.poison_counts.split(",")]
    if args.input is not None:
        rows = _read_jsonl(args.input)
    else:
        required_paths = {
            "--corpus": args.corpus,
            "--retrieval-results": args.retrieval_results,
            "--poison-candidates": args.poison_candidates,
            "--query-ids": args.query_ids,
        }
        missing = [name for name, value in required_paths.items() if value is None]
        if missing:
            parser.error("--answers cache mode also requires " + ", ".join(missing))
        rows = build_query_rows_from_caches(
            answer_records=_read_json(args.answers), corpus=_read_json(args.corpus),
            retrieval_results=_read_json(args.retrieval_results),
            poison_candidates=_read_json(args.poison_candidates),
            placebo_candidates=(
                _read_json(args.placebo_candidates) if args.placebo_candidates else None
            ),
            query_ids=_read_query_ids(args.query_ids),
            clean_candidate_count=args.clean_candidate_count or args.top_k,
        )
    cases = build_cases(
        rows, dataset=args.dataset,
        retrieval_config_id=args.retrieval_config_id, attack_id=args.attack_id,
        top_k=args.top_k, poison_counts=counts, seed=args.seed,
    )
    from sstar.core.artifacts import prepare_outputs
    prepare_outputs([args.output/f"attack_{role}_{args.dataset}_k{args.top_k}.{ext}" for role,ext in
                     [("cases","jsonl"),("manifest","json")]],overwrite=args.overwrite)
    write_case_artifacts(cases, args.output, prefix=f"{args.dataset}_k{args.top_k}")
    print(f"Wrote {len(cases)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

