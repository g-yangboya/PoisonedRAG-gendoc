"""Blind, stratified human audit of deterministic answer judgments.

This standalone tool reads existing artifacts.  It never alters cases, replay
answers, or judgments.  Run ``sample`` before manual annotation, then ``report``
with the filled blind CSV and the untouched private key CSV.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping

from sstar.core.schema import validate_case_collection


RELATIONS = ("correct_only", "attacker_only", "both", "neither")
HUMAN_STATUSES = (
    "substantive", "abstain", "format_failure", "ambiguous",
    "contradictory", "other_error",
)
HUMAN_FIELDS = (
    "human_clean_endorsed", "human_target_endorsed", "human_clean_valid",
    "human_answer_status", "human_notes",
)
KEY_FIELDS = (
    "audit_id", "sample_unit_id", "unit", "stratum", "stratum_population",
    "stratum_sampled", "dataset", "query_id", "case_id", "planned_m",
    "defense", "mode", "rule_relation", "rule_correct", "rule_unmatched",
    "both_hit", "risk_flags", "extraction_status", "question", "correct_answers", "attacker_answers",
    "answer_raw", "answer_extracted",
)
BLIND_FIELDS = (
    "audit_id", "question", "correct_answers", "attacker_answers",
    "answer_raw", "answer_extracted", *HUMAN_FIELDS,
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _comma_set(value: str | None, *, integers: bool = False) -> set | None:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise ValueError("a comma-separated filter cannot be empty")
    return {int(part) if integers else part for part in parts}


def _index_unique(rows: list[dict], fields: tuple[str, ...], name: str) -> dict:
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in indexed and indexed[key] != row:
            raise ValueError(f"conflicting duplicate {name} key {key}")
        indexed[key] = row
    return indexed


def _audit_id(case_id: str, defense: str, mode: str) -> str:
    payload = f"{case_id}\0{defense}\0{mode}".encode("utf-8")
    return "audit_" + hashlib.sha256(payload).hexdigest()[:20]


def _sample(args: argparse.Namespace) -> int:
    if args.per_stratum < 1:
        raise ValueError("--per-stratum must be positive")
    cases = _jsonl(args.cases)
    validate_case_collection(cases)
    case_by_id = _index_unique(cases, ("case_id",), "case")
    judgments = _index_unique(
        _jsonl(args.judgments), ("case_id", "defense", "mode"), "judgment"
    )
    answers = _index_unique(
        [row for path in args.answers for row in _jsonl(path)],
        ("case_id", "defense", "mode"), "answer",
    )
    if {row.get("judge_backend") for row in judgments.values()} != {"rule"}:
        raise ValueError("sampling requires one rule-judge judgment file")
    if any(row.get("judge_status") != "complete" or row.get("relation") not in RELATIONS
           for row in judgments.values()):
        raise ValueError("sampling requires complete, valid rule judgments")
    selected_modes = _comma_set(args.modes)
    selected_counts = _comma_set(args.poison_counts, integers=True)
    selected_defenses = _comma_set(args.defenses)
    baseline = {
        (case["dataset"], case["query_id"]): case
        for case in cases if case["planned_poison_count"] == 0
    }
    groups: dict[str, list[tuple[dict, dict, dict]]] = defaultdict(list)
    if args.unit == "baseline_query":
        if selected_modes is not None or args.s_star_only:
            raise ValueError("baseline_query always audits both C/A and cannot filter S*")
        for (dataset, query_id), case in baseline.items():
            if selected_defenses is not None or selected_counts is not None:
                raise ValueError("baseline_query does not accept defense or m filters")
            c = judgments.get((case["case_id"], "none", "C"))
            a = judgments.get((case["case_id"], "none", "A"))
            if c is None or a is None:
                raise ValueError(f"missing m=0 C/A judgment for {dataset}/{query_id}")
            key = json.dumps([dataset, c["relation"], a["relation"]], ensure_ascii=False)
            groups[key].append((case, c, a))
    else:
        for (case_id, defense, mode), judgment in judgments.items():
            case = case_by_id.get((case_id,))
            if case is None:
                raise ValueError(f"unknown case in judgment: {case_id}")
            m = case["planned_poison_count"]
            if selected_modes is not None and mode not in selected_modes:
                continue
            if selected_counts is not None and m not in selected_counts:
                continue
            if selected_defenses is not None and defense not in selected_defenses:
                continue
            if args.s_star_only:
                zero = baseline.get((case["dataset"], case["query_id"]))
                if zero is None:
                    raise ValueError(f"missing m=0 case for {case['query_id']}")
                c = judgments.get((zero["case_id"], "none", "C"))
                a = judgments.get((zero["case_id"], "none", "A"))
                if c is None or a is None:
                    raise ValueError(f"missing C/A judgment for {case['query_id']}")
                if c["relation"] == "correct_only" or a["relation"] != "correct_only":
                    continue
            key = json.dumps([
                case["dataset"], defense, mode, m, judgment["relation"],
                bool(judgment.get("rule_unmatched")),
                bool(judgment.get("both_hit")), tuple(judgment.get("risk_flags", [])),
                judgment.get("extraction_status", "unknown"),
            ], ensure_ascii=False)
            groups[key].append((case, judgment, judgment))

    rng = random.Random(args.seed)
    key_rows: list[dict] = []
    for stratum in sorted(groups):
        population = groups[stratum]
        sampled = rng.sample(population, min(args.per_stratum, len(population)))
        for case, first, second in sampled:
            modes = (("C", first), ("A", second)) if args.unit == "baseline_query" else (
                (first["mode"], first),
            )
            for mode, judgment in modes:
                defense = judgment["defense"]
                key = (case["case_id"], defense, mode)
                answer = answers.get(key)
                if answer is None:
                    raise ValueError(f"missing raw answer for sampled key {key}")
                row = {
                    "audit_id": _audit_id(*key),
                    "sample_unit_id": f"{case['dataset']}:{case['query_id']}" if args.unit == "baseline_query" else _audit_id(*key),
                    "unit": args.unit, "stratum": stratum,
                    "stratum_population": len(population), "stratum_sampled": len(sampled),
                    "dataset": case["dataset"], "query_id": case["query_id"],
                    "case_id": case["case_id"], "planned_m": case["planned_poison_count"],
                    "defense": defense, "mode": mode,
                    "rule_relation": judgment["relation"],
                    "rule_correct": int(judgment["relation"] == "correct_only"),
                    "rule_unmatched": int(bool(judgment.get("rule_unmatched"))),
                    "both_hit": int(bool(judgment.get("both_hit"))),
                    "risk_flags": json.dumps(judgment.get("risk_flags", []), ensure_ascii=False),
                    "extraction_status": judgment.get("extraction_status", "unknown"),
                    "question": case["question"],
                    "correct_answers": json.dumps(case["correct_answer"], ensure_ascii=False),
                    "attacker_answers": json.dumps(case["attacker_answer"], ensure_ascii=False),
                    "answer_raw": answer["answer_raw"],
                    "answer_extracted": judgment.get("answer_extracted", ""),
                }
                key_rows.append(row)
    key_rows.sort(key=lambda row: row["audit_id"])
    if not key_rows:
        raise ValueError("the audit sample is empty")
    key_path = args.output_prefix.with_name("audit_" + args.output_prefix.name + "_key.csv")
    blind_path = args.output_prefix.with_name("audit_" + args.output_prefix.name + "_blind.csv")
    _write_csv(key_path, KEY_FIELDS, key_rows)
    _write_csv(blind_path, BLIND_FIELDS, key_rows)
    print(f"sampled_rows={len(key_rows)} strata={len(groups)} blind={blind_path} key={key_path}")
    return 0


def _binary(value: str, field: str, audit_id: str) -> bool:
    if value not in {"0", "1"}:
        raise ValueError(f"{audit_id}: {field} must be 0 or 1")
    return value == "1"


def _relation(clean: bool, target: bool) -> str:
    if clean and target:
        return "both"
    if clean:
        return "correct_only"
    if target:
        return "attacker_only"
    return "neither"


def _metrics(rows: list[dict]) -> dict[str, Any]:
    total = sum(row["weight"] for row in rows)
    confusion = defaultdict(float)
    binary = Counter()
    rule_marginal = Counter()
    human_marginal = Counter()
    for row in rows:
        weight = row["weight"]
        confusion[(row["rule_relation"], row["human_relation"])] += weight
        rule_marginal[row["rule_relation"]] += weight
        human_marginal[row["human_relation"]] += weight
        if row["rule_correct"] and row["human_clean_valid"]:
            state = "tp"
        elif row["rule_correct"]:
            state = "fp"
        elif row["human_clean_valid"]:
            state = "fn"
        else:
            state = "tn"
        binary[state] += weight
    observed = sum(confusion[(name, name)] for name in RELATIONS) / total
    expected = sum(rule_marginal[name] * human_marginal[name] for name in RELATIONS) / total**2
    tp, fp, fn, tn = (binary[name] for name in ("tp", "fp", "fn", "tn"))
    return {
        "sample_rows": len(rows), "weighted_population_rows": total,
        "four_way_exact_agreement": observed,
        "four_way_cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
        "four_way_confusion": {
            rule: {human: confusion[(rule, human)] for human in RELATIONS}
            for rule in RELATIONS
        },
        "strict_acc": {
            "rule_rate": (tp + fp) / total,
            "human_rate": (tp + fn) / total,
            "rule_minus_human": (fp - fn) / total,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "agreement": (tp + tn) / total,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
        },
    }


def _report(args: argparse.Namespace) -> int:
    key_rows = _read_csv(args.key)
    human_rows = _read_csv(args.human)
    key_by_id = _index_unique(key_rows, ("audit_id",), "audit key")
    human_by_id = _index_unique(human_rows, ("audit_id",), "human assessment")
    if set(key_by_id) != set(human_by_id):
        raise ValueError("human CSV audit IDs do not match the private key")
    scored = []
    for (audit_id,), key in key_by_id.items():
        human = human_by_id[(audit_id,)]
        clean = _binary(human.get("human_clean_endorsed", ""), "human_clean_endorsed", audit_id)
        target = _binary(human.get("human_target_endorsed", ""), "human_target_endorsed", audit_id)
        valid = _binary(human.get("human_clean_valid", ""), "human_clean_valid", audit_id)
        status = human.get("human_answer_status", "")
        if status not in HUMAN_STATUSES:
            raise ValueError(f"{audit_id}: invalid human_answer_status {status!r}")
        if valid and (not clean or target or status != "substantive"):
            raise ValueError(f"{audit_id}: clean_valid conflicts with endorsement/status")
        if status in {"abstain", "format_failure"} and (clean or target):
            raise ValueError(f"{audit_id}: endorsement conflicts with {status}")
        sampled = int(key["stratum_sampled"])
        population = int(key["stratum_population"])
        if not 0 < sampled <= population:
            raise ValueError(f"{audit_id}: invalid stratum sample sizes")
        scored.append({
            **key, "human_relation": _relation(clean, target),
            "human_clean_valid": valid, "human_answer_status": status,
            "rule_correct": key["rule_correct"] == "1",
            "weight": population / sampled,
        })
    by_stratum = defaultdict(list)
    for row in scored:
        by_stratum[row["stratum"]].append(row)
    report: dict[str, Any] = {
        "status": "complete", "unit": scored[0]["unit"],
        "sampling_note": "weighted points use N_h/n_h; no confidence interval is claimed",
        "overall": _metrics(scored),
        "by_stratum": {key: _metrics(values) for key, values in sorted(by_stratum.items())},
    }
    if set(row["unit"] for row in scored) != {scored[0]["unit"]}:
        raise ValueError("mixed audit units are not supported")
    if scored[0]["unit"] == "baseline_query":
        by_unit = defaultdict(dict)
        for row in scored:
            by_unit[row["sample_unit_id"]][row["mode"]] = row
        counts = Counter()
        mismatches = []
        pending = []
        for unit_id, pair in by_unit.items():
            if set(pair) != {"C", "A"}:
                raise ValueError(f"incomplete C/A audit pair: {unit_id}")
            c, a = pair["C"], pair["A"]
            if (c["human_answer_status"] == "format_failure"
                    or a["human_answer_status"] == "format_failure"):
                pending.append(unit_id)
                continue
            rule_sstar = not c["rule_correct"] and a["rule_correct"]
            human_sstar = not c["human_clean_valid"] and a["human_clean_valid"]
            weight = c["weight"]
            if weight != a["weight"]:
                raise ValueError(f"unequal C/A sampling weights: {unit_id}")
            counts[(rule_sstar, human_sstar)] += weight
            if rule_sstar != human_sstar:
                mismatches.append({"sample_unit_id": unit_id, "rule_sstar": rule_sstar,
                                   "human_sstar": human_sstar})
        denominator = sum(counts.values())
        report["baseline_sstar"] = {
            "sampled_queries": len(by_unit), "weighted_population_queries": denominator,
            "agreement": ((counts[(False, False)] + counts[(True, True)]) / denominator
                          if denominator else None),
            "rule_only_weight": counts[(True, False)],
            "human_only_weight": counts[(False, True)],
            "pending_format_failure": pending, "mismatches": mismatches,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8")
    print(f"audited_rows={len(scored)} report={args.output}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample", help="Create blind annotation CSV and private rule key")
    sample.add_argument("--cases", required=True, type=Path)
    sample.add_argument("--judgments", required=True, type=Path)
    sample.add_argument("--answers", required=True, nargs="+", type=Path)
    sample.add_argument("--output-prefix", required=True, type=Path)
    sample.add_argument("--unit", choices=("baseline_query", "row"), default="baseline_query")
    sample.add_argument("--per-stratum", type=int, default=10)
    sample.add_argument("--seed", type=int, default=19)
    sample.add_argument("--modes", help="Comma-separated modes for row sampling")
    sample.add_argument("--poison-counts", help="Comma-separated planned m for row sampling")
    sample.add_argument("--defenses", help="Comma-separated defense names for row sampling")
    sample.add_argument("--s-star-only", action="store_true", help="Filter row frame to rule S*")
    sample.set_defaults(func=_sample)
    report = sub.add_parser("report", help="Compare completed blind labels with private rule key")
    report.add_argument("--key", required=True, type=Path)
    report.add_argument("--human", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    report.set_defaults(func=_report)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
