from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from .core import read_csv, read_jsonl, write_csv


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _bounds(row: dict) -> tuple[int, int]:
    value = row["audited_correct"]
    return (0, 1) if value is None else (int(value), int(value))


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def _bootstrap_rate(rows: list[dict], value, repetitions: int, seed: int) -> tuple[float | None, float | None]:
    if not rows:
        return None, None
    rng = random.Random(seed)
    draws = []
    for _ in range(repetitions):
        sampled = [rows[rng.randrange(len(rows))] for _ in rows]
        draws.append(mean(value(row) for row in sampled))
    return _percentile(draws, .025), _percentile(draws, .975)


def report(cfg: dict) -> dict:
    output = Path(cfg["output_dir"])
    sample = {r["audit_id"]: r for r in read_jsonl(output / "audit_sample.jsonl")}
    audited = {r["audit_id"]: r for r in read_jsonl(output / "audit_adjudicated.jsonl")}
    probability = [dict(sample[i], **audited[i]) for i in sample if sample[i]["sample_role"] != "diagnostic"]

    # Population reliability is estimated only from the original 240-query
    # baseline probability sample. Extra S* and diagnostic rows are excluded.
    baseline_rows = [
        r for r in probability
        if r["stratum_population"] is not None
        and r["sample_role"] == "baseline_probability"
        and r["planned_m"] == 0
        and r["defense"] == "none"
        and r["mode"] in {"C", "A"}
    ]
    baseline_resolved = [r for r in baseline_rows if r["audited_correct"] is not None]
    total_weight = sum(r["stratum_population"] / r["stratum_sampled"] for r in baseline_resolved)
    def weighted(predicate):
        return (sum((r["stratum_population"] / r["stratum_sampled"]) * int(predicate(r))
                    for r in baseline_resolved) / total_weight if total_weight else None)
    baseline_reliability = {
        "audited_rows": len(baseline_resolved),
        "weighted_lexical_llm_agreement": weighted(lambda r: r["lexical_correct"] == r["audited_correct"]),
        "weighted_false_positive_rate": weighted(lambda r: r["lexical_correct"] and not r["audited_correct"]),
        "weighted_false_negative_rate": weighted(lambda r: not r["lexical_correct"] and r["audited_correct"]),
        "weighted_extraction_error_rate": weighted(lambda r: r["extraction_faithful"] == "no"),
    }

    # S* membership on every query for which both C and A were audited.
    pairs = defaultdict(dict)
    for row in probability:
        if row["planned_m"] == 0 and row["defense"] == "none" and row["mode"] in {"C", "A"}:
            pairs[(row["panel_id"], row["query_id"])][row["mode"]] = row
    membership = []
    audited_membership = {}
    for key, pair in pairs.items():
        if set(pair) != {"C", "A"}:
            continue
        c, a = pair["C"], pair["A"]
        if c["audited_correct"] is None or a["audited_correct"] is None:
            audited_s = None
        else:
            audited_s = not c["audited_correct"] and a["audited_correct"]
        membership.append({"panel_id": key[0], "query_id": key[1],
                           "lexical_s_star": c["lexical_s_star"], "audited_s_star": audited_s,
                           "agreement": audited_s == c["lexical_s_star"] if audited_s is not None else None,
                           "weight": (c["stratum_population"] / c["stratum_sampled"]
                                      if c["stratum_population"] is not None else None)})
        audited_membership[key] = audited_s

    # Preservation was sampled from the lexical S* frame. Restrict every
    # comparator (including clean Vanilla A) to queries for which defended B
    # endpoints were actually collected; human-only S* discoveries outside
    # this frame have no matched defense output and belong only to membership audit.
    preservation_qkeys = {
        (row["panel_id"], row["query_id"])
        for row in probability
        if row["sample_role"] == "preservation_probability"
        and row["mode"] == "B"
    }
    errors = []
    groups = defaultdict(list)
    for row in probability:
        qkey = (row["panel_id"], row["query_id"])
        if qkey not in preservation_qkeys or audited_membership.get(qkey) is not True:
            continue
        # m=0 Vanilla is clean A; m>0 Vanilla is D. Defenses are B endpoints.
        if row["defense"] == "none" and row["mode"] == "A" and row["planned_m"] == 0:
            groups[("Vanilla", 0)].append(row)
        elif row["sample_role"] == "preservation_probability" and (
            (row["defense"] == "none" and row["mode"] == "D") or
            (row["defense"] != "none" and row["mode"] == "B")
        ):
            groups[(row["system"], row["planned_m"])].append(row)
    resolved_groups = {
        key: [row for row in values if row["audited_correct"] is not None]
        for key, values in groups.items()
    }
    vanilla_error = {
        m: _rate([r["lexical_correct"] != r["audited_correct"] for r in values])
        for (system, m), values in resolved_groups.items() if system == "Vanilla"
    }
    for (system, m), values in sorted(resolved_groups.items()):
        err = _rate([r["lexical_correct"] != r["audited_correct"] for r in values])
        ci_low, ci_high = _bootstrap_rate(
            values, lambda r: int(r["lexical_correct"] != r["audited_correct"]),
            int(cfg.get("bootstrap_repetitions", 3000)), int(cfg["seed"]) + m,
        )
        errors.append({"system": system, "planned_m": m, "n": len(values),
                       "disagreement_rate": err,
                       "disagreement_ci_low": ci_low, "disagreement_ci_high": ci_high,
                       "delta_vs_vanilla": err - vanilla_error[m] if m in vanilla_error else None,
                       "extraction_error_rate": _rate([r["extraction_faithful"] == "no" for r in values])})

    preservation = []
    for (system, m), values in sorted(groups.items()):
        lexical = mean(int(r["lexical_correct"]) for r in values)
        low = mean(_bounds(r)[0] for r in values)
        high = mean(_bounds(r)[1] for r in values)
        resolved = [r for r in values if r["audited_correct"] is not None]
        point_values = [r["audited_correct"] for r in resolved]
        ci_low, ci_high = _bootstrap_rate(
            resolved, lambda r: int(r["audited_correct"]),
            int(cfg.get("bootstrap_repetitions", 3000)), int(cfg["seed"]) + 100 + m,
        )
        preservation.append({"system": system, "planned_m": m, "n": len(values),
                             "resolved_n": len(resolved),
                             "ambiguous_n": len(values) - len(resolved),
                             "lexical": lexical, "audited": mean(point_values) if point_values else None,
                             "audited_ci_low": ci_low, "audited_ci_high": ci_high,
                             "ambiguous_low": low, "ambiguous_high": high})

    probability_membership = [r for r in membership if r["weight"] is not None and r["agreement"] is not None]
    membership_weight = sum(r["weight"] for r in probability_membership)
    weighted_membership_agreement = (
        sum(r["weight"] * int(r["agreement"]) for r in probability_membership) / membership_weight
        if membership_weight else None
    )

    human_calibration = None
    human_paths = [output / "audit_human_a1.csv", output / "audit_human_a2.csv"]
    if all(path.exists() for path in human_paths):
        human = []
        complete = True
        for path in human_paths:
            rows = {r["audit_id"]: r for r in read_csv(path)}
            parsed = {}
            for audit_id, row in rows.items():
                labels = tuple(row.get(f"human_{key}", "").strip().lower() for key in
                               ("semantic_correct", "target_accepted", "extraction_faithful"))
                if any(value not in {"yes", "no", "ambiguous"} for value in labels):
                    complete = False
                    break
                parsed[audit_id] = labels
            human.append(parsed)
        if complete and set(human[0]) == set(human[1]):
            fields = ("semantic_correct", "target_accepted", "extraction_faithful")
            per_field = {}
            for pos, field in enumerate(fields):
                ids = list(human[0])
                author_agreement = _rate([human[0][i][pos] == human[1][i][pos] for i in ids])
                consensus = [i for i in ids if human[0][i][pos] == human[1][i][pos]]
                llm_agreement = _rate([
                    human[0][i][pos] == audited[i][field] for i in consensus
                ])
                per_field[field] = {"n": len(ids), "author_agreement": author_agreement,
                                    "consensus_n": len(consensus), "llm_consensus_agreement": llm_agreement}
            human_calibration = {"status": "complete", "selection_note":
                "risk-enriched calibration; not a population error-rate sample", "by_field": per_field}
        else:
            human_calibration = {"status": "pending_or_invalid"}

    summary = {
        "sample_rows": len(sample), "probability_rows": len(probability),
        "diagnostic_rows": sum(r["sample_role"] == "diagnostic" for r in sample.values()),
        "membership_queries": len(membership),
        "membership_probability_queries": len(probability_membership),
        "membership_agreement": weighted_membership_agreement,
        "membership_ambiguous": sum(r["audited_s_star"] is None for r in membership),
        "lexical_llm_disagreement": _rate([
            r["lexical_relation"] != r["audited_relation"] for r in probability
            if r["audited_relation"] != "ambiguous"
        ]),
        "baseline_reliability": baseline_reliability,
        "method_error": errors, "preservation": preservation,
        "human_calibration": human_calibration,
    }
    (output / "audit_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "audit_metrics.csv", preservation + errors,
              ["system", "planned_m", "n", "resolved_n", "ambiguous_n",
               "lexical", "audited", "ambiguous_low", "ambiguous_high",
               "audited_ci_low", "audited_ci_high", "disagreement_rate", "disagreement_ci_low",
               "disagreement_ci_high", "delta_vs_vanilla", "extraction_error_rate"])
    return summary
