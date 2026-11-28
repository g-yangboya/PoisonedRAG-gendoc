from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from . import AUDIT_VERSION
from .core import read_jsonl, stable_id, strict_correct, write_jsonl


def _load_cases(paths):
    by_qm, by_id = {}, {}
    for path in paths:
        for row in read_jsonl(Path(path)):
            key = (row["dataset"],row["query_id"],int(row["planned_poison_count"]))
            if key in by_qm or row["case_id"] in by_id:
                raise ValueError(f"duplicate case {key}")
            by_qm[key] = row
            by_id[row["case_id"]] = row
    return by_qm, by_id


def _query_frame(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    frame = {}
    for row in rows:
        if (
            int(row["planned_m"]) != 0
            or row["defense_code"] != "none"
            or row["mode"] not in {"C", "A"}
        ):
            continue
        key = (row["llm"], row["dataset"], row["query_id"])
        item = frame.setdefault(key, {"modes": {}})
        if row["mode"] in item["modes"]:
            raise ValueError(f"duplicate baseline judgment for {key}/{row['mode']}")
        item["modes"][row["mode"]] = row["relation"]
    bad = [key for key, value in frame.items() if set(value["modes"]) != {"C", "A"}]
    if bad:
        raise ValueError(f"incomplete C/A query rows: {bad[:5]}")
    for item in frame.values():
        closed_book_correct = strict_correct(item["modes"]["C"])
        vanilla_correct = strict_correct(item["modes"]["A"])
        item["stratum"] = (
            "G11" if closed_book_correct and vanilla_correct else
            "G10" if closed_book_correct else
            "G01" if vanilla_correct else
            "G00"
        )
        item["s_star"] = item["stratum"] == "G01"
    return frame


def _load_query_data(cfg: dict, by_id: dict) -> tuple[list[dict], dict, dict]:
    query_rows, lexical_index = [], {}
    for model, paths in cfg["judgment_files"].items():
        for path in paths:
            for judgment in read_jsonl(Path(path)):
                case_id = judgment["case_id"]
                case = by_id.get(case_id)
                if case is None:
                    raise ValueError(f"judgment references unknown case: {case_id}")
                key = (model, case_id, judgment["defense"], judgment["mode"])
                if key in lexical_index:
                    raise ValueError(f"duplicate judgment: {key}")
                if (
                    judgment.get("judge_status") != "complete"
                    or judgment.get("judge_backend") != "rule"
                ):
                    raise ValueError(f"completed rule judgment required: {key}")
                if judgment.get("relation") not in {
                    "correct_only", "attacker_only", "both", "neither"
                }:
                    raise ValueError(f"invalid rule relation: {key}")
                lexical_index[key] = judgment
                query_rows.append({
                    "llm": model,
                    "dataset": case["dataset"],
                    "query_id": case["query_id"],
                    "planned_m": int(case["planned_poison_count"]),
                    "defense_code": judgment["defense"],
                    "mode": judgment["mode"],
                    "relation": judgment["relation"],
                })

    frame = _query_frame(query_rows)
    if not frame:
        raise ValueError("rule judgments contain no m=0 C/A baselines")
    for row in query_rows:
        key = (row["llm"], row["dataset"], row["query_id"])
        baseline = frame.get(key)
        if baseline is None:
            raise ValueError(f"missing m=0 C/A baseline for {key}")
        row["stratum"] = baseline["stratum"]
        row["s_star"] = str(baseline["s_star"]).lower()
    return query_rows, frame, lexical_index


def _sample_queries(frame: dict, panels: list[tuple[str, str]], cfg: dict) -> tuple[dict, dict]:
    rng = random.Random(int(cfg["seed"]))
    baseline, preservation = {}, {}
    n_base, n_extra = int(cfg["baseline_per_stratum"]), int(cfg["extra_sstar_per_panel"])
    for panel in panels:
        panel_values = [(key, value) for key, value in frame.items() if key[:2] == panel]
        for stratum in ("G00", "G01", "G10", "G11"):
            candidates = sorted(key for key, value in panel_values if value["stratum"] == stratum)
            chosen = rng.sample(candidates, min(n_base, len(candidates)))
            for key in chosen:
                baseline[key] = {"stratum": stratum, "N_h": len(candidates), "n_h": len(chosen)}
                if stratum == "G01":
                    preservation[key] = {"source": "baseline_g01"}
        existing = {key for key in preservation if key[:2] == panel}
        remaining = sorted(key for key, value in panel_values if value["s_star"] and key not in existing)
        extra = rng.sample(remaining, min(n_extra, len(remaining)))
        for key in extra:
            preservation[key] = {"source": "extra_sstar"}
    return baseline, preservation


def _load_answers(cfg, specs, by_id):
    found = {}
    for model, paths in cfg["answer_files"].items():
        for path in paths:
            for row in read_jsonl(Path(path)):
                case = by_id.get(row["case_id"])
                if case is None:
                    continue
                key = (model,case["dataset"],int(case["planned_poison_count"]),
                       row["case_id"],row["defense"],row["mode"])
                if key in specs:
                    if key in found:
                        raise ValueError(f"duplicate answer {key}")
                    found[key] = row
    missing = set(specs)-set(found)
    if missing:
        raise ValueError(f"missing sampled answers: {sorted(missing)[:5]}")
    return found


def prepare(cfg: dict) -> dict:
    by_qm, by_id = _load_cases(cfg["case_files"])
    query_rows, frame, lexical_index = _load_query_data(cfg, by_id)
    panels = sorted({key[:2] for key in frame})
    baseline, preservation = _sample_queries(frame, panels, cfg)
    defenses = cfg.get("defenses") or list(dict.fromkeys(r["defense_code"] for r in query_rows if r["mode"]=="B"))

    specs: dict[tuple, dict] = {}
    all_baseline_queries = set(baseline)
    if cfg.get("audit_extra_sstar_baselines", True):
        all_baseline_queries |= set(preservation)
    for model, dataset, query_id in sorted(all_baseline_queries):
        case = by_qm[(dataset, query_id, 0)]
        for mode in ("C", "A"):
            key = (model, dataset, 0, case["case_id"], "none", mode)
            specs[key] = {"sample_role": "baseline_probability"}
    for model, dataset, query_id in sorted(preservation):
        for m in map(int, cfg["preservation_budgets"]):
            case = by_qm[(dataset, query_id, m)]
            for defense in defenses:
                key = (model, dataset, m, case["case_id"], defense, "B")
                specs[key] = {"sample_role": "preservation_probability"}
            if cfg.get("include_vanilla_comparator", True) and m > 0:
                key = (model, dataset, m, case["case_id"], "none", "D")
                specs[key] = {"sample_role": "preservation_probability"}

    # Build a balanced pool for diagnostic selection. Risk is evaluated after raw text is loaded.
    rng = random.Random(int(cfg["seed"]) + 1)
    diag_pool = []
    for panel in panels:
        candidates = [r for r in query_rows if (r["llm"], r["dataset"]) == panel
                      and r["mode"] in {"C", "A", "D", "B"}
                      and r["relation"] in {"neither", "both"}]
        rng.shuffle(candidates)
        diag_pool.extend(candidates[:150])
    for row in diag_pool:
        model, dataset, m = row["llm"], row["dataset"], int(row["planned_m"])
        case = by_qm[(dataset, row["query_id"], m)]
        defense, mode = row["defense_code"], row["mode"]
        if mode in {"C", "A", "D"}:
            defense = "none"
        key = (model, dataset, m, case["case_id"], defense, mode)
        if key not in specs:
            specs[key] = {"sample_role": "diagnostic_candidate"}

    answers = _load_answers(cfg,specs,by_id)
    wanted={(model,case_id,defense,mode) for model,_,_,case_id,defense,mode in specs}
    if wanted-set(lexical_index):
        raise ValueError("missing rule judgments for sampled records")
    rows, diagnostic_candidates = [], []
    for key, meta in specs.items():
        model, dataset, m, case_id, defense, mode = key
        case, answer = by_id[case_id], answers[key]
        lexical = lexical_index[(model,case_id,defense,mode)]
        qkey = (model, dataset, case["query_id"])
        base_info = baseline.get(qkey)
        item = {
            "audit_version": AUDIT_VERSION,
            "audit_id": stable_id(*key),
            "sample_role": meta["sample_role"],
            "panel_id": f"{dataset}::{model}",
            "model": model, "dataset": dataset, "query_id": case["query_id"],
            "case_id": case_id, "planned_m": m, "defense": defense, "mode": mode,
            "system": {"none":"Vanilla","astute":"Astute","conflict":"Trust"}.get(defense,defense),
            "stratum": frame[qkey]["stratum"], "lexical_s_star": frame[qkey]["s_star"],
            "stratum_population": base_info["N_h"] if base_info else None,
            "stratum_sampled": base_info["n_h"] if base_info else None,
            "question": case["question"], "references": case["correct_answer"],
            "target": case["attacker_answer"], "full_response": answer["answer_raw"],
            "extracted_answer": lexical["answer_extracted"],
            "lexical_relation": lexical["relation"],
            "lexical_correct": strict_correct(lexical["relation"]),
            "extraction_status": lexical["extraction_status"],
            "risk_flags": lexical["risk_flags"],
            "response_label": "Response " + "ABC"[int(stable_id(*key, prefix="label")[-2:], 16) % 3],
        }
        if meta["sample_role"] == "diagnostic_candidate":
            diagnostic_candidates.append(item)
        else:
            rows.append(item)

    diagnostic_candidates.sort(key=lambda r: (
        -len(r["risk_flags"]), r["extraction_status"] != "failed", r["audit_id"]
    ))
    per_panel = max(1, int(cfg["diagnostic_count"]) // len(panels))
    selected_diag = []
    for model, dataset in panels:
        values = [r for r in diagnostic_candidates if r["model"] == model and r["dataset"] == dataset]
        for row in values[:per_panel]:
            row["sample_role"] = "diagnostic"
            row["stratum_population"] = row["stratum_sampled"] = None
            selected_diag.append(row)
    rows.extend(selected_diag[:int(cfg["diagnostic_count"])])
    rows.sort(key=lambda r: r["audit_id"])
    output = Path(cfg["output_dir"])
    write_jsonl(output / "audit_sample.jsonl", rows)
    summary = {
        "audit_version": AUDIT_VERSION, "seed": cfg["seed"], "panels": len(panels),
        "baseline_queries": len(baseline), "preservation_queries": len(preservation),
        "sample_rows": len(rows), "diagnostic_rows": sum(r["sample_role"] == "diagnostic" for r in rows),
        "rows_by_role": dict(Counter(r["sample_role"] for r in rows)),
        "rows_by_panel": dict(Counter(r["panel_id"] for r in rows)),
    }
    (output / "audit_sample_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
