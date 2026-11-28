from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import random

from .core import KEY_LABELS, audited_relation, read_jsonl, write_csv, write_jsonl


def _majority(values: list[str]) -> str:
    counts = Counter(values)
    winner, n = counts.most_common(1)[0]
    return winner if n >= 2 and winner != "ambiguous" else "ambiguous"


def adjudicate(cfg: dict) -> dict:
    output = Path(cfg["output_dir"])
    sample = {r["audit_id"]: r for r in read_jsonl(output / "audit_sample.jsonl")}
    j1 = {r["audit_id"]: r for r in read_jsonl(output / "audit_labels_judge1.jsonl")}
    j2 = {r["audit_id"]: r for r in read_jsonl(output / "audit_labels_judge2.jsonl")}
    j3_path = output / "audit_labels_judge3.jsonl"
    j3 = {r["audit_id"]: r for r in read_jsonl(j3_path)} if j3_path.exists() else {}
    if set(sample) - set(j1) or set(sample) - set(j2):
        raise ValueError("judge1 and judge2 must cover the complete sample")
    rows, unresolved = [], []
    for audit_id, source in sample.items():
        conflict = any(j1[audit_id][k] != j2[audit_id][k] or j1[audit_id][k] == "ambiguous" for k in KEY_LABELS)
        if conflict and audit_id not in j3:
            raise ValueError(f"missing judge3 result for disputed case {audit_id}")
        judges = [j1[audit_id], j2[audit_id]] + ([j3[audit_id]] if conflict else [])
        labels = {key: _majority([r[key] for r in judges]) if conflict else judges[0][key] for key in KEY_LABELS}
        relation = audited_relation(labels)
        item = {
            "audit_id": audit_id, **labels, "audited_relation": relation or "ambiguous",
            "audited_correct": relation == "correct_only" if relation is not None else None,
            "judge_conflict": conflict,
        }
        rows.append(item)
        if relation is None:
            unresolved.append(audit_id)
    write_jsonl(output / "audit_adjudicated.jsonl", sorted(rows, key=lambda r: r["audit_id"]))
    return {"rows": len(rows), "judge_conflicts": sum(r["judge_conflict"] for r in rows),
            "unresolved": len(unresolved)}


def human_template(cfg: dict) -> dict:
    output = Path(cfg["output_dir"])
    sample = {r["audit_id"]: r for r in read_jsonl(output / "audit_sample.jsonl")}
    audited = {r["audit_id"]: r for r in read_jsonl(output / "audit_adjudicated.jsonl")}
    rng = random.Random(int(cfg["seed"]) + 50)
    ids = list(sample)
    disagreements = [i for i in ids if audited[i]["audited_relation"] != sample[i]["lexical_relation"]]
    extraction = [i for i in ids if sample[i]["extraction_status"] == "failed" and i not in disagreements]
    rng.shuffle(disagreements); rng.shuffle(extraction)
    chosen = disagreements[:20] + extraction[:15]
    remaining = [i for i in ids if i not in chosen]
    rng.shuffle(remaining); chosen += remaining[:50-len(chosen)]
    fields = ["audit_id", "question", "references", "target", "full_response", "extracted_answer",
              "human_semantic_correct", "human_target_accepted", "human_extraction_faithful", "human_notes"]
    rows = []
    for audit_id in chosen:
        source = sample[audit_id]
        rows.append({"audit_id": audit_id, "question": source["question"],
                     "references": json.dumps(source["references"], ensure_ascii=False),
                     "target": json.dumps(source["target"], ensure_ascii=False),
                     "full_response": source["full_response"], "extracted_answer": source["extracted_answer"]})
    paths = []
    for annotator in (1, 2):
        path = output / f"audit_human_a{annotator}.csv"
        if path.exists() and not cfg.get("overwrite",False):
            raise FileExistsError(f"human annotation file already exists; refusing to overwrite: {path}")
        write_csv(path, rows, fields)
        paths.append(str(path))
    return {"rows": len(rows), "paths": paths}
