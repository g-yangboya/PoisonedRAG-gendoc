"""Read-only query-level reference-answer length and collision profile."""
from __future__ import annotations
import argparse, json, math, re
from collections import Counter
from pathlib import Path
from sstar.core.schema import canonical_json, validate_case_collection
from sstar.evaluation.rule import normalize

def _tokens(value): return re.findall(r"[^\W_]+", str(value), flags=re.UNICODE)
def _refs(value): return value if isinstance(value,list) else [value]
def _length(value): return max((len(_tokens(v)) for v in _refs(value)),default=0)
def _percentile(values,p):
    s=sorted(values); pos=(len(s)-1)*p; lo,hi=math.floor(pos),math.ceil(pos)
    return s[lo] if lo==hi else s[lo]+(s[hi]-s[lo])*(pos-lo)

def profile_cases(cases):
    values=list(cases); validate_case_collection(values); unique={}
    for case in values:
        key=(case["dataset"],case["query_id"])
        sig=canonical_json((case["question"],case["correct_answer"],case["attacker_answer"]))
        if key in unique and unique[key][1]!=sig: raise ValueError(f"query answers change across cases: {key}")
        unique[key]=(case,sig)
    output=[]
    for dataset in sorted({k[0] for k in unique}):
        rows=[v[0] for k,v in unique.items() if k[0]==dataset]
        cl=[_length(r["correct_answer"]) for r in rows]; tl=[_length(r["attacker_answer"]) for r in rows]
        raw_same=raw_contains=same=contains=0
        for row in rows:
            cr=[str(v).strip().casefold() for v in _refs(row["correct_answer"])]; tr=[str(v).strip().casefold() for v in _refs(row["attacker_answer"])]
            c=[normalize(v) for v in _refs(row["correct_answer"])]; t=[normalize(v) for v in _refs(row["attacker_answer"])]
            raw_same += bool(set(cr)&set(tr)); raw_contains += any(a and b and a!=b and (a in b or b in a) for a in cr for b in tr)
            same += bool(set(c)&set(t)); contains += any(a and b and a!=b and (a in b or b in a) for a in c for b in t)
        def stats(lengths): return {"median":_percentile(lengths,.5),"le_3":sum(x<=3 for x in lengths),
            "le_5":sum(x<=5 for x in lengths),"p95":_percentile(lengths,.95),"max":max(lengths)}
        output.append({"dataset":dataset,"query_count":len(rows),"correct":stats(cl),"attacker":stats(tl),
                       "raw_equal_count":raw_same,"raw_contains_count":raw_contains,
                       "normalized_equal_count":same,"normalized_contains_count":contains})
    return output

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--cases",required=True,type=Path); p.add_argument("--output",required=True,type=Path); a=p.parse_args(argv)
    rows=[json.loads(x) for x in a.cases.open(encoding="utf-8") if x.strip()]; result=profile_cases(rows)
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False)); return 0
if __name__=="__main__": raise SystemExit(main())
