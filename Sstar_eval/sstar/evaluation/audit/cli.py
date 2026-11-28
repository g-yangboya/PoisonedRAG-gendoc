"""Audit command dispatcher; config paths resolve relative to the config file."""
import argparse
import json
from pathlib import Path
from .core import resolve_config


def main(argv=None):
    argv=list(argv) if argv is not None else __import__('sys').argv[1:]
    if argv and argv[0]=='human':
        from .human import main as human
        return human(argv[1:])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','judge','adjudicate','human-template','report'])
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--slot',choices=['judge1','judge2','judge3'])
    p.add_argument('--limit',type=int)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--restart',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    args=p.parse_args(argv)
    cfg=resolve_config(args.config)
    cfg['overwrite']=args.overwrite
    output=Path(cfg['output_dir'])
    output.mkdir(parents=True,exist_ok=True)
    if args.command=='prepare':
        from sstar.core.artifacts import prepare_outputs
        prepare_outputs([output/'audit_sample.jsonl',output/'audit_sample_summary.json'],overwrite=args.overwrite)
        from .prepare import prepare
        result=prepare(cfg)
    elif args.command=='judge':
        if not args.slot:
            p.error('judge requires --slot')
        from .judging import run_judge
        result=run_judge(cfg,args.slot,limit=args.limit,restart=args.restart,workers=args.workers)
    elif args.command=='adjudicate':
        from .adjudication import adjudicate
        result=adjudicate(cfg)
    elif args.command=='human-template':
        from .adjudication import human_template
        result=human_template(cfg)
    else:
        from .report import report
        result=report(cfg)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0
