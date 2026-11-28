"""Run pipeline stages in order without automatic version management."""
import argparse
from pathlib import Path
from sstar.core.artifacts import write_json, now
from sstar.core.config import load_experiment


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--dataset')
    p.add_argument('--defense')
    p.add_argument('--output', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    if args.resume and args.overwrite:
        p.error('--resume and --overwrite cannot be used together')
    from sstar.attack.prepare import main as prepare
    common = ['--config',str(args.config)]
    if args.dataset:
        common += ['--dataset',args.dataset]
    from sstar.replay.batch import main as replay
    from sstar.evaluation.score import main as score
    from sstar.analysis.run import main as analyze
    exp = load_experiment(args.config)
    output = args.output or Path(exp['output_dir'])
    manifest = {'stage':'pipeline','status':'running','started_at':now(),'config':str(args.config),'output':str(output)}
    write_json(output/'pipeline_manifest.json',manifest)
    flags = (['--resume'] if args.resume else []) + (['--overwrite'] if args.overwrite else [])
    selection = ['--defense',args.defense] if args.defense else []
    try:
        prepare(common+flags)
        replay(common+selection+['--output',str(output)]+flags)
        status=score(common+selection+['--output',str(output)]+flags)
        if status:
            raise RuntimeError("Scoring is incomplete; inspect the score manifest before resuming")
        analyze(common+selection+['--output',str(output)]+(['--overwrite'] if args.overwrite or args.resume else []))
        manifest['status'] = 'complete'
    except Exception as exc:
        manifest.update(status='failed',error=str(exc))
        raise
    finally:
        manifest['finished_at'] = now()
        write_json(output/'pipeline_manifest.json',manifest)
    return 0
