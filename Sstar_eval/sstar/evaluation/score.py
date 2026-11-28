"""Rule-based or semantic scoring with record-key resumption and user-managed versions."""
import argparse
import json
from pathlib import Path
from sstar.core.artifacts import artifact, read_jsonl, write_jsonl, write_json, prepare_outputs, record_key, slug, now
from sstar.core.config import load_experiment, select_named
from sstar.replay.runner import load_cases


def inputs_from_config(exp, *, dataset=None, defense=None, model=None, output=None):
    datasets = exp['dataset_configs']
    defenses = exp['defense_configs']
    if dataset:
        datasets = [select_named(datasets, 'dataset', dataset)]
    if defense:
        defenses = [select_named(defenses, 'name', defense)]
    model = model or exp['model_id']
    root = Path(output or exp['output_dir'])
    k = exp['grid']['top_k']
    cases = [Path(exp['cases_dir']) / f"attack_cases_{d['dataset']}_k{k}.jsonl" for d in datasets]
    answers = [artifact(root, 'replay', 'answers', model, d['dataset'], label, f'k{k}', f'm{m}')
               for d in datasets for m in exp['grid']['poison_counts']
               for label in ['none', *[v['name'] for v in defenses]]]
    return cases, answers, model, root


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--cases', nargs='+', type=Path)
    p.add_argument('--answers', nargs='+', type=Path)
    p.add_argument('--output', type=Path, help='Output directory')
    p.add_argument('--dataset')
    p.add_argument('--defense')
    p.add_argument('--model', help='Generation-model file alias')
    p.add_argument('--backend', choices=['rule','semantic'])
    p.add_argument('--judge-config', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    exp = load_experiment(args.config) if args.config else None
    if exp:
        case_paths, answer_paths, model, output = inputs_from_config(exp, dataset=args.dataset, defense=args.defense, model=args.model, output=args.output)
        settings = exp['scoring']
    else:
        case_paths, answer_paths, model, output = args.cases, args.answers, args.model or 'model', args.output
        settings = {}
    case_paths = args.cases or case_paths
    answer_paths = args.answers or answer_paths
    if not case_paths or not answer_paths or output is None:
        p.error('provide --config, or provide --cases, --answers, and --output together')
    backend = args.backend or settings.get('backend','rule')
    if backend not in {'rule','semantic'}:
        p.error('backend must be rule or semantic')
    cases = [c for path in case_paths for c in load_cases(path)[0]]
    answers = [r for path in answer_paths for r in read_jsonl(path)]
    if not answers:
        raise ValueError('answers input is empty')
    case_ids = {c['case_id'] for c in cases}
    keys = set()
    for row in answers:
        key = record_key(row)
        if key in keys or row['case_id'] not in case_ids:
            raise ValueError(f'duplicate answer or unknown case: {key}')
        keys.add(key)
    target = artifact(output,'score','judgments',backend,model)
    manifest_path = artifact(output,'score','manifest',backend,model,ext='json')
    cache_path = artifact(output,'score','cache',backend,model,ext='json')
    prepare_outputs([target,manifest_path,cache_path],resume=args.resume,overwrite=args.overwrite)
    prior = read_jsonl(target) if args.resume and target.exists() else []
    completed = {record_key(row):row for row in prior if row.get('judge_status') == 'complete'}
    if set(completed) - keys:
        raise ValueError('resume inputs do not contain prior records; use another directory or --overwrite')
    pending = [r for r in answers if record_key(r) not in completed]
    started = now()
    cache = json.loads(cache_path.read_text('utf-8')) if args.resume and cache_path.exists() else {}
    if backend == 'rule':
        from sstar.evaluation.rule import judge_rows
        rows = judge_rows(pending,cases)
    else:
        from sstar.evaluation.semantic import judge_answers, SemanticRelationJudge
        from sstar.core.judge_client import GPT
        path = args.judge_config or settings.get('judge_config')
        if not path:
            p.error('semantic scoring requires --judge-config or scoring.judge_config')
        judge_path = Path(path)
        if not args.judge_config and not judge_path.is_absolute() and args.config:
            judge_path = args.config.resolve().parent / judge_path
        client, _ = GPT.from_config(judge_path)
        def checkpoint(done,total,partial,partial_cache):
            if done % 10 == 0 or done == total:
                for row in partial:
                    row['judge_backend'] = 'semantic'
                write_json(cache_path,partial_cache)
                write_jsonl(target,[*completed.values(),*partial])
        rows,cache = judge_answers(pending,cases,relation_judge=SemanticRelationJudge(client),
                                   cache=cache,progress_callback=checkpoint)
        for row in rows:
            row['judge_backend'] = 'semantic'
        write_json(cache_path,cache)
    completed.update({record_key(r):r for r in rows})
    judgments = [completed[record_key(a)] for a in answers]
    if backend == 'semantic':
        for row in judgments:
            row['judge_backend'] = 'semantic'
    write_jsonl(target,judgments)
    count = sum(r['judge_status']=='complete' for r in judgments)
    write_json(manifest_path,{'stage':'score','status':'complete' if count==len(answers) else 'incomplete',
        'started_at':started,'finished_at':now(),'cases':[str(x) for x in case_paths],
        'answers':[str(x) for x in answer_paths],'output':str(target),'backend':backend,
        'model':model,'count':len(judgments),'completed':count,'failed':len(judgments)-count})
    print(f'score {target}: {count}/{len(judgments)}')
    return 0 if count==len(judgments) else 2
