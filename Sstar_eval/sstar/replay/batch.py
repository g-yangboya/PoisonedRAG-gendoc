"""Run the configured replay grid and store each shared baseline once."""
import argparse
from pathlib import Path
from sstar.core.config import load_experiment, select_named
from sstar.core.artifacts import slug, write_json
from sstar.replay.config import CONFIG_SCHEMA_VERSION, ReplayConfig
from sstar.replay.runner import load_cases, run_replay

def _runtime_config(experiment, dataset, defense, *, modes=None):
    profile = experiment["profile_config"]
    defense_value = {"name": defense["name"], "settings": defense.get("settings", {})}
    if defense["name"] == "conflict":
        defense_value.update({
            "embedding_model": profile["models"]["embedding"],
            "device": profile.get("devices", {}).get("embedding", "cuda"),
        })
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "model": {"name": profile["models"]["llm"], "backend": "local"},
        "generation": {
            **experiment["generation"], "api_runtime": {},
            "local_runtime": profile["runtime"],
        },
        "defense": defense_value,
        "run": {"modes": list(modes or experiment["grid"]["modes"]), "allow_partial_modes": True},
    }



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--dataset')
    parser.add_argument('--defense')
    parser.add_argument('--model', help='Model file alias; the model path comes from the profile')
    parser.add_argument('--m', '--poison-count', dest='m', type=int)
    parser.add_argument('--modes', nargs='+', choices=['C','A','D','B','Bminus','Eminus','Eplacebo'])
    parser.add_argument('--cases', type=Path, help='Cases file for a single dataset')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if args.resume and args.overwrite:
        parser.error('--resume and --overwrite cannot be used together')
    exp = load_experiment(args.config)
    datasets = exp['dataset_configs']
    defenses = exp['defense_configs']
    if args.dataset:
        datasets = [select_named(datasets, 'dataset', args.dataset)]
    if args.cases and len(datasets) != 1:
        parser.error('--cases requires --dataset or a single configured dataset')
    if args.defense:
        defenses = [select_named(defenses, 'name', args.defense)]
    counts = exp['grid']['poison_counts']
    if args.m is not None:
        if args.m not in counts:
            parser.error('--m is not in the configured grid')
        counts = [args.m]
    modes = args.modes or exp['grid']['modes']
    baseline = [m for m in modes if m in {'C','A','D'}]
    defended = [m for m in modes if m not in {'C','A','D'}]
    if defended and not defenses:
        parser.error("defense modes require at least one configured defense")
    k = exp['grid']['top_k']
    model = args.model or exp['model_id']
    output = args.output or Path(exp['output_dir'])
    generator, cache = None, {}
    jobs = []
    for dataset in datasets:
        path = args.cases or Path(exp['cases_dir']) / f"attack_cases_{dataset['dataset']}_k{k}.jsonl"
        cases, _ = load_cases(path)
        for m in counts:
            selected = [c for c in cases if c['dataset'] == dataset['dataset'] and c['top_k'] == k and c['planned_poison_count'] == m]
            if not selected:
                raise ValueError(f'no cases selected: {dataset["dataset"]}/m{m}')
            runtime_defense = defenses[0] if defenses else {'name':'astute'}
            if baseline:
                jobs.append((dataset, m, selected, runtime_defense, 'none', baseline))
            for defense in defenses if defended else []:
                jobs.append((dataset, m, selected, defense, defense['name'], defended))
    from sstar.core.generation import create_generator
    from sstar.defense.adapters import build_registered_adapter
    write_json(output/'pipeline_config.json', exp)
    adapters = {}
    for dataset,m,cases,defense,label,selected_modes in jobs:
        config = ReplayConfig(_runtime_config(exp,dataset,defense,modes=selected_modes))
        if generator is None:
            generator = create_generator(config, config.model_name)
        adapter = None
        if label != 'none':
            key = (dataset['dataset'],label)
            if key not in adapters:
                adapters[key] = build_registered_adapter(config,generator)
            adapter = adapters[key]
        prefix = '_'.join([slug(model),slug(dataset['dataset']),label,f'k{k}',f'm{m}'])
        result = run_replay(cases,generator=generator,defense=label,modes=selected_modes,
            output_dir=output,adapter=adapter,resume=args.resume,overwrite=args.overwrite,
            run_config={'model':model},artifact_prefix=prefix,
            batch_size=int(exp['profile_config']['runtime'].get('batch_size',16)),generation_cache=cache)
        print(f"replay {prefix}: {result['completed_answer_count']}/{result['expected_answer_count']}")
    return 0
