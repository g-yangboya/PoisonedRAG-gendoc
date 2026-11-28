"""Command dispatcher with lazy imports to keep help independent of GPU dependencies."""
import argparse
import importlib


COMMANDS = {
    "attack": {
        "prepare": ("sstar.attack.prepare", "Prepare frozen evaluation cases"),
        "build": ("sstar.attack.cases", "Build cases from scored candidates"),
    },
    "replay": {"run": ("sstar.replay.batch", "Run the configured replay grid")},
    "evaluation": {
        "score": ("sstar.evaluation.score", "Score replay answers"),
        "audit": ("sstar.evaluation.audit.cli", "Sample, judge, and adjudicate answers"),
        "risk": ("sstar.evaluation.risk", "Inspect reference-answer risks"),
    },
    "analysis": {"run": ("sstar.analysis.run", "Summarize ACC and ASR")},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="S* RAG evaluation pipeline")
    subs = parser.add_subparsers(dest='command', required=True)
    for name, actions in COMMANDS.items():
        group = subs.add_parser(name)
        choices = group.add_subparsers(dest='action', required=True)
        for action, (_, description) in actions.items():
            choices.add_parser(action, help=description, add_help=False)
    subs.add_parser("pipeline", help="Run the configured stages", add_help=False)
    args, rest = parser.parse_known_args(argv)
    if args.command == 'pipeline':
        from sstar.pipeline import main as run
        return run(rest)
    module, _ = COMMANDS[args.command][args.action]
    return importlib.import_module(module).main(rest)
