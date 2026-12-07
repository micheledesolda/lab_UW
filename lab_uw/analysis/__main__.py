"""Command line entry point for analysis of saved DDS results."""

import argparse
from importlib import import_module
import sys


COMMANDS = {
    "export": "Export a compact, non-resumable analysis copy",
    "waveforms": "Compare saved observed and synthetic waveforms",
    "profiles": "Render profiles and their differences over time",
    "pca": "Analyze the joint velocity and damping profiles",
    "mechanics": "Analyze integral operators and stress evolution",
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab_uw.analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, description in COMMANDS.items():
        subparsers.add_parser(name, help=description, add_help=False)
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in COMMANDS:
        return parser.parse_args(args)
    command, *options = args
    module = import_module(f".{command}", __package__)
    try:
        return module.main(options)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"ERRORE: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
