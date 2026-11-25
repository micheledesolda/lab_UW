"""Run the elastic-layer benchmark or regenerate its saved figures."""

import argparse
import json
from pathlib import Path

import numpy as np

from lab_uw.validation.elastic.benchmark import run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument("--render", type=Path, metavar="CASE_DIRECTORY")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.render is not None:
        from lab_uw.validation.elastic.render import render_case

        render_case(args.render)
        return
    if args.output_root is None:
        parser.error("--config requires --output-root")
    config = json.loads(args.config.read_text())
    for polarization in config["cases"]:
        report, arrays = run_case(config, polarization)
        directory = args.output_root / polarization
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "traces.npz", **arrays)
        (directory / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        norm = report["metrics"]["waveform_relative_l2_norm"]
        print(f"{polarization.upper()}: relative L2 norm={norm:.6g}; "
              f"{report['nodes']} nodes, {report['time_steps']} steps; "
              f"report: {directory / 'report.json'}")


if __name__ == "__main__":
    main()
