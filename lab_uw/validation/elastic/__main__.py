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
    mode.add_argument("--campaign", type=Path)
    mode.add_argument("--ramps", type=Path)
    mode.add_argument("--operational", type=Path)
    mode.add_argument("--ramp-sampling", type=Path, metavar="S10938_ARCHIVE")
    mode.add_argument("--face-diagnostic", type=Path, metavar="SAMPLING_ARCHIVE")
    mode.add_argument("--reference-grid", type=Path, metavar="SAMPLING_ARCHIVE")
    parser.add_argument("--archive-manifest", type=Path)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--grid-plan-only", action="store_true")
    schedule.add_argument("--grid-replay-32", action="store_true")
    parser.add_argument("--grid-input-map", type=Path)
    mode.add_argument("--render-campaign", type=Path, metavar="RESULT_ROOT")
    mode.add_argument("--render", type=Path, metavar="CASE_DIRECTORY")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.reference_grid is None and (
        args.grid_plan_only or args.grid_replay_32 or args.grid_input_map
    ):
        parser.error(
            "--grid-plan-only, --grid-replay-32 and --grid-input-map "
            "require --reference-grid"
        )
    if args.render is not None:
        from lab_uw.validation.elastic.render import render_case

        render_case(args.render)
        return
    if args.render_campaign is not None:
        from lab_uw.validation.elastic.render import render_campaign

        render_campaign(args.render_campaign)
        return
    if args.output_root is None:
        parser.error("Numerical runs require --output-root")
    if args.reference_grid is not None:
        from lab_uw.validation.elastic.reference_grid import run_reference_grid

        if args.archive_manifest is None:
            parser.error("--reference-grid requires --archive-manifest")
        run_reference_grid(
            args.reference_grid, args.archive_manifest, args.output_root,
            plan_only=args.grid_plan_only, replay=args.grid_replay_32,
            input_map=args.grid_input_map,
        )
        return
    if args.face_diagnostic is not None:
        from lab_uw.validation.elastic.face_diagnostic import run_face_diagnostic

        if args.archive_manifest is None:
            parser.error("--face-diagnostic requires --archive-manifest")
        summary = run_face_diagnostic(
            args.face_diagnostic, args.archive_manifest, args.output_root,
        )
        print(f"S10938 face diagnostic: {len(summary['levels'])} levels")
        return
    if args.ramp_sampling is not None:
        from lab_uw.validation.elastic.ramp_sampling import run_sampling

        if args.archive_manifest is None:
            parser.error("--ramp-sampling requires --archive-manifest")
        summary = run_sampling(
            args.ramp_sampling, args.archive_manifest, args.output_root,
        )
        print(f"S10938 ramp sampling: {len(summary['levels'])} paired levels")
        return
    if args.operational is not None:
        from lab_uw.validation.elastic.operational import run_operational

        summary = run_operational(args.operational, args.output_root)
        nominal = summary["nominal_operational_grid"]
        print(f"Record {summary['provenance']['record']}: "
              f"{nominal['nodes']} nodes, dx={nominal['dx_cm']:.8g} cm")
        return
    if args.ramps is not None:
        from lab_uw.validation.elastic.ramps import run_ramps

        summary = run_ramps(args.ramps, args.output_root)
        for group in summary["groups"]:
            print(f"{group['name']}: {len(group['levels'])} levels")
        return
    if args.campaign is not None:
        from lab_uw.validation.elastic.convergence import run_campaign

        summary = run_campaign(args.campaign, args.output_root)
        for group in summary["groups"]:
            print(f"{group['name']}: {len(group['levels'])} levels, "
                  f"{group['kind']}")
        return
    config = json.loads(args.config.read_text())
    if config["interfaces"] != "sharp":
        parser.error("Use --ramps to run a ramp campaign")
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
