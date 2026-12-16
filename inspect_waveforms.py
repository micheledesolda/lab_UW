"""Inspect ultrasound acquisitions using a JSON control file."""

from __future__ import annotations

import argparse
import traceback
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from lab_uw.configuration.inspection import (
    InspectionConfig,
    read_inspection_config,
)

if TYPE_CHECKING:
    from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
    from lab_uw.visualization.ultrasonic import UltrasonicPlotter


@contextmanager
def _channel_errors(path: Path, failures: list[Path]) -> Generator[None, None, None]:
    try:
        yield
    except Exception:
        failures.append(path)
        traceback.print_exc()


def inspect_waveforms(config: InspectionConfig) -> int:
    """Open each acquisition once and isolate failures by file and channel."""
    from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
    from lab_uw.visualization.ultrasonic import inspection_plotter

    if not config.products:
        print("No image categories selected; nothing to process.")
        return 0
    roots = config.output_roots
    failures: list[Path] = []
    for path in config.files:
        print(f"PROCESSING UW DATA IN {path}:", flush=True)
        channels = []
        with _channel_errors(path, failures):
            acquisition = UltrasonicDataHandler.open(path)
            channels = acquisition.select_channels(config.channels)
        for channel in channels:
            with (
                _channel_errors(path, failures),
                inspection_plotter(
                    roots[path],
                    config.output,
                    config.plot_settings(path, channel.name),
                    config.direct_arrival.for_channel(channel.name),
                ) as plotter,
            ):
                inspect_channel(channel, config, plotter)
        acquisition = channels = channel = None
    return len(failures)


def inspect_channel(
    channel: UltrasonicDataHandler, config: InspectionConfig, plotter: UltrasonicPlotter
) -> None:
    """Filter full traces before selecting direct arrivals in microseconds."""
    with channel.select_waveforms(config.selection.records) as raw:
        config = config.for_record_count(len(raw.waveform_data))
        plotter.products = config.products
        if not config.products:
            print("No applicable products for the selected records.")
            return
        examples = raw.example_records(config.selection.examples)
        records = None if config.requires_all_waveforms else examples
        settings = config.filter.for_channel(channel.name)
        filtered = raw.filtered(settings, records=records)
        plotter.filter_settings = settings
        plotter.plot_waveforms(raw, filtered, examples)

        if config.requires_direct_arrival:
            arrival = config.direct_arrival.for_channel(channel.name)
            direct_raw = raw.window(arrival)
            direct_filtered = filtered.window(arrival)

            if config.requires_raw_spectrum:
                direct_raw.compute_spectrum(config.spectrum, records=examples)
            if config.requires_filtered_spectrum:
                records = None if config.requires_all_spectra else examples
                direct_filtered.compute_spectrum(config.spectrum, records=records)

            plotter.plot_direct_arrival(direct_raw, direct_filtered, examples)
            plotter.plot_spectra(direct_raw, direct_filtered, examples)
            plotter.plot_amplitude_maps(direct_filtered)
            plotter.plot_spectral_maps(direct_filtered)
            plotter.plot_differences(direct_filtered)

        if config.picking.enabled:
            picks = plotter.pick_arrivals(filtered, int(examples[0]))
            if picks is not None:
                picks.save(config.output)


def main(argv: list[str] | None = None) -> int:
    """Run the waveform inspection CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Override the image directory.")
    parser.add_argument(
        "--pick", action="store_true", help="Pick on the first example."
    )
    args = parser.parse_args(argv)
    try:
        config = read_inspection_config(args.config, output=args.output, pick=args.pick)
        if config.products or config.picking.enabled:
            from lab_uw.visualization.interactive import configure_backend

            configure_backend(config.picking.enabled)
        failures = inspect_waveforms(config)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
    if failures:
        print(f"Processing completed with {failures} failed file(s)/channel(s).")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
