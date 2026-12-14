"""Configure and inspect raw acquisitions without changing the DDS data path."""

import argparse
import gc
import json
import math
import os
import traceback
from functools import partial
from pathlib import Path

REQUIRED_OPTIONS = frozenset(
    """
    windows_us number_of_example_waveforms example_indices number_of_overlay_waveforms
    freq_min freq_max filter_order spectrum_max_mhz show_filter_response
    show_phase_spectrum spectral_remove_mean spectral_taper_fraction
    spectral_zero_padding_factor processing_memory_mb processing_block_rows
    cache_directory acquisition_time_unit
    """.split()
)
REQUIRED_GRAPHICS = frozenset(
    "map_max_columns map_max_rows format dpi additional_formats pdf_raster_dpi".split()
)
ROOT_FIELDS = frozenset(
    """data_root experiment files output_directory image_types options
    graphics channels""".split()
)


def _mapping(value, fields, label, *, allow_missing=False):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    missing = fields - value.keys() if not allow_missing else set()
    unknown = value.keys() - fields
    if missing or unknown:
        raise ValueError(
            f"{label}: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )
    return dict(value)


def _path(value, root, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty path")
    return (root / Path(value).expanduser()).resolve()


def _names(values, label, *, empty=False):
    if (
        not isinstance(values, list)
        or not (values or empty)
        or any(not isinstance(value, str) or not value.strip() for value in values)
    ):
        raise ValueError(f"{label} must be a list of non-empty strings")
    return values


def _positive_number(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _check_numeric_options(options, graphics):
    integers = (
        "number_of_example_waveforms",
        "number_of_overlay_waveforms",
        "filter_order",
        "spectral_zero_padding_factor",
        "processing_block_rows",
        "map_max_columns",
        "map_max_rows",
        "dpi",
        "pdf_raster_dpi",
    )
    for key in integers:
        value = (options | graphics)[key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("freq_min", "freq_max", "spectrum_max_mhz"):
        if options[key] is not None and not _positive_number(options[key]):
            raise ValueError(f"{key} must be positive or null")
    lower, upper = options["freq_min"], options["freq_max"]
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError("freq_min must be below freq_max")
    taper = options["spectral_taper_fraction"]
    if type(taper) not in (int, float) or not 0 <= taper <= 1:
        raise ValueError("spectral_taper_fraction must be between zero and one")
    if not _positive_number(options["processing_memory_mb"]):
        raise ValueError("processing_memory_mb must be positive")


def _check_signal_options(options):
    windows = options["windows_us"]
    if not isinstance(windows, dict) or not windows:
        raise ValueError("windows_us must map channels to bounds in µs")
    for channel, bounds in windows.items():
        if (
            channel.strip().lower() != channel
            or not channel
            or not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
            or bounds[0] >= bounds[1]
        ):
            raise ValueError(f"Invalid channel or bounds in windows_us: {channel!r}")
    for key in ("show_phase_spectrum", "show_filter_response", "spectral_remove_mean"):
        if type(options[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if options["acquisition_time_unit"] not in ("s", "ms", "us"):
        raise ValueError("acquisition_time_unit must be s, ms or us")
    indices = options["example_indices"]
    if indices is not None and (
        not isinstance(indices, list)
        or not indices
        or any(type(value) is not int or value < 0 for value in indices)
    ):
        raise ValueError(
            "example_indices must be null or a list of nonnegative integers"
        )


def _input_paths(document, base, output_override):
    from lab_uw.data_io.paths import ProjectPaths

    root = _path(document["data_root"], base, "data_root")
    paths = ProjectPaths(root)
    if ("files" in document) == ("experiment" in document):
        raise ValueError("Configure exactly one of files or experiment")
    if "experiment" in document:
        experiment = _mapping(
            document["experiment"],
            {"machine_name", "experiment_name", "data_type"},
            "experiment",
        )
        _names(list(experiment.values()), "experiment fields")
        machine, name = experiment["machine_name"], experiment["experiment_name"]
        files = paths.list_files(paths.data_dir(machine, name, experiment["data_type"]))
        output = paths.images_root(machine, name)
    else:
        files = [
            _path(value, root, "files entry")
            for value in _names(document["files"], "files")
        ]
        output = None
    if "output_directory" in document:
        output = _path(document["output_directory"], base, "output_directory")
    if output_override is not None:
        output = output_override.resolve()
    if output is None:
        raise ValueError("Explicit files require output_directory or --output")
    if not files or any(not path.is_file() for path in files):
        missing = [str(path) for path in files if not path.is_file()]
        raise ValueError(
            f"Missing inspection data: {', '.join(missing) or 'empty input'}"
        )
    return files, output


def _read_configuration(path):
    document = _mapping(
        json.loads(path.read_text(encoding="utf-8")),
        ROOT_FIELDS,
        "inspection configuration",
        allow_missing=True,
    )
    required = {"data_root", "image_types", "options", "graphics"}
    if not required <= document.keys():
        raise ValueError(
            f"Missing configuration fields: {sorted(required - document.keys())}"
        )
    options = _mapping(document["options"], REQUIRED_OPTIONS, "options")
    graphics = _mapping(document["graphics"], REQUIRED_GRAPHICS, "graphics")
    _check_numeric_options(options, graphics)
    _check_signal_options(options)
    _names(graphics["additional_formats"], "additional_formats", empty=True)
    _names([graphics["format"]], "format")
    _names(document["image_types"], "image_types", empty=True)
    if "channels" in document:
        document["channels"] = {
            channel.strip().lower()
            for channel in _names(document["channels"], "channels")
        }
    if options["cache_directory"] is not None:
        options["cache_directory"] = _path(
            options["cache_directory"], path.parent, "cache_directory"
        )
    document.update(options=options, graphics=graphics)
    return document


def _pick_example(products, _plotter, *, time_us, target):
    from lab_uw.visualization.interactive import InteractivePlotter

    waveform = products["example_filtered_full"][0]
    picks = InteractivePlotter().manual_pick_arrival_times(time_us, waveform)
    target.write_text(json.dumps({"arrival_times_us": picks}, indent=2) + "\n")


def _inspect_file(path, channels, pick_dir, process):
    from lab_uw.data_io.data_io import (
        MultiChannelUltrasonicDataHandler,
        UltrasonicDataHandler,
    )

    acquisition = UltrasonicDataHandler.open(path)
    if isinstance(acquisition, MultiChannelUltrasonicDataHandler):
        records = acquisition.channels
    else:
        records = {acquisition.metadata.get("channel_name", "channel"): acquisition}
    names = {name.strip().lower() for name in records}
    if channels is not None and not names.intersection(channels):
        raise ValueError(f"No requested channel in {path}; available {sorted(names)}")
    failures = 0
    for name in list(records):
        if channels is not None and name.strip().lower() not in channels:
            continue
        handler = records.pop(name)
        callback = None
        if pick_dir is not None:
            filename = f"{path.name}_{name.replace(':', '_').replace(' ', '_')}.json"
            callback = partial(
                _pick_example,
                time_us=handler.metadata["time_ax_waveform"],
                target=pick_dir / filename,
            )
        try:
            process(handler, path, name, on_products=callback)
        except Exception:
            failures += 1
            traceback.print_exc()
        finally:
            del handler
            gc.collect()
    return failures


def _inspect_files(files, output, document, *, pick):
    from lab_uw.visualization.data import INSPECTION_PLOT_STYLE, DataPlotter
    from lab_uw.workflows.inspection import ALL_IMAGE_TYPES, process_channel

    categories = document["image_types"]
    unknown = set(categories) - set(ALL_IMAGE_TYPES)
    if unknown:
        raise ValueError(f"Unknown image categories: {sorted(unknown)}")
    if pick and not {"full_record_examples", "direct_waveforms"}.intersection(
        categories
    ):
        raise ValueError("Picking requires full_record_examples or direct_waveforms")
    if not categories:
        print("No image categories selected; nothing to process.")
        return 0
    output_dirs = {name: output / name for name in categories}
    pick_dir = output / "picks" if pick else None
    for directory in output_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    if pick_dir is not None:
        pick_dir.mkdir(parents=True, exist_ok=True)
    options = document["options"]
    plotter = DataPlotter(
        settings={
            **INSPECTION_PLOT_STYLE,
            "processing_memory_mb": options["processing_memory_mb"],
            **document["graphics"],
        }
    )
    process = partial(
        process_channel, options=options, output_dirs=output_dirs, plotter=plotter
    )
    failures = 0
    for path in files:
        print(f"PROCESSING UW DATA IN {path}:", flush=True)
        try:
            failures += _inspect_file(path, document.get("channels"), pick_dir, process)
        except Exception:
            failures += 1
            traceback.print_exc()
        finally:
            gc.collect()
    return failures


def _configure_backend(pick):
    import matplotlib

    backend = os.environ.get("MPLBACKEND", "TkAgg") if pick else "Agg"
    matplotlib.use(backend)
    if pick:
        _, framework = matplotlib.backends.registry.backend_registry.resolve_backend(
            backend
        )
        if framework in (None, "headless"):
            raise ValueError("--pick requires an interactive desktop backend")
        import matplotlib.pyplot as plt

        plt.switch_backend(backend)


def main(argv: list[str] | None = None) -> int:
    """Inspect raw files following a JSON document and optional output override."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Override the image directory.")
    parser.add_argument(
        "--pick", action="store_true", help="Pick on the first example."
    )
    args = parser.parse_args(argv)
    try:
        config_path = args.config.resolve()
        document = _read_configuration(config_path)
        if not document["image_types"] and not args.pick:
            print("No image categories selected; nothing to process.")
            return 0
        files, output = _input_paths(document, config_path.parent, args.output)
        _configure_backend(args.pick)
        failures = _inspect_files(files, output, document, pick=args.pick)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
    if failures:
        print(f"Processing completed with {failures} failed file(s)/channel(s).")
    return int(bool(failures))
