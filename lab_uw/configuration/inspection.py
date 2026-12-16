"""Read and validate the waveform inspection control document."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from lab_uw.processing.parameters import FilterConfig, RecordSelection, SpectrumConfig

ALL_IMAGE_TYPES = (
    "full_record_examples",
    "direct_waveforms",
    "direct_amplitude_maps",
    "direct_spectrum_maps",
    "direct_spectrum_distributions",
    "direct_spectrum_examples",
    "direct_waveform_differences",
    "direct_spectral_differences",
    "direct_difference_spectra",
)


@dataclass(frozen=True)
class Selection:
    """Example count or explicit ordered indices within the selection."""

    records: RecordSelection
    examples: int | tuple[int, ...] | None


@dataclass(frozen=True)
class DirectArrival:
    """Inclusive limits in microseconds by normalized channel name."""

    windows: dict[str, list[float]]

    def for_channel(self, name: str) -> tuple[float, float]:
        """Resolve the required channel window."""
        bounds = self.windows.get(name.strip().lower())
        if bounds is None:
            raise ValueError(f"No direct window for channel {name!r}")
        return bounds[0], bounds[1]


@dataclass(frozen=True)
class Picking:
    """Interactive selection on the first displayed record."""

    enabled: bool


@dataclass(frozen=True)
class InspectionConfig:
    """Resolved paths and options for one inspection run."""

    files: list[Path]
    channels: set[str] | None
    output: Path
    products: list[str]
    options: dict
    graphics: dict
    picking: Picking

    def __post_init__(self) -> None:
        unknown = set(self.products).difference(ALL_IMAGE_TYPES)
        if unknown:
            raise ValueError(f"Unknown image categories: {sorted(unknown)}")
        if self.picking.enabled and not (
            "full_record_examples" in self.products
            or "direct_waveforms" in self.products
        ):
            raise ValueError(
                "Picking requires full_record_examples or direct_waveforms"
            )

    @property
    def output_roots(self) -> dict[Path, Path]:
        """Disambiguate homonymous acquisitions using their absolute paths."""
        counts = Counter(acquisition_stem(path).casefold() for path in set(self.files))
        roots = {}
        for path in self.files:
            stem = acquisition_stem(path).casefold()
            identity = sha256(os.fsencode(path.resolve())).hexdigest()[:16]
            roots[path] = (
                self.output / f"source-{identity}" if counts[stem] > 1 else self.output
            )
        return roots

    def for_record_count(self, count: int) -> InspectionConfig:
        """Remove adjacent-pair products when no pair exists."""
        if count < 1:
            raise ValueError("No waveforms selected")
        if count > 1:
            return self
        pairs = (
            "direct_waveform_differences",
            "direct_spectral_differences",
            "direct_difference_spectra",
        )
        return replace(self, products=[p for p in self.products if p not in pairs])

    def plot_settings(self, path: Path, name: str) -> dict:
        """Resolve per-channel figure labels, filenames and display settings."""
        label = name.replace(":", "_").replace(" ", "_")
        keys = DISPLAY_OPTIONS | {"processing_memory_mb"}
        return dict(
            self.graphics,
            prefix=f"{acquisition_stem(path)}_{label}",
            pick_filename=f"{path.name}_{label}.json",
            **{k: self.options[k] for k in keys & self.options.keys()},
        )

    @property
    def requires_all_waveforms(self) -> bool:
        """Include all rows for overlays, maps and distributions."""
        return bool(
            set(self.products) - {"full_record_examples", "direct_spectrum_examples"}
        )

    @property
    def requires_direct_arrival(self) -> bool:
        """Report whether traces must be windowed."""
        return any(key != "full_record_examples" for key in self.products)

    @property
    def requires_raw_spectrum(self) -> bool:
        """Raw spectra are only displayed for examples."""
        return "direct_spectrum_examples" in self.products

    @property
    def requires_filtered_spectrum(self) -> bool:
        """Include example and population transforms."""
        return self.requires_raw_spectrum or self.requires_all_spectra

    @property
    def requires_all_spectra(self) -> bool:
        """Include both definitions of spectral change."""
        return bool(
            set(self.products)
            & {
                "direct_spectrum_maps",
                "direct_spectrum_distributions",
                "direct_spectral_differences",
                "direct_difference_spectra",
            }
        )

    @property
    def selection(self) -> Selection:
        """Skip example selection entirely for maps alone."""
        o = self.options
        records = RecordSelection(
            o["acquisition_time_unit"],
            o["cache_directory"] or self.output / "processing_cache",
            o["processing_memory_mb"],
            o["processing_block_rows"],
        )
        examples = None
        waveforms = {"direct_waveforms", "full_record_examples"}
        if self.requires_raw_spectrum or waveforms.intersection(self.products):
            indices = o["example_indices"]
            if indices is None:
                examples = o["number_of_example_waveforms"]
            else:
                examples = tuple(indices)
        return Selection(records, examples)

    @property
    def filter(self) -> FilterConfig:
        """Resolve the shared full-trace filter."""
        return FilterConfig(
            self.options["freq_min"],
            self.options["freq_max"],
            self.options["filter_order"],
        )

    @property
    def direct_arrival(self) -> DirectArrival:
        """Resolve the channel windows."""
        return DirectArrival(self.options["windows_us"])

    @property
    def spectrum(self) -> SpectrumConfig:
        """Resolve the transform settings."""
        o = self.options
        return SpectrumConfig(
            o["spectrum_max_mhz"],
            o["spectral_remove_mean"],
            o["spectral_taper_fraction"],
            o["spectral_zero_padding_factor"],
        )


def acquisition_stem(path: Path) -> str:
    """Strip known file format suffixes while retaining acquisition identifiers."""
    stem = Path(path.name)
    if stem.suffix.lower() not in {".tsv", ".txt", ".h5", ".hdf5"}:
        return stem.name
    stem = stem.with_suffix("")
    return stem.stem if stem.suffix.lower() == ".bscan" else stem.name


REQUIRED_OPTIONS = frozenset(
    """
    windows_us number_of_example_waveforms example_indices number_of_overlay_waveforms
    freq_min freq_max filter_order spectrum_max_mhz show_filter_response
    show_phase_spectrum spectral_remove_mean spectral_taper_fraction
    spectral_zero_padding_factor processing_memory_mb processing_block_rows
    cache_directory acquisition_time_unit
    """.split()
)
DISPLAY_OPTIONS = {
    "number_of_overlay_waveforms",
    "show_phase_spectrum",
    "show_filter_response",
}
REQUIRED_GRAPHICS = frozenset(
    "map_max_columns map_max_rows format dpi additional_formats pdf_raster_dpi".split()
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
    integers = """
        number_of_example_waveforms number_of_overlay_waveforms filter_order
        spectral_zero_padding_factor processing_block_rows map_max_columns
        map_max_rows dpi pdf_raster_dpi
    """.split()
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
    root = _path(document["data_root"], base, "data_root")
    if (document["files"] is None) == (document["experiment"] is None):
        raise ValueError("Configure exactly one of files or experiment")
    if document["experiment"] is not None:
        experiment = _mapping(
            document["experiment"],
            {"machine_name", "experiment_name", "data_type"},
            "experiment",
        )
        _names(list(experiment.values()), "experiment fields")
        machine, name = experiment["machine_name"], experiment["experiment_name"]
        experiment_root = root / f"experiments_{machine}" / name
        directory = experiment_root / experiment["data_type"]
        files = sorted(path for path in directory.glob("*") if path.is_file())
        output = experiment_root / "standard_images"
    else:
        files = [
            _path(value, root, "files entry")
            for value in _names(document["files"], "files")
        ]
        output = None
    if document["output_directory"] is not None:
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


def read_inspection_config(
    path: Path, *, output: Path | None = None, pick: bool = False
) -> InspectionConfig:
    """Read the ordered suite sections and resolve paths beside the control file."""
    path = path.resolve()
    document = _mapping(
        json.loads(path.read_text(encoding="utf-8")),
        {"input", "output", "selection", "processing", "plots"},
        "inspection configuration",
    )
    inputs = _mapping(document["input"], {"data_root", "files", "experiment"}, "input")
    outputs = _mapping(
        document["output"], {"output_directory", "image_types"}, "output"
    )
    selection = _mapping(
        document["selection"],
        {"channels", "number_of_example_waveforms", "example_indices", "windows_us"},
        "selection",
    )
    plots = _mapping(document["plots"], REQUIRED_GRAPHICS | DISPLAY_OPTIONS, "plots")
    processing = _mapping(
        document["processing"],
        REQUIRED_OPTIONS - (selection.keys() | plots.keys()),
        "processing",
    )
    values = processing | selection | plots
    options = {key: values[key] for key in REQUIRED_OPTIONS}
    graphics = {key: plots[key] for key in REQUIRED_GRAPHICS}
    _check_numeric_options(options, graphics)
    _check_signal_options(options)
    _names(graphics["additional_formats"], "additional_formats", empty=True)
    _names([graphics["format"]], "format")
    products = _names(outputs["image_types"], "image_types", empty=True)
    requested = selection["channels"]
    channels = (
        None
        if requested is None
        else {name.strip().lower() for name in _names(requested, "channels")}
    )
    if options["cache_directory"] is not None:
        options["cache_directory"] = _path(
            options["cache_directory"], path.parent, "cache_directory"
        )
    if not products and not pick:
        return InspectionConfig(
            [], channels, path.parent, products, options, graphics, Picking(pick)
        )
    files, destination = _input_paths({**inputs, **outputs}, path.parent, output)
    return InspectionConfig(
        files, channels, destination, products, options, graphics, Picking(pick)
    )
