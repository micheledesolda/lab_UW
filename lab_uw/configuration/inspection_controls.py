"""Interactive overrides for the existing inspection JSON schema."""

import json
from pathlib import Path

from .inspection import (
    REQUIRED_GRAPHICS,
    REQUIRED_OPTIONS,
    InspectionConfig,
    Picking,
    _check_numeric_options,
    _check_signal_options,
)


def live_options(document: dict, channel: str, changes: dict) -> InspectionConfig:
    """Resolve interactive processing with the same validators as CLI inspection."""
    values = document["processing"] | document["selection"] | document["plots"]
    editable = {
        "freq_min",
        "freq_max",
        "filter_order",
        "spectrum_max_mhz",
        "spectral_remove_mean",
        "spectral_taper_fraction",
        "spectral_zero_padding_factor",
        "show_phase_spectrum",
        "show_filter_response",
        "number_of_overlay_waveforms",
    }
    options = {key: values[key] for key in REQUIRED_OPTIONS}
    graphics = {key: values[key] for key in REQUIRED_GRAPHICS}
    for key in editable.intersection(changes):
        options[key] = changes[key]
    if "window" in changes:
        options["windows_us"] = {channel.lower(): changes["window"]}
    _check_numeric_options(options, graphics)
    _check_signal_options(options)
    if options["spectral_zero_padding_factor"] > 128 or options["filter_order"] > 64:
        raise ValueError(
            "Interactive FFT padding or filter order exceeds resource limits"
        )
    return InspectionConfig([], None, Path("."), [], options, graphics, Picking(False))


def inspection_defaults(source: str) -> dict:
    """Load editable presets independently of the example input paths."""
    filename = "local.json" if source.startswith("DDS/") else "default.json"
    return json.loads(
        (
            Path(__file__).resolve().parents[2] / "configs/inspection" / filename
        ).read_text()
    )
