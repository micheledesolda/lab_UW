"""Associate ultrasonic emissions with native mechanical observations."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from lab_uw.data_io.mechanical import MechanicalData
from lab_uw.data_io.ultrasonic import MultiChannelUltrasonicData, UltrasonicData


class ExperimentalData:
    """Own evidence and results of relating two experimental clocks."""

    def __init__(
        self,
        ultrasonic: UltrasonicData | MultiChannelUltrasonicData,
        mechanical: MechanicalData,
    ):
        self.ultrasonic = ultrasonic
        self.mechanical = mechanical
        self.associations: dict[str, pd.DataFrame] = {}
        self.diagnostics: dict = {}

    def synchronize(self, settings: Mapping) -> None:
        """Reconstruct evenly spaced shot times between paired trigger edges."""
        mechanical = self.mechanical.mech_data
        times = mechanical["time_s"].to_numpy(dtype=float)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Mechanical times must be finite and increasing")
        tolerance = float(settings["tolerance_s"])
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Expected finite nonnegative mechanical tolerance")
        prf = settings.get("prf_hz")
        if prf is not None and (not np.isfinite(prf) or prf <= 0):
            raise ValueError("Expected finite positive PRF in Hz")
        edges = self.mechanical.rising_edges(settings.get("threshold_v", 2.5))
        pair = int(settings.get("trigger_pair", 0))
        if pair < 0 or 2 * pair + 1 >= len(edges):
            raise ValueError("Missing mechanical start/stop trigger pair")
        left, right = edges[2 * pair : 2 * pair + 2]
        start, stop = times[[left, right]]
        bounds = times[[left - 1, left, right - 1, right]]
        channels = self.ultrasonic.select_channels(None)
        axes = {channel.name: _nominal_axis(channel, settings) for channel in channels}
        origin = min(axis[0] for axis, _ in axes.values())
        end = max(axis[-1] + step for axis, step in axes.values())
        scale = (stop - start) / (end - origin)
        offsets = settings.get("offsets_s", {})
        if len(channels) > 1 and set(offsets) != axes.keys():
            raise ValueError("Specify an emission offset for each multiplexed channel")
        associations = {
            name: _associate(
                mechanical,
                axis,
                origin,
                scale,
                bounds,
                float(offsets.get(name, 0.0)),
                tolerance,
            )
            for name, (axis, _) in axes.items()
        }
        for channel in channels:
            rows = associations[channel.name]
            rows["source_record_id"] = channel.record_ids
            rows["source_file"] = channel.metadata.get("source_path")
            rows["channel"] = channel.name
            rows["wave_type"] = settings.get("wave_types", {}).get(channel.name)
        self.associations = associations
        self.diagnostics = {
            "prf_hz": prf,
            "method": "affine_uniform_cadence",
            "trigger_rows": mechanical.index[[left, right]].tolist(),
            "trigger_brackets_s": bounds.tolist(),
            "threshold_v": settings.get("threshold_v", 2.5),
            "nominal_duration_s": end - origin,
            "mechanical_duration_s": stop - start,
            "clock_scale": scale,
            "tolerance_s": tolerance,
            "wave_types": dict(settings.get("wave_types", {})),
        }

    def between(self, start_s: float, stop_s: float) -> dict[str, pd.DataFrame]:
        """Return emission associations in the closed experiment interval."""
        if not self.associations:
            raise ValueError("Synchronize the experiment before requesting an interval")
        if not np.isfinite([start_s, stop_s]).all() or start_s > stop_s:
            raise ValueError("Expected finite ordered interval limits")
        return {
            name: rows.loc[rows["uw_time_s"].between(start_s, stop_s)].copy()
            for name, rows in self.associations.items()
        }


def _nominal_axis(
    channel: UltrasonicData, settings: Mapping
) -> tuple[np.ndarray, float]:
    metadata = channel.metadata
    axis = np.asarray(metadata.get("time_ax_acquisition", []), dtype=float)
    step = float(metadata.get("acquisition_frequency", np.nan))
    unit = metadata.get("time_ax_acquisition_unit", settings.get("nominal_unit"))
    factor = {"s": 1.0, "ms": 0.001, "us": 0.000001}.get(unit)
    if factor is None or not len(axis) or not np.isfinite(axis).all():
        raise ValueError(f"{channel.name} lacks a usable nominal time axis")
    if not np.isfinite(step) or step <= 0 or not np.allclose(np.diff(axis), step):
        raise ValueError(f"{channel.name} lacks a uniform nominal cadence")
    return axis * factor, step * factor


def _associate(
    mechanical: pd.DataFrame,
    axis: np.ndarray,
    origin: float,
    scale: float,
    bounds: np.ndarray,
    offset: float,
    tolerance: float,
) -> pd.DataFrame:
    if not np.isfinite(offset):
        raise ValueError("Expected a finite emission offset")
    start_bound, start, stop_bound, stop = bounds
    nominal_elapsed = axis - origin
    weight = nominal_elapsed * scale / (stop - start)
    emission = start + nominal_elapsed * scale + offset
    uncertainty = (1 - weight) * (start - start_bound) + weight * (stop - stop_bound)
    shots = pd.DataFrame(
        {
            "uw_idx": np.arange(len(axis)),
            "nominal_time_s": axis,
            "uw_time_s": emission,
            "emission_offset_s": offset,
            "trigger_sampling_bound_s": uncertainty,
        }
    )
    native = mechanical.loc[mechanical["time_s"].between(start, stop)]
    native = native.rename_axis("Index").reset_index()
    paired = pd.merge_asof(
        shots,
        native,
        left_on="uw_time_s",
        right_on="time_s",
        direction="nearest",
    )
    outside = (emission < start) | (emission >= stop)
    # Compare clock coordinates at their representable endpoints. Subtraction
    # can round the residual above tolerance even at the inclusive boundary.
    observed = paired["time_s"].to_numpy()
    outside |= (observed < emission - tolerance) | (observed > emission + tolerance)
    paired.loc[outside, native.columns] = np.nan
    paired["match_error_s"] = abs(paired["uw_time_s"] - paired["time_s"])
    return paired
