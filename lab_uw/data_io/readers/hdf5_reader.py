# lab_uw/data_io/readers/hdf5_reader.py
from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, Sequence

import h5py
import numpy as np

from lab_uw.data_io.schema import UWFrame

CycleSel = Literal["all", "first", "last"]


def _pick_cycles(all_cycles: Sequence[str], cycles: CycleSel, count: int) -> list[str]:
    if not all_cycles:
        return []
    if cycles == "all":
        return list(all_cycles)
    if cycles == "first":
        return list(all_cycles[: max(1, int(count))])
    if cycles == "last":
        return list(all_cycles[-max(1, int(count)) :])
    # fallback: first only
    return [all_cycles[0]]


def _matching_groups(
    h5: h5py.File, pattern: str, mode: Literal["first", "concat"]
) -> list[str]:
    expression = re.compile(pattern)
    groups = [
        key for key in h5 if isinstance(h5[key], h5py.Group) and expression.match(key)
    ]
    if not groups:
        raise RuntimeError(f"No groups match '{pattern}' in {h5.filename}")
    return groups[:1] if mode == "first" else sorted(groups)


def _selected_cycles(
    h5: h5py.File, groups: list[str], cycles: CycleSel, count: int
) -> Iterator[h5py.Group]:
    for group_name in groups:
        group = h5[group_name]
        names = sorted(key for key in group if key.startswith("cycle_"))
        for name in _pick_cycles(names, cycles, count):
            yield group[name]


def _read_cycle_channel(
    cycle: h5py.Group, dataset: str, channel_index: int
) -> tuple[np.ndarray, float]:
    recording = cycle[dataset]
    if not isinstance(recording, h5py.Dataset) or recording.ndim != 2:
        raise RuntimeError(f"Bad dataset shape in {recording.name}: expected (C, N)")
    channels, samples = recording.shape
    if not samples:
        raise RuntimeError(f"Bad dataset shape in {recording.name}: no samples")
    if channel_index >= channels:
        raise ValueError(
            f"Channel {channel_index + 1} is unavailable in {recording.name} "
            f"({channels} channels)"
        )
    fs_hz = float(recording.attrs.get("fs", cycle.attrs.get("sample_rate_Hz", 5e6)))
    if not np.isfinite(fs_hz) or fs_hz <= 0:
        raise ValueError(
            f"{recording.name}: expected finite positive sampling frequency"
        )
    return recording[channel_index].astype(float), 1e6 / fs_hz


def _stack_traces(traces: list[np.ndarray], average: bool) -> np.ndarray:
    if not traces:
        raise RuntimeError("No valid cycles found after filtering.")
    sample_count = min(map(len, traces))
    data = np.stack([trace[:sample_count] for trace in traces], axis=0)
    return data.mean(axis=0, keepdims=True) if average and len(data) > 1 else data


def read_hdf5(
    h5_path: Path,
    *,
    group_regex: str = ".*",
    dataset: str = "active",
    channel: int = 1,
    cycles: CycleSel = "all",
    count: int = 1,
    average: bool = True,
    group_mode: Literal["first", "concat"] = "first",
) -> UWFrame:
    """Read one channel from cycle-based acquisition datasets.

    Select groups by regex and cycles by first, last or all. The channel
    index is one-based. Trim selected traces to their common sample count
    before optional averaging, and return a waveform axis in µs.
    """
    if (
        isinstance(channel, (bool, np.bool_))
        or not isinstance(channel, (int, np.integer))
        or channel < 1
    ):
        raise ValueError("channel must be a positive one-based integer")
    channel_index = int(channel) - 1
    traces: list[np.ndarray] = []
    dt_us: float | None = None
    with h5py.File(h5_path, "r") as h5:
        groups = _matching_groups(h5, group_regex, group_mode)
        for cycle in _selected_cycles(h5, groups, cycles, count):
            trace, interval = _read_cycle_channel(cycle, dataset, channel_index)
            if dt_us is None:
                dt_us = interval
            elif abs(dt_us - interval) > 1e-9:
                raise RuntimeError(
                    f"Sampling mismatch at {cycle.name}: {dt_us} vs {interval} µs"
                )
            traces.append(trace)

    data = _stack_traces(traces, average)
    sample_count = data.shape[-1]
    metadata = {
        "channel_name": f"CH{channel}",
        "number_of_samples": sample_count,
        "sampling_rate": dt_us,
        "time_ax_waveform": np.arange(sample_count, dtype=float) * dt_us,
        "number_of_waveforms": data.shape[0],
        "h5_path": str(h5_path),
        "groups_read": groups,
        "dataset": dataset,
    }
    return UWFrame(data, metadata).ensure_2d()


def read_stf_hdf5(
    h5_path: Path,
    *,
    name: str,
    cycle_index: int = 0,
) -> UWFrame:
    """
    Read a Source Time Function written by write_stf_hdf5:

      /stf/<stf_name>/cycle_xxxxxx/source_waveform

    Returns a single-waveform UWFrame with µs time axis.
    """
    with h5py.File(h5_path, "r") as h5:
        grp = h5[f"/stf/{name}"]
        cyc = grp[f"cycle_{int(cycle_index):06d}"]

        y = np.asarray(cyc["source_waveform"][()], dtype=float)
        if y.ndim == 2 and y.shape[0] == 1:
            y = y[0]
        if y.ndim != 1:
            raise RuntimeError("STF dataset must be 1D or (1, L).")

        fs_hz = float(cyc.attrs["sample_rate_Hz"])
        dt_us = 1e6 / fs_hz
        t_us = np.arange(y.size, dtype=float) * dt_us

        meta = {
            "channel_name": f"STF:{name}",
            "number_of_samples": int(y.size),
            "sampling_rate": float(dt_us),  # µs / sample
            "time_ax_waveform": t_us,  # µs
            "number_of_waveforms": 1,
            "h5_path": str(h5_path),
            "stf_name": name,
            "cycle_index": int(cycle_index),
        }
        return UWFrame(y[None, :], meta).ensure_2d()
