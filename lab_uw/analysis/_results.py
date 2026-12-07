"""Shared input preparation for post-inversion analysis."""

from pickle import UnpicklingError

import numpy as np

from lab_uw.data_io.adaptive_results import (
    is_global_result_row, iter_pickle_objects, open_pickle_stream,
)


def stream_rows(path, *, grouped=True):
    """Read trusted DDS rows, optionally accepting saved batches of rows."""
    with open_pickle_stream(path) as stream:
        try:
            for obj in iter_pickle_objects(stream):
                if isinstance(obj, dict):
                    yield obj
                elif grouped and isinstance(obj, (list, tuple)):
                    yield from (row for row in obj if isinstance(row, dict))
                else:
                    raise ValueError(f"Oggetto non riconosciuto in {path}.")
        except ModuleNotFoundError as error:
            raise ValueError(
                f"Il pickle {path} richiede il modulo {error.name!r}. "
                "Usa l'ambiente dell'inversione o una copia per analisi."
            ) from error
        except (EOFError, UnpicklingError) as error:
            raise ValueError(f"Pickle incompleto o non leggibile: {path}.") from error


def is_global(row):
    return (
        is_global_result_row(row)
        or (row.get("_analysis_export") or {}).get("record_kind")
        == "global_reference"
    )


def profile_status(row, available=True):
    if not available:
        return "unavailable"
    action = (row.get("adaptive_inversion") or {}).get("action")
    if action in {"reuse", "reused", "skip", "skipped"} or row.get("model_reuse_diagnostics"):
        return "reused"
    evaluated = row.get("forward_evaluated")
    if evaluated is not None:
        return "estimated" if evaluated else "reused"
    if action in {"optimize", "optimized"}:
        return "estimated"
    return "unknown"


def thickness_candidates(gouge, *, legacy_first=False):
    native = f"gouge_{gouge}_thickness_cm"
    common = f"gouge_thickness_{gouge}_cm"
    if legacy_first:
        return native, f"gouge_{gouge}_thickness", f"gouge_{gouge}_h_cm", common
    return common, native


def first_available_key(records, candidates):
    keys = set().union(*(row.keys() for row in records[:50]))
    return next((key for key in candidates if key in keys), None)


def numeric(value, default=np.nan):
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def native_values(row, gouge):
    prefix = f"gouge_{gouge}"
    return tuple(row.get(f"{prefix}_{name}")
                 for name in ("eta", "velocity", "damping"))


def profile_records(path, *, require_coordinate=False):
    """Retain the original stream order for PCA and mechanics."""
    usable, unavailable = [], []
    for row in stream_rows(path):
        if is_global(row):
            continue
        variables = [native_values(row, gouge) for gouge in (1, 2)]
        if (all(all(x is not None for x in (values if require_coordinate
                                           else values[1:]))
                for values in variables)
                and all(row.get(key) is not None for key in
                        ("acquisition_time_s", "shear_stress_MPa"))):
            usable.append(row)
        else:
            unavailable.append(row.get("rec_n"))
    if not usable:
        raise ValueError("No usable profile records found.")
    return usable, unavailable


def profile_matrices(records):
    """Use native cm/µs and cm²/µs without spatial interpolation."""
    return [np.vstack([np.asarray(native_values(row, g)[column], float)
                       for row in records])
            for g in (1, 2) for column in (1, 2)]


def record_axes(records):
    """Return saved acquisition time in seconds and stress in MPa."""
    return tuple(np.asarray([row[key] for row in records], float)
                 for key in ("acquisition_time_s", "shear_stress_MPa"))


def stress_extrema(time_s, stress_mpa, cycle_distance_s, prominence_mpa):
    """Apply the historical post-peak cycle rule in physical time."""
    from scipy.signal import find_peaks

    if (len(time_s) < 2 or not np.isfinite(time_s).all()
            or not np.isfinite(stress_mpa).all()):
        raise ValueError("Cycle detection needs at least two finite time and stress samples.")
    median_step = np.median(np.diff(time_s))
    if not np.isfinite(median_step) or median_step == 0:
        raise ValueError("Cycle detection needs a finite, nonzero median time step.")
    peak = int(np.argmax(stress_mpa))
    distance = max(20, int(cycle_distance_s / median_step))
    post = np.arange(peak + 1, len(stress_mpa))
    minima, _ = find_peaks(-stress_mpa[post], prominence=prominence_mpa, distance=distance)
    maxima, _ = find_peaks(stress_mpa[post], prominence=prominence_mpa, distance=distance)
    return peak, post[minima], post[maxima]
