"""Configuration, windows and chronological data-only record decisions.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal.windows import tukey

from lab_uw.inversion.objective import relative_waveform_objective
from lab_uw.inversion_windows import local_direct_window, noise_window
from lab_uw.inversion.parameters import settings as optimizer_settings

# Scientific configuration SCHEMA ONLY. No numerical defaults.
REQUIRED_KEYS = (
    "enabled",
    "mode",
    "initial_model",
    "velocity_lower_bound_m_s",
    "independent_lower_bound_fraction",
    "gate_enabled",
    "gate_metric",
    "signal_window_source",
    "signal_window_us",
    "minimum_signal_samples",
    "minimum_signal_energy",
    "noise_window_us",
    "noise_end_us",
    "gate_noise_quantile",
    "gate_noise_factor",
    "gate_calibration_records",
    "gate_fallback_noise_multiplier",
    "gate_confirm_records",
    "gate_strong_factor",
    "first_max_iterations",
    "update_max_iterations",
    "plot_gate_updates",
    "plot_gate_reused_records",
    "require_verified_reference",
    "output_subdirectory",
)


RESUME_SCHEMA = 2
_RETIRED_OPTIONS = {
    "noise_stop_factor", "plateau_noise_fraction", "block_accepted_updates",
    "patience_blocks", "update_block_accepted_updates",
    "update_patience_blocks", "update_plateau_noise_fraction", "probe_factors",
    "plot_reused_records",
}
_RESUME_MUTABLE_OPTIONS = {
    "first_max_iterations", "update_max_iterations",
    "plot_gate_updates", "plot_gate_reused_records",
}


def settings(params):
    if "adaptive_inversion" not in params:
        raise ValueError('Missing explicit params["adaptive_inversion"]')
    supplied = params["adaptive_inversion"]
    missing, unknown = set(REQUIRED_KEYS) - set(supplied), set(
        supplied
    ) - set(REQUIRED_KEYS)
    if missing or unknown:
        raise ValueError(
            f"adaptive_inversion: missing={sorted(missing)},"
            f" unknown={sorted(unknown)}"
        )
    return deepcopy(supplied)


def enabled(params):
    return bool(params.get("adaptive_inversion", {}).get("enabled", False))


def prepare_params(params):
    if not enabled(params):
        return params
    validate(params)
    result = dict(params)
    options = settings(params)
    directory = options["output_subdirectory"]
    if directory:
        for key in ("outdir_path_l2norm", "outdir_path_image"):
            result[key] = Path(params[key]) / directory
            result[key].mkdir(parents=True, exist_ok=True)
    if options["mode"] == "independent":
        for key in ("outdir_path_l2norm", "outdir_path_image"):
            result[key] = Path(result[key]) / (
                "independent_" + options["initial_model"]
            )
            result[key].mkdir(parents=True, exist_ok=True)
    return result


def validate(params):
    s = settings(params)
    if not s["enabled"]:
        return
    directory = s["output_subdirectory"]
    if directory and (
        Path(directory).is_absolute()
        or len(Path(directory).parts) != 1
        or directory in (".", "..")
    ):
        raise ValueError(
            "adaptive_inversion.output_subdirectory must be one relative "
            "folder name or None."
        )
    if s["gate_metric"] != "relative_l2":
        raise ValueError(
            "gate_metric must be relative_l2 to match noise threshold"
        )
    if s["signal_window_source"] not in ("local", "global"):
        raise ValueError("signal_window_source must be local or global")
    if int(s["minimum_signal_samples"]) < 3:
        raise ValueError("minimum_signal_samples must be >= 3")
    if (
        not np.isfinite(s["minimum_signal_energy"])
        or s["minimum_signal_energy"] < 0
    ):
        raise ValueError("minimum_signal_energy must be nonnegative")
    if not 0 < s["independent_lower_bound_fraction"] <= 1:
        raise ValueError(
            "independent_lower_bound_fraction must lie in (0,1]"
        )
    if (
        not np.isfinite(s["gate_fallback_noise_multiplier"])
        or s["gate_fallback_noise_multiplier"] <= 0
    ):
        raise ValueError(
            "gate_fallback_noise_multiplier must be positive finite"
        )
    if s["mode"] not in ("sequential", "independent"):
        raise ValueError(
            "adaptive_inversion.mode: sequential or independent required."
        )
    if s["initial_model"] not in ("homogeneous", "local"):
        raise ValueError(
            "adaptive_inversion.initial_model: homogeneous or local"
            " required."
        )
    if not isinstance(s["gate_enabled"], (bool, np.bool_)):
        raise ValueError("gate_enabled must be True or False.")
    bound = s["velocity_lower_bound_m_s"]
    if bound is not None and (not np.isfinite(bound) or bound <= 0):
        raise ValueError(
            "velocity_lower_bound_m_s must be positive and finite or None."
        )
    if not optimizer_settings(params)["enabled"]:
        raise ValueError(
            "adaptive_noise requires projected L-BFGS:"
            " local_optimizer.enabled must be True"
        )
    if not params["run_local_inversion"]:
        raise ValueError(
            "Adaptive inversion requires run_local_inversion=True."
        )
    if params.get("teeth_bank_enabled", False) or params.get(
        "teeth_continuous_enabled", False
    ):
        raise ValueError(
            "Adaptive inversion is implemented for the original"
            " FD/Kelvin-Voigt forward."
        )
    for key in (
        "first_max_iterations",
        "update_max_iterations",
        "gate_calibration_records",
        "gate_confirm_records",
    ):
        x = s[key]
        if isinstance(x, bool) or int(x) != x or int(x) < 1:
            raise ValueError(f"{key}: positive integer required.")
    for key in ("gate_noise_factor", "gate_strong_factor"):
        if not np.isfinite(s[key]) or s[key] <= 0:
            raise ValueError(f"{key}: positive finite value required.")
    if not 0 < s["gate_noise_quantile"] < 1:
        raise ValueError("gate_noise_quantile must be in (0,1).")
    if s["gate_strong_factor"] < 1:
        raise ValueError("gate_strong_factor must be >= 1.")


def restart_settings(options):
    """Exclude settings deliberately editable between passes."""
    return {
        key: options[key]
        for key in REQUIRED_KEYS if key not in _RESUME_MUTABLE_OPTIONS
    }


def update_array_digest(digest, array):
    array = np.asarray(array)
    digest.update(repr((array.dtype.str, array.shape)).encode())
    digest.update(array.tobytes())


def resume_identity(
    paired_rows, waveform_metadata, stf, params, observed_waveform_data
):
    keys = (
        "local_spectral_gamma",
        "local_objective_taper_fraction",
        "frequency_min",
        "frequency_cutoff",
        "embedding_mode",
        "boundary_condition",
        "source_injection",
        "receiver_quantity",
        "absorbing",
        "source_receiver_config",
        "points_per_wavelength",
        "min_velocity2simulate",
        "max_velocity2simulate",
        "maxtime2simulate",
        "direct_window_padding_us",
    )

    def encode(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(f"Cannot fingerprint {type(v).__name__}")

    options = settings(params)
    configuration = {
        "adaptive": restart_settings(options),
        "numeric": {key: params[key] for key in keys},
        "local_misfit_duration_us": params["local_misfit_duration_us"],
    }
    preselection = params.get("_adaptive_preselection")
    if preselection is not None:
        inputs_digest = preselection.get("inputs_digest")
        if not inputs_digest:
            raise ValueError(
                "Preselection provenance missing; prepare it again."
            )
        configuration["preselection_inputs_digest"] = inputs_digest
        plan = json.loads(json.dumps(preselection, default=encode))
        configuration["preselection_digest"] = resume_fingerprint(plan)
    # Store plain JSON data, independently of the runtime containers.
    configuration = json.loads(json.dumps(configuration, default=encode))
    from lab_uw.source_amplitude import validate_handler

    calibration = validate_handler(stf)
    if calibration is not None:
        configuration["source_calibration_id"] = calibration["id"]
    h = hashlib.sha256()
    table = np.array(
        [
            [int(r.uw_idx), float(r.uw_time_s), float(r.time_s)]
            for r in paired_rows
        ],
        dtype="<f8",
    )
    # Mechanical observations also control the evolving geometry and
    # stored
    # stresses. A changed table must not be appended to the previous
    # run.
    mechanical_records = [dict(r._asdict()) for r in paired_rows]
    h.update(
        json.dumps(
            mechanical_records, sort_keys=True, default=encode
        ).encode()
    )
    if len(table) > 1 and np.any(np.diff(table[:, 1]) <= 0):
        raise ValueError(
            "Adaptive records must be in acquisition-time order."
        )
    # The driver rebuilds preselection from the same borrowed data on
    # every pass. Its digest already covers the selected trace bytes.
    if preselection is None:
        for array in (
            waveform_metadata["time_ax_waveform"],
            stf.waveform_data,
            stf.metadata["time_ax_waveform"],
        ):
            update_array_digest(h, array)
        for row in paired_rows:
            update_array_digest(
                h, observed_waveform_data[int(row.uw_idx)]
            )
    elif [int(r.uw_idx) for r in paired_rows] != (
        preselection["selected_uw_indices"]
    ):
        raise ValueError("Records do not match the prepared selection.")
    return {
        "schema": RESUME_SCHEMA,
        "configuration": configuration,
        "data_digest": h.hexdigest(),
    }


def resume_fingerprint(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check_resume_identity(row, current):
    """Verify the saved identity and return the job fingerprint."""
    saved = row.get("adaptive_resume_identity")
    if (
        not isinstance(saved, dict)
        or saved.get("schema") != RESUME_SCHEMA
        or not isinstance(saved.get("configuration"), dict)
        or not isinstance(saved["configuration"].get("adaptive"), dict)
        or "data_digest" not in saved
    ):
        raise ValueError(
            "Unverifiable adaptive checkpoint format: regenerate the run "
            "in a new output folder."
        )
    configuration = dict(saved["configuration"])
    configuration["adaptive"] = {
        key: value for key, value in configuration["adaptive"].items()
        if key not in _RETIRED_OPTIONS
    }
    fingerprint = resume_fingerprint(current)
    saved_fingerprint = resume_fingerprint(
        dict(saved, configuration=configuration)
    )
    if saved_fingerprint != fingerprint:
        raise ValueError(
            "Adaptive checkpoint data or active settings differ; "
            "restore the original inputs or use a new output folder."
        )
    return fingerprint


def _indices_to_mask(time, indices):
    mask = np.zeros(len(time), dtype=bool)
    mask[indices] = True
    return mask


def _masks(
    simulation,
    s,
    *,
    stf_handler=None,
    params=None,
    compute_travel_time=None,
):
    t = np.asarray(simulation.observed_time)
    explicit = s["signal_window_us"]
    if explicit is not None:
        a, b = map(float, explicit)
        if not np.isfinite(a + b) or a >= b or a < t[0] or b > t[-1]:
            raise ValueError("Invalid signal_window_us")
        mask = (t >= a) & (t <= b)
    elif s["signal_window_source"] == "local":
        if (
            stf_handler is None
            or params is None
            or compute_travel_time is None
        ):
            raise ValueError(
                "local gate window requires STF, params, travel-time"
                " function"
            )
        indices, _ = local_direct_window(
            t,
            simulation.assembly_dict,
            stf_handler,
            params,
            compute_travel_time,
        )
        mask = _indices_to_mask(t, indices)
    else:
        mask = _indices_to_mask(t, simulation.misfit_interval)
    if np.count_nonzero(mask) < s["minimum_signal_samples"]:
        raise ValueError("Adaptive signal window is too short")
    noise, _ = noise_window(
        t,
        mask,
        {
            "noise_enabled": True,
            "noise_window_us": s["noise_window_us"],
            "noise_end_us": s["noise_end_us"],
        },
    )
    return mask, noise


def _weights(mask, taper):
    n = int(np.count_nonzero(mask))
    return tukey(n, alpha=taper) if taper else np.ones(n)


def _levels(data, signal_mask, noise_mask, taper, energy_floor):
    ws, wn = _weights(signal_mask, taper), _weights(noise_mask, taper)
    d = ws * np.asarray(data)[signal_mask]
    n = wn * np.asarray(data)[noise_mask]
    if (
        not np.all(np.isfinite(d))
        or not np.all(np.isfinite(n))
        or float(d @ d) <= energy_floor
        or float(n @ n) <= energy_floor
    ):
        raise ValueError(
            "Adaptive thresholds require finite nonzero signal and noise;"
            " check preprocessing and windows."
        )
    return float(d @ d), float(n @ n), float(ws @ ws) / float(wn @ wn)


def _reference_threshold(
    observed, position, rows, data, signal_mask, noise_mask, taper, s
):
    ed, _, factor = _levels(
        observed,
        signal_mask,
        noise_mask,
        taper,
        s["minimum_signal_energy"],
    )
    wn = _weights(noise_mask, taper)
    ref = wn * observed[noise_mask]
    values = []
    # Noise only: future observations calibrate a fixed reference
    # threshold.
    # No arrival data are used to decide the reference's noise
    # threshold.
    start = position + 1
    stop = start + int(s["gate_calibration_records"])
    for row in rows[start:stop]:
        sample = wn * np.asarray(data[int(row.uw_idx)])[noise_mask]
        if (
            np.all(np.isfinite(sample))
            and float(sample @ sample) > s["minimum_signal_energy"]
        ):
            delta = sample - ref
            values.append(factor * float(delta @ delta) / ed)
    if values:
        typical = float(np.quantile(values, s["gate_noise_quantile"]))
    else:
        # No calibration pairs remain. Conservative independent-noise
        # fallback.
        _, en, _ = _levels(
            observed,
            signal_mask,
            noise_mask,
            taper,
            s["minimum_signal_energy"],
        )
        typical = s["gate_fallback_noise_multiplier"] * factor * en / ed
    return s["gate_noise_factor"] * typical, {
        "samples": len(values),
        "quantile": s["gate_noise_quantile"],
        "factor": s["gate_noise_factor"],
        "typical_noise_pair_misfit": typical,
        "calibration": (
            "first available noise windows; configured fallback multiplier"
            " otherwise"
        ),
        "fallback_multiplier": s["gate_fallback_noise_multiplier"],
    }


def gate_decision(
    reference,
    current,
    signal_mask,
    noise_mask,
    taper,
    threshold,
    objective,
    s,
):
    j = float(
        objective(
            reference,
            current,
            signal_mask,
            spectral_gamma=0.0,
            taper_fraction=taper,
        )["relative_l2"]
    )
    ed, _, factor = _levels(
        reference,
        signal_mask,
        noise_mask,
        taper,
        s["minimum_signal_energy"],
    )
    wn = _weights(noise_mask, taper)
    n0 = wn * reference[noise_mask]
    n1 = wn * current[noise_mask]
    if (
        not np.all(np.isfinite(n1))
        or float(n1 @ n1) <= s["minimum_signal_energy"]
    ):
        raise ValueError(
            "Current noise window is zero or nonfinite; cannot decide"
            " model reuse."
        )
    delta = n1 - n0
    pair = factor * float(delta @ delta) / ed
    # If noise grows, increase the threshold rather than interpreting it
    # as material change.
    effective = max(float(threshold), s["gate_noise_factor"] * pair)
    return j <= effective, {
        "data_reference_misfit": j,
        "noise_pair_misfit": pair,
        "calibrated_threshold": float(threshold),
        "effective_threshold": effective,
    }


def confirm_gate(state, decision, noise_compatible, settings):
    """A moderate exceedance must persist; a strong change updates
    immediately.
    """
    if not settings["gate_enabled"]:
        decision.update(
            gate_status="gate_disabled",
            gate_confirmation_count=0,
            will_optimize=True,
        )
        return False
    if noise_compatible:
        count = 0
        reuse = True
        status = "noise_compatible"
    else:
        count = int(state.get("gate_confirmation_count", 0)) + 1
        strong = (
            decision["data_reference_misfit"]
            >= settings["gate_strong_factor"]
            * decision["effective_threshold"]
        )
        confirmed = count >= int(settings["gate_confirm_records"])
        reuse = not (strong or confirmed)
        status = (
            "strong_change"
            if strong
            else (
                "confirmed_change"
                if confirmed
                else "awaiting_confirmation"
            )
        )
    state["gate_confirmation_count"] = count
    decision.update(
        gate_status=status,
        gate_confirmation_count=count,
        gate_confirm_records=int(settings["gate_confirm_records"]),
        gate_strong_factor=float(settings["gate_strong_factor"]),
        raw_noise_compatible=bool(noise_compatible),
        will_optimize=not reuse,
    )
    return reuse


def record_id(update_assembly, assembly, pair):
    # The workflow supports both records_na and mechanical Index
    # formats.
    value = deepcopy(assembly)
    update_assembly(assembly_dict=value, mech_data=pair)
    return int(value["rec_n"])


def plan_records(update_assembly, manifest, paired_rows, data, params):
    if params.get("_adaptive_preselection") is not None:
        return frozen_plan(update_assembly, manifest, paired_rows, params)
    s = settings(params)
    signal = manifest["signal_mask"]
    noise = manifest["noise_mask"]
    taper = float(params["local_objective_taper_fraction"])
    anchor = manifest["anchor"]
    ref_position = anchor
    ref = np.asarray(data[int(paired_rows[anchor].uw_idx)])
    threshold, _ = _reference_threshold(
        ref, anchor, paired_rows, data, signal, noise, taper, s
    )
    gate_state = {"gate_confirmation_count": 0}
    entries = {}
    rec_ids = {
        i: record_id(
            update_assembly,
            manifest["global_seed"]["assembly_dict"],
            paired_rows[i],
        )
        for i in range(anchor, len(paired_rows))
    }
    for position in range(anchor, len(paired_rows)):
        row = paired_rows[position]
        observed = np.asarray(data[int(row.uw_idx)])
        if not np.all(np.isfinite(observed[signal])):
            raise ValueError(
                f"Nonfinite selected waveform at position {position}; no"
                " independent jobs created."
            )
        decision = {}
        selected = True
        old_ref = ref_position
        if position != anchor:
            compatible, decision = gate_decision(
                ref,
                observed,
                signal,
                noise,
                taper,
                threshold,
                relative_waveform_objective,
                s,
            )
            selected = not confirm_gate(
                gate_state, decision, compatible, s
            )
            decision.update(
                reference_rec_n=rec_ids[old_ref],
                current_rec_n=rec_ids[position],
                reference_time_s=float(paired_rows[old_ref].time_s),
                current_time_s=float(row.time_s),
            )
        entries[position] = {
            "position": position,
            "selected": selected,
            "reference_position": old_ref,
            "decision": decision,
            "rec_n": rec_ids[position],
        }
        if selected:
            ref_position = position
            ref = observed
            gate_state["gate_confirmation_count"] = 0
            threshold, _ = _reference_threshold(
                ref, position, paired_rows, data, signal, noise, taper, s
            )
    return entries


def frozen_plan(update_assembly, manifest, paired_rows, params):
    """Consume the already-decided selection; do not gate the sparse
    list again.
    """
    f = params["_adaptive_preselection"]
    records = [
        record_id(
            update_assembly, manifest["global_seed"]["assembly_dict"], r
        )
        for r in paired_rows
    ]
    if (
        manifest["anchor"] != 0
        or records != f["selected_records"]
        or [int(r.uw_idx) for r in paired_rows] != f["selected_uw_indices"]
    ):
        raise ValueError(
            "Preselected rows do not match the frozen adaptive plan."
        )
    for key in ("signal_mask", "noise_mask"):
        if not np.array_equal(manifest[key], f[key]):
            raise ValueError("Adaptive preselection windows changed.")
    return {
        i: dict(
            position=i,
            selected=True,
            reference_position=max(0, i - 1),
            decision=deepcopy(e["decision"]),
            rec_n=records[i],
            original_preselection_position=int(e["position"]),
        )
        for i, e in enumerate(f["entries"])
    }


def is_independent(params):
    return enabled(params) and settings(params)["mode"] == "independent"


def annotate_global(
    row, paired_rows, waveform_metadata, stf, params, data
):
    if enabled(params):
        identity = resume_identity(
            paired_rows, waveform_metadata, stf, params, data
        )
        row["adaptive_resume_identity"] = identity
        return resume_fingerprint(identity)
