"""Integral gouge operators and ODE stress diagnostics from saved profiles."""

import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

from ._results import (
    first_available_key, profile_matrices, profile_records, profile_status,
    record_axes, stress_extrema, thickness_candidates,
)


DELTA_EXT_KEY_CANDIDATES = [
    "delta_ext",
    "external_displacement",
    "actuator_displacement",
    "load_point_displacement",
    "lp_displacement",
    "shear_displacement",
    "shear_disp",
    "displacement_um",
    "displacement_mm",
    "slip_um",
    "slip_mm",
]


def infer_displacement_unit_from_key(key):
    lk = key.lower()
    if "um" in lk or "micron" in lk:
        return "um"
    if "mm" in lk:
        return "mm"
    if "cm" in lk:
        return "cm"
    return "cm"


def convert_disp_to_cm(x, unit):
    if unit == "auto":
        raise ValueError("auto should be resolved before conversion.")
    if unit == "cm":
        return x
    if unit == "mm":
        return x * 0.1
    if unit == "um":
        return x * 1e-4
    raise ValueError(f"Unknown displacement unit: {unit}")


def safe_gradient(y, t, smooth_window, smooth_poly):
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)

    if len(y) >= smooth_window:
        window = smooth_window
        if window % 2 == 0:
            window += 1
        if window >= len(y):
            window = len(y) - 1 if (len(y) - 1) % 2 == 1 else len(y) - 2
        if window >= smooth_poly + 2:
            y = savgol_filter(y, window_length=window, polyorder=smooth_poly, axis=0)

    return np.gradient(y, t, axis=0)


def compute_J_for_one_gouge(t, velocity, damping, thickness_cm, *,
                            smooth_window=101, smooth_poly=3):
    """
    velocity: (nt, nz), cm/us
    damping:  (nt, nz), cm^2/us
    thickness_cm: (nt,), cm

    Convert fast-time units to seconds before forming the density-normalized
    modulus mu = V² and the kinematic damping nu. Integrate 1/mu, nu/mu²
    and nu*(dmu/dt)/mu³ over thickness for J0, J1 and J2, respectively.
    """
    V_cm_per_us = np.asarray(velocity, dtype=float)
    nu_cm2_per_us = np.asarray(damping, dtype=float)

    V = V_cm_per_us * 1e6        # cm/s
    nu = nu_cm2_per_us * 1e6     # cm^2/s

    mu = V**2                    # cm^2/s^2
    h = np.asarray(thickness_cm, dtype=float)

    # normalized coordinate eta, assumed uniform through gouge
    nz = V.shape[1]
    eta = np.linspace(0.0, 1.0, nz)

    dmu_dt = safe_gradient(mu, t, smooth_window, smooth_poly)

    J0 = np.empty(len(t))
    J1 = np.empty(len(t))
    J2 = np.empty(len(t))

    for i in range(len(t)):
        z = eta * h[i]
        J0[i] = np.trapezoid(1.0 / mu[i], z)
        J1[i] = np.trapezoid(nu[i] / mu[i]**2, z)
        J2[i] = np.trapezoid(nu[i] * dmu_dt[i] / mu[i]**3, z)

    return J0, J1, J2


def get_thickness(records, gouge):
    key = first_available_key(records, thickness_candidates(gouge, legacy_first=True))
    if key is None:
        raise ValueError(f"No thickness key found for gouge {gouge}.")
    return np.asarray([row[key] for row in records], float), key


def analyze(results, output, *, gouge="both_series", smooth_window=101, smooth_poly=3,
            cycle_distance_s=20.0, stress_prominence_mpa=0.05, log_phase=False,
            displacement_key=None, displacement_unit="auto", loading_rate_cm_s=None,
            initial_displacement_cm=0.0, stiffness_mpa_per_cm=None,
            stiffness_window="pre_peak", dpi=300):
    from matplotlib import pyplot as plt

    if smooth_window < 1 or smooth_poly < 0:
        raise ValueError("Smoothing window must be positive and polynomial order nonnegative.")
    if stiffness_mpa_per_cm is not None and (
        not np.isfinite(stiffness_mpa_per_cm) or stiffness_mpa_per_cm <= 0
    ):
        raise ValueError("Stiffness must be finite and positive.")
    records, unavailable = profile_records(results)
    t, tau_obs = record_axes(records)
    if len(t) < 2:
        raise ValueError("Mechanics needs at least two usable profile records.")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Mechanics needs finite, strictly increasing times for derivatives and the ODE.")
    V1, D1, V2, D2 = profile_matrices(records)
    h1, h1_key = get_thickness(records, 1)
    h2, h2_key = get_thickness(records, 2)
    smoothing = dict(smooth_window=smooth_window, smooth_poly=smooth_poly)
    print(f"Thickness fields: {h1_key}, {h2_key}")
    J0_1, J1_1, J2_1 = compute_J_for_one_gouge(t, V1, D1, h1, **smoothing)
    J0_2, J1_2, J2_2 = compute_J_for_one_gouge(t, V2, D2, h2, **smoothing)

    if gouge == "gouge_1":
        J0, J1, J2 = J0_1, J1_1, J2_1
        mode_label = "Gouge 1"
    elif gouge == "gouge_2":
        J0, J1, J2 = J0_2, J1_2, J2_2
        mode_label = "Gouge 2"
    elif gouge == "both_series":
        # Double direct shear: two layers in series for displacement accommodation.
        # If both transmit the same macroscopic traction, compliances add.
        J0, J1, J2 = J0_1 + J0_2, J1_1 + J1_2, J2_1 + J2_2
        mode_label = "Gouge 1 + Gouge 2, series"
    else:
        raise ValueError(gouge)

    # Remove pathological values if any
    good = np.isfinite(J0) & np.isfinite(J1) & np.isfinite(J2) & (J1 != 0)
    if not np.all(good):
        print(f"Warning: dropping {np.sum(~good)} bad records")
        records = [row for row, keep in zip(records, good) if keep]
        t = t[good]
        tau_obs = tau_obs[good]
        J0, J1, J2 = J0[good], J1[good], J2[good]
        J0_1, J1_1, J2_1 = J0_1[good], J1_1[good], J2_1[good]
        J0_2, J1_2, J2_2 = J0_2[good], J1_2[good], J2_2[good]


    # ============================================================
    # STRESS MARKERS
    # ============================================================

    main_peak_idx, mins, maxs = stress_extrema(
        t, tau_obs, cycle_distance_s, stress_prominence_mpa
    )
    first_min_idx = int(mins[0]) if len(mins) else min(len(t) - 1, main_peak_idx + 1)

    pre = np.arange(0, main_peak_idx + 1)
    transition = np.arange(main_peak_idx, first_min_idx + 1)
    stickslip = np.arange(first_min_idx, len(t))


    # ============================================================
    # J0-J1 PHASE PLOT — RAW POSITIVE OPERATORS, NOT STANDARDIZED
    # ============================================================

    if loading_rate_cm_s is not None:
        if displacement_key is not None:
            raise ValueError("Choose saved displacement or an imposed loading ramp.")
        delta_ext_cm_raw = initial_displacement_cm + loading_rate_cm_s * (t - t[0])
        delta_key = "imposed_ramp"
        print(f"Using an imposed ramp of {loading_rate_cm_s:g} cm/s.")
    else:
        delta_key = displacement_key or first_available_key(records, DELTA_EXT_KEY_CANDIDATES)
        if delta_key is None:
            raise ValueError("No saved displacement found; specify --displacement-key or "
                             "--loading-rate-cm-s for an imposed ramp.")
        unit = (infer_displacement_unit_from_key(delta_key)
                if displacement_unit == "auto" else displacement_unit)
        raw = np.asarray([row[delta_key] for row in records], float)
        delta_ext_cm_raw = convert_disp_to_cm(raw, unit)
        print(f"Using displacement key {delta_key!r} in {unit}.")
    if delta_ext_cm_raw.shape != t.shape or not np.isfinite(delta_ext_cm_raw).all():
        raise ValueError("Displacement must have one finite value per usable record.")

    # The external relation implies:
    #   tau = K * (delta_ext - delta)
    # but delta is unobserved. The ODE also contains delta_ext.
    # We can fit K and an additive delta offset by minimizing ODE residual:
    #   d tau_obs/dt = A(t;K) tau_obs - delta_ext(t)/J1
    # with delta_ext -> delta_ext + c.
    #
    # For fixed K, c enters linearly. Here we do a coarse log scan over K and solve c.
    # This is only a calibration, not a proof.

    tau_dot_obs = safe_gradient(tau_obs, t, **smoothing)

    def window_mask_for_fit():
        if isinstance(stiffness_window, tuple):
            tmin, tmax = stiffness_window
            return (t >= tmin) & (t <= tmax)
        if stiffness_window == "pre_peak":
            return np.arange(len(t)) <= main_peak_idx
        if stiffness_window == "all":
            return np.ones(len(t), dtype=bool)
        raise ValueError(stiffness_window)

    fit_mask = window_mask_for_fit()
    fit_mask &= np.isfinite(tau_dot_obs) & np.isfinite(J0) & np.isfinite(J1) & np.isfinite(J2)
    if not fit_mask.any():
        raise ValueError("The stiffness window contains no usable records.")

    def residual_for_K_and_offset(K):
        # tau_dot = [(J0+J2)/J1 + 1/(J1*K)] tau - (delta_ext + c)/J1
        A_no_offset = ((J0 + J2) / J1 + 1.0 / (J1 * K)) * tau_obs - delta_ext_cm_raw / J1
        # residual = tau_dot_obs - A_no_offset + c/J1
        # solve for c in least squares: tau_dot_obs - A_no_offset = -c/J1
        y = tau_dot_obs[fit_mask] - A_no_offset[fit_mask]
        x = -1.0 / J1[fit_mask]
        c = np.sum(x * y) / np.sum(x * x)
        pred = A_no_offset[fit_mask] - c / J1[fit_mask]
        rmse = np.sqrt(np.mean((tau_dot_obs[fit_mask] - pred)**2))
        return rmse, c

    if stiffness_mpa_per_cm is None:
        # crude broad scan; adjust if needed
        K_grid = np.logspace(0, 8, 300)  # MPa/cm
        rmses = []
        offsets = []
        for K in K_grid:
            rmse, c = residual_for_K_and_offset(K)
            rmses.append(rmse)
            offsets.append(c)

        best = int(np.argmin(rmses))
        K_ext_tau = K_grid[best]
        delta_offset_cm = offsets[best]
        print(f"Fitted K_ext^tau = {K_ext_tau:.6g} MPa/cm")
        print(f"Fitted delta offset = {delta_offset_cm:.6g} cm")
    else:
        K_ext_tau = float(stiffness_mpa_per_cm)
        _, delta_offset_cm = residual_for_K_and_offset(K_ext_tau)
        print(f"Using provided K_ext^tau = {K_ext_tau:.6g} MPa/cm")
        print(f"Fitted delta offset = {delta_offset_cm:.6g} cm")

    delta_ext_cm = delta_ext_cm_raw + delta_offset_cm



    # Smooth/interpolate coefficients for the ODE.
    J0_fun = interp1d(t, J0, kind="linear", fill_value="extrapolate")
    J1_fun = interp1d(t, J1, kind="linear", fill_value="extrapolate")
    J2_fun = interp1d(t, J2, kind="linear", fill_value="extrapolate")
    delta_fun = interp1d(t, delta_ext_cm, kind="linear", fill_value="extrapolate")

    def rhs(tt, y):
        tau = y[0]
        j0 = float(J0_fun(tt))
        j1 = float(J1_fun(tt))
        j2 = float(J2_fun(tt))
        de = float(delta_fun(tt))

        return [
            ((j0 + j2) / j1 + 1.0 / (j1 * K_ext_tau)) * tau
            - de / j1
        ]

    sol = solve_ivp(
        rhs,
        t_span=(t[0], t[-1]),
        y0=[tau_obs[0]],
        t_eval=t,
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
    )

    tau_pred = np.full_like(t, np.nan, dtype=float)

    if sol.t.size >= 2:
        tau_pred[:] = np.interp(t, sol.t, sol.y[0], left=np.nan, right=np.nan)

    if not sol.success:
        print("ODE solver warning:", sol.message)
        if sol.t.size:
            print(f"Solver stopped at t={sol.t[-1]:.6f} s, requested final t={t[-1]:.6f} s")

    finite = np.isfinite(tau_pred)
    print(f"tau_pred finite fraction: {np.mean(finite):.3f}")

    if np.any(finite):
        print(f"tau_pred finite range: {np.nanmin(tau_pred):.3g}–{np.nanmax(tau_pred):.3g} MPa")

    # Avoid plotting numerical explosions.
    tau_pred_plot = tau_pred.copy()
    tau_pred_plot[np.abs(tau_pred_plot) > 1e4] = np.nan

    ode_rhs_obs = (
        ((J0 + J2) / J1 + 1.0 / (J1 * K_ext_tau)) * tau_obs
        - delta_ext_cm / J1
    )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "mechanics.npz", time_s=t, stress_mpa=tau_obs, stress_ode_mpa=tau_pred,
        stress_ode_plotted_mpa=tau_pred_plot, stress_derivative_mpa_s=tau_dot_obs,
        ode_rhs_mpa_s=ode_rhs_obs, J0=J0, J1=J1, J2=J2, J0_1=J0_1, J1_1=J1_1,
        J2_1=J2_1, J0_2=J0_2, J1_2=J1_2, J2_2=J2_2, peak=main_peak_idx,
        onset=first_min_idx, minima=mins, maxima=maxs, stiffness_mpa_per_cm=K_ext_tau,
        displacement_key=delta_key, displacement_cm=delta_ext_cm,
        raw_displacement_cm=delta_ext_cm_raw, displacement_offset_cm=delta_offset_cm,
        fit_mask=fit_mask, solver_success=sol.success,
        record=[str(row.get("rec_n", "")) for row in records],
        profile_status=[profile_status(row) for row in records],
        unavailable_record=[str(record) for record in unavailable],
    )

    def savefig(fig, stem):
        path = output / f"{stem}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")

    with plt.rc_context({
    "font.size": 16,
    "axes.titlesize": 22,
    "axes.labelsize": 20,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
}):
        fig, ax = plt.subplots(figsize=(12.5, 9.5))

        # Raw operator coordinates.
        # J0 = ∫ dz / μ
        # J1 = ∫ ν / μ² dz
        xJ = J0
        yJ = J1

        ax.plot(xJ, yJ, color="0.72", lw=1.0, alpha=0.6, zorder=1)

        ax.scatter(
            xJ[pre], yJ[pre],
            s=14, c="#2c7fb8", alpha=0.70,
            edgecolor="none",
            label="Elastic loading up to main peak",
            zorder=2,
        )

        ax.scatter(
            xJ[transition], yJ[transition],
            s=28, c="#fdae61", alpha=0.88,
            edgecolor="none",
            label="Post-peak transition",
            zorder=3,
        )

        ax.scatter(
            xJ[stickslip], yJ[stickslip],
            s=14, c="#1a9850", alpha=0.70,
            edgecolor="none",
            label="Stick-slip regime",
            zorder=2,
        )

        ax.scatter(
            xJ[main_peak_idx], yJ[main_peak_idx],
            s=420, marker="*",
            c="#d7191c", edgecolor="black", lw=1.0,
            label="Main stress peak",
            zorder=6,
        )

        ax.scatter(
            xJ[first_min_idx], yJ[first_min_idx],
            s=210, marker="D",
            c="#984ea3", edgecolor="black", lw=0.9,
            label="Onset of stick-slip",
            zorder=6,
        )

        if len(maxs):
            ax.scatter(
                xJ[maxs], yJ[maxs],
                s=140, marker="^",
                c="#e41a1c", edgecolor="black", lw=0.8,
                label="Stick-slip stress maxima",
                zorder=5,
            )

        if len(mins):
            ax.scatter(
                xJ[mins], yJ[mins],
                s=140, marker="v",
                c="#377eb8", edgecolor="black", lw=0.8,
                label="Stick-slip stress minima",
                zorder=5,
            )

        # Optional: if the dynamic range is too large, log axes preserve positivity
        # without destroying physical meaning.

        if log_phase:
            ax.set_xscale("log")
            ax.set_yscale("log")

        ax.set_xlabel(r"$J_0=\int dz/\mu$  [$\mu$s$^2$/cm]")
        ax.set_ylabel(r"$J_1=\int \nu\,dz/\mu^2$  [$\mu$s$^3$/cm]")
        ax.set_title(f"Reduced-operator phase trajectory: {mode_label}")

        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(frameon=True, framealpha=0.94)

        savefig(fig, "J0_J1_phase_trajectory_raw")


        fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=True, constrained_layout=True)

        for ax, Y, lab in zip(axes, [J0, J1, J2], ["$J_0$", "$J_1$", "$J_2$"]):
            ax.plot(t, Y, lw=1.5, label=lab)
            ax.axvline(t[main_peak_idx], color="k", ls="--", lw=1.0, alpha=0.7)
            ax.axvline(t[first_min_idx], color="k", ls=":", lw=1.2, alpha=0.7)
            ax.set_ylabel(lab)
            ax.grid(True, ls="--", alpha=0.35)

            ax2 = ax.twinx()
            ax2.plot(t, tau_obs, color="0.35", lw=1.0, alpha=0.55)
            ax2.set_ylabel("$\\tau_{obs}$ (MPa)")

        axes[-1].set_xlabel("Acquisition time (s)")
        fig.suptitle(f"Reduced operators versus observed shear stress: {mode_label}", y=1.02)

        savefig(fig, "J_operators_vs_stress")

        # ============================================================
        # EXTRACT DELTA_EXT
        # ============================================================

        fig, ax = plt.subplots(figsize=(15, 6))

        ax.plot(t, tau_obs, color="black", lw=2.2, label="observed shear stress")
        ax.plot(t, tau_pred_plot, lw=1.8, label="ODE prediction from $J_0,J_1,J_2$")

        ax.axvline(t[main_peak_idx], color="k", ls="--", lw=1.0, alpha=0.7, label="main peak")
        ax.axvline(t[first_min_idx], color="k", ls=":", lw=1.2, alpha=0.7, label="onset marker")

        ax.set_xlabel("Acquisition time (s)")
        ax.set_ylabel("Shear stress (MPa)")
        ax.set_title(f"Observed versus ODE-predicted shear stress: {mode_label}")
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(frameon=True)

        savefig(fig, "tau_observed_vs_ODE_prediction")





        fig, ax = plt.subplots(figsize=(15, 6))

        ax.plot(t, tau_dot_obs, color="black", lw=1.8, label=r"observed $\dot{\tau}$")
        ax.plot(t, ode_rhs_obs, lw=1.6, label=r"ODE RHS using observed $\tau$")

        ax.axvline(t[main_peak_idx], color="k", ls="--", lw=1.0, alpha=0.7)
        ax.axvline(t[first_min_idx], color="k", ls=":", lw=1.2, alpha=0.7)

        ax.set_xlabel("Acquisition time (s)")
        ax.set_ylabel(r"$\dot{\tau}$ (MPa/s)")
        ax.set_title("Differential-form test: observed stress derivative versus model RHS")
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(frameon=True)

        savefig(fig, "tau_dot_observed_vs_ODE_rhs")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab_uw.analysis mechanics", description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gouge", choices=("gouge_1", "gouge_2", "both_series"),
                        default="both_series")
    parser.add_argument("--smooth-window", type=int, default=101)
    parser.add_argument("--smooth-poly", type=int, default=3)
    parser.add_argument("--cycle-distance-s", type=float, default=20.0)
    parser.add_argument("--stress-prominence-mpa", type=float, default=0.05)
    parser.add_argument("--log-phase", action="store_true")
    displacement = parser.add_mutually_exclusive_group()
    displacement.add_argument("--displacement-key")
    displacement.add_argument("--loading-rate-cm-s", type=float)
    parser.add_argument("--displacement-unit", choices=("auto", "cm", "mm", "um"), default="auto")
    parser.add_argument("--initial-displacement-cm", type=float, default=0.0)
    parser.add_argument("--stiffness-mpa-per-cm", type=float)
    window = parser.add_mutually_exclusive_group()
    window.add_argument("--stiffness-window", choices=("pre_peak", "all"), default="pre_peak")
    window.add_argument("--stiffness-range-s", type=float, nargs=2)
    parser.add_argument("--dpi", type=int, default=300)
    options = vars(parser.parse_args(argv))
    time_range = options.pop("stiffness_range_s")
    if time_range is not None:
        options["stiffness_window"] = tuple(time_range)
    analyze(**options)
