"""Render the DDS local profile summary from prepared result rows."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _safe_float(x, default=np.nan) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _resample_1d(x, y, x_ref):
    """
    Interpolate y(x) onto x_ref. Outside: NaN.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_ref = np.asarray(x_ref, dtype=float)

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    out = np.full_like(x_ref, np.nan, dtype=float)
    inside = (x_ref >= x[0]) & (x_ref <= x[-1])
    if np.any(inside):
        out[inside] = np.interp(x_ref[inside], x, y)
    return out


def plot_gouge_layer_colormap_with_shear(
    rows,
    out_png: Path,
    *,
    layer: int,            # 1 or 2
    n_eta: int = 128,      # vertical resolution for the colormap
) -> None:

    # collect rows that have the required gouge payload
    key_eta = f"gouge_{layer}_eta"
    key_v = f"gouge_{layer}_velocity"
    key_d = f"gouge_{layer}_damping"

    rows2 = [
        row for row in rows
        if {"acquisition_time_s", "shear_stress_MPa", key_eta} <= row.keys()
        and row.get(key_v) is not None
    ]

    if not rows2:
        raise RuntimeError(
            f"No gouge_{layer} profile rows found for {out_png}."
        )

    # sort by acquisition time
    rows2.sort(key=lambda r: _safe_float(r["acquisition_time_s"]))

    t = np.array(
        [_safe_float(r["acquisition_time_s"]) for r in rows2], dtype=float,
    )
    shear = np.array(
        [_safe_float(r["shear_stress_MPa"]) for r in rows2], dtype=float,
    )

    # reference vertical coordinate: eta in [0,1]
    eta_ref = np.linspace(0.0, 1.0, n_eta, dtype=float)

    vel_mat = []
    damp_mat = []

    thickness_key = f"gouge_{layer}_thickness_cm"
    thickness_cm = np.array(
        [_safe_float(r.get(thickness_key)) for r in rows2], dtype=float,
    )

    for r in rows2:
        eta = np.asarray(r[key_eta], dtype=float)
        v = np.asarray(r[key_v], dtype=float)

        vel_mat.append(_resample_1d(eta, v, eta_ref))

        d = r.get(key_d, None)
        if d is None:
            damp_mat.append(np.full_like(eta_ref, np.nan, dtype=float))
        else:
            d = np.asarray(d, dtype=float)
            damp_mat.append(_resample_1d(eta, d, eta_ref))

    vel_mat = np.vstack(vel_mat)   # (nt, n_eta)
    damp_mat = np.vstack(damp_mat)

    # ---- Plot: 2 panels (velocity, damping), time on x, eta on y ----
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Velocity colormap
    ax = axes[0]
    im = ax.imshow(
        vel_mat.T,                         # transpose -> y=eta, x=time
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=[t[0], t[-1], eta_ref[0], eta_ref[-1]],
    )
    ax.set_ylabel("Gouge coordinate η (0→1)")
    ax.set_title(
        f"Gouge {layer}: velocity evolution (colormap) + shear stress (line)"
    )
    fig.colorbar(im, ax=ax, label="Velocity (cm/µs)")

    ax_s = ax.twinx()
    ax_s.plot(t, shear)
    ax_s.set_ylabel("Shear stress (MPa)")
    ax.grid(True, linestyle="--", linewidth=0.5)

    # Damping colormap
    ax = axes[1]
    im = ax.imshow(
        damp_mat.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=[t[0], t[-1], eta_ref[0], eta_ref[-1]],
    )
    ax.set_xlabel("Acquisition time (s)")
    ax.set_ylabel("Gouge coordinate η (0→1)")
    ax.set_title(
        f"Gouge {layer}: damping evolution (colormap) + shear stress (line)"
    )
    fig.colorbar(im, ax=ax, label="Damping (cm^2/µs)")

    ax_s = ax.twinx()
    ax_s.plot(t, shear)
    ax_s.set_ylabel("Shear stress (MPa)")
    ax.grid(True, linestyle="--", linewidth=0.5)

    # Optional: annotate thickness evolution (not as axis, but as info)
    if np.isfinite(thickness_cm).any():
        # show min/max thickness in figure footer
        th_ok = thickness_cm[np.isfinite(thickness_cm)]
        fig.text(
            0.01, 0.01,
            f"Thickness (cm) over plotted records: min={th_ok.min():.3f}, "
            f"max={th_ok.max():.3f}. Colormap y-axis uses normalized η; "
            "thickness shrink is encoded in the saved thickness values.",
            fontsize=9
        )

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_shear_and_avg_velocity(rows, out_png: Path) -> None:
    rows = [
        row for row in rows
        if {"acquisition_time_s", "shear_stress_MPa",
            "avg_gouge_velocity"} <= row.keys()
    ]
    if not rows:
        raise RuntimeError("No local velocity rows found in pickle.")
    rows.sort(key=lambda r: _safe_float(r["acquisition_time_s"]))
    t = np.array([_safe_float(r["acquisition_time_s"]) for r in rows])
    shear = np.array([_safe_float(r["shear_stress_MPa"]) for r in rows])
    mean = np.array([1e4 * _safe_float(r["avg_gouge_velocity"]) for r in rows])
    kin = np.array(
        [_safe_float(r.get("kinematic_velocity_m_s")) for r in rows],
    )
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    ax1.plot(t, shear, color="tab:orange", label="Shear stress")
    ax2.plot(
        t, mean, "--", color="0.6",
        label="Arithmetic mean of model parameters",
    )
    ax2.plot(
        t, kin, color="tab:blue", marker=".",
        label="Arrival-equivalent gouge velocity",
    )
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Shear stress (MPa)")
    ax2.set_ylabel("Gouge velocity [m/s]")
    ax2.legend(loc="best")
    if not np.isfinite(kin).any():
        ax2.set_title("Kinematic velocity unavailable in saved records")
    ax1.grid(True, which="both", linestyle="--", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _common_x_ref(rows_with_profiles, *, dx_target=None):
    """
    Build a common physical x-axis (cm).
    Strategy: use the earliest (typically largest) domain as reference.
    If later grids shrink, we will fill outside-domain with NaNs.
    """
    # Sort by time
    rows_sorted = sorted(
        rows_with_profiles, key=lambda r: _safe_float(r["acquisition_time_s"]),
    )
    x0 = np.asarray(rows_sorted[0]["x_axis_cm"], dtype=float)

    if dx_target is None:
        # estimate dx from first axis
        if x0.size < 2:
            raise ValueError("x_axis_cm too short to infer dx.")
        dx_target = float(np.median(np.diff(x0)))

    # Build uniform reference axis spanning the first record
    return np.arange(
        x0.min(), x0.max() + 0.5 * dx_target, dx_target, dtype=float,
    )


def plot_profile_evolution(
    rows,
    out_vel_png: Path,
    out_damp_png: Path,
) -> None:

    # Keep only rows that contain profiles and x axis
    prof_rows = [
        row for row in rows
        if row.get("velocity_profile") is not None
        and row.get("x_axis_cm") is not None
        and "acquisition_time_s" in row
    ]

    if not prof_rows:
        raise RuntimeError("No rows with velocity_profile and x_axis_cm.")

    prof_rows.sort(key=lambda r: _safe_float(r["acquisition_time_s"]))

    # Common physical x reference (cm)
    x_ref = _common_x_ref(prof_rows)

    # Build matrices
    t = np.array(
        [_safe_float(r["acquisition_time_s"]) for r in prof_rows], dtype=float,
    )

    vel_mat = []
    damp_mat = []
    have_damp = True

    for r in prof_rows:
        x = np.asarray(r["x_axis_cm"], dtype=float)
        v = np.asarray(r["velocity_profile"], dtype=float)
        vel_mat.append(_resample_1d(x, v, x_ref))

        d = r.get("damping_profile", None)
        if d is None:
            have_damp = False
        else:
            d = np.asarray(d, dtype=float)
            damp_mat.append(_resample_1d(x, d, x_ref))

    vel_mat = np.vstack(vel_mat)  # shape: (nt, nx_ref)

    # ---- Velocity heatmap ----
    fig, ax = plt.subplots()
    im = ax.imshow(
        vel_mat,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=[x_ref[0], x_ref[-1], t[0], t[-1]],
    )
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("Time (s)")
    ax.set_title("Velocity profile evolution")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_vel_png, dpi=200)
    plt.close(fig)

    # ---- Damping heatmap (if present) ----
    if have_damp and damp_mat:
        damp_mat = np.vstack(damp_mat)

        fig, ax = plt.subplots()
        im = ax.imshow(
            damp_mat,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            extent=[x_ref[0], x_ref[-1], t[0], t[-1]],
        )
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("Time (s)")
        ax.set_title("Damping profile evolution")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out_damp_png, dpi=200)
        plt.close(fig)


def plot_local_summary(rows, pkl_path: Path) -> None:
    out_g1 = pkl_path.with_name(
        pkl_path.stem + "_gouge1_profiles_vs_time_with_shear.png"
    )
    plot_gouge_layer_colormap_with_shear(rows, out_g1, layer=1)
    print(f"Saved: {out_g1}")

    out_g2 = pkl_path.with_name(
        pkl_path.stem + "_gouge2_profiles_vs_time_with_shear.png"
    )
    plot_gouge_layer_colormap_with_shear(rows, out_g2, layer=2)
    print(f"Saved: {out_g2}")

    out1 = pkl_path.with_name(
        pkl_path.stem + "_shear_and_vkin_vs_time.png"
    )
    plot_shear_and_avg_velocity(rows, out1)
    print(f"Saved: {out1}")

    out_vel = pkl_path.with_name(
        pkl_path.stem + "_velocity_profiles_vs_time.png"
    )
    out_dmp = pkl_path.with_name(
        pkl_path.stem + "_damping_profiles_vs_time.png"
    )
    plot_profile_evolution(rows, out_vel, out_dmp)
    print(f"Saved: {out_vel}")
    print(f"Saved: {out_dmp}")
