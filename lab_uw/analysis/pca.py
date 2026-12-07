"""Joint PCA of the saved native velocity and damping profiles."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ._results import (
    native_values, profile_matrices, profile_records, profile_status, record_axes,
    stress_extrema,
)


def analyze(results, output, *, t_start_s=11000.0, skip_initial=0,
            cycle_distance_s=20.0, stress_prominence_mpa=0.05, cmap="OrRd", dpi=300):
    from matplotlib import pyplot as plt

    usable, unavailable = profile_records(results, require_coordinate=True)
    if skip_initial < 0:
        raise ValueError("--skip-initial must be nonnegative.")
    if t_start_s is not None:
        usable = [row for row in usable if float(row["acquisition_time_s"]) >= t_start_s]
    usable = usable[skip_initial:]
    if len(usable) < 3:
        raise ValueError("PCA needs at least three usable profile records after the cut.")
    cut_tag = (
        f"skip{skip_initial}" if t_start_s is None
        else f"from_{t_start_s:.1f}s_skip{skip_initial}"
    )
    t, tau = record_axes(usable)
    V1, D1, V2, D2 = profile_matrices(usable)
    eta1, eta2 = (np.asarray(native_values(usable[0], g)[0], float) for g in (1, 2))
    # Full state vector:
    # [G1 velocity, G1 damping, G2 velocity, G2 damping]
    X = np.hstack([V1, D1, V2, D2])

    scaler = StandardScaler()
    Xz = scaler.fit_transform(X)

    pca = PCA(n_components=3)
    PC = pca.fit_transform(Xz)
    variance = pca.explained_variance_ratio_
    main_peak_idx, mins, maxs = stress_extrema(
        t, tau, cycle_distance_s, stress_prominence_mpa
    )
    if len(mins) == 0:
        raise ValueError(
            "No post-peak stress minima found. "
            "Try lowering --stress-prominence-mpa or --cycle-distance-s."
        )

    first_min_idx = int(mins[0])

    pre = np.arange(0, main_peak_idx + 1)
    transition = np.arange(main_peak_idx, first_min_idx + 1)
    stickslip = np.arange(first_min_idx, len(t))

    ss_mins = mins
    ss_maxs = maxs[maxs > first_min_idx]

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / f"pca_state_{cut_tag}.npz", time_s=t, stress_mpa=tau,
        eta1=eta1, eta2=eta2, velocity1=V1, damping1=D1, velocity2=V2, damping2=D2,
        standardized=Xz, scores=PC, variance_ratio=variance,
        feature_mean=scaler.mean_, feature_scale=scaler.scale_, components=pca.components_,
        peak=main_peak_idx, onset=first_min_idx, minima=ss_mins, maxima=ss_maxs,
        record=[str(row.get("rec_n", "")) for row in usable],
        profile_status=[profile_status(row) for row in usable],
        unavailable_record=[str(record) for record in unavailable],
    )
    print("PCA explained variance (%):", variance * 100)

    def savefig(fig, stem):
        path = output / f"{stem}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")

    def plot_profiles_for_gouge(gouge_label, eta, V, D, stem):
        fig, axes = plt.subplots(
            2, 1,
            figsize=(16, 11),
            sharex=True,
            constrained_layout=True,
        )

        panels = [
            (V, f"{gouge_label}: velocity evolution + shear stress", "Velocity (cm/µs)"),
            (D, f"{gouge_label}: damping evolution + shear stress", "Damping (cm²/µs)"),
        ]

        for ax, (arr, title, cbar_label) in zip(axes, panels):
            im = ax.pcolormesh(
                t,
                eta,
                arr.T,
                shading="auto",
                cmap=cmap,
            )

            ax.set_title(title, pad=12)
            ax.set_ylabel("Normalized gouge coordinate η")
            ax.grid(False, linestyle="--", linewidth=0.8, alpha=0.35)

            cbar = fig.colorbar(im, ax=ax, pad=0.012)
            cbar.set_label(cbar_label)
            cbar.ax.tick_params(labelsize=14)

            ax2 = ax.twinx()
            ax2.plot(t, tau, color="black", linewidth=2.2, label="Shear stress")
            ax2.set_ylabel("Shear stress (MPa)")
            ax2.set_ylim(tau.min() - 0.2, tau.max() + 0.2)
            ax2.tick_params(axis="y", labelsize=15)

        axes[-1].set_xlabel("Acquisition time (s)")

        savefig(fig, stem)

    with plt.rc_context({
    "font.size": 16,
    "axes.titlesize": 22,
    "axes.labelsize": 20,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
    "figure.titlesize": 24,
}):
        plot_profiles_for_gouge(
            "Gouge 1",
            eta1,
            V1,
            D1,
            f"gouge1_velocity_damping_vs_stress_{cmap}_{cut_tag}",
        )

        plot_profiles_for_gouge(
            "Gouge 2",
            eta2,
            V2,
            D2,
            f"gouge2_velocity_damping_vs_stress_{cmap}_{cut_tag}",
        )

        fig, ax = plt.subplots(figsize=(12.5, 9.5))

        # Continuity line
        ax.plot(
            PC[:, 0],
            PC[:, 1],
            color="0.72",
            linewidth=1.1,
            alpha=0.60,
            zorder=1,
        )

        # Phase clouds
        ax.scatter(
            PC[pre, 0],
            PC[pre, 1],
            s=12,
            c="#2c7fb8",
            edgecolor="none",
            alpha=0.70,
            label="Elastic loading up to main peak",
            zorder=2,
        )

        ax.scatter(
            PC[transition, 0],
            PC[transition, 1],
            s=22,
            c="#fdae61",
            edgecolor="none",
            alpha=0.85,
            label="Post-peak transition",
            zorder=3,
        )

        ax.scatter(
            PC[stickslip, 0],
            PC[stickslip, 1],
            s=12,
            c="#1a9850",
            edgecolor="none",
            alpha=0.70,
            label="Stick-slip regime",
            zorder=2,
        )

        # Main stress peak
        ax.scatter(
            PC[main_peak_idx, 0],
            PC[main_peak_idx, 1],
            s=420,
            marker="*",
            c="#d7191c",
            edgecolor="black",
            linewidth=1.0,
            label="Main stress peak",
            zorder=6,
        )

        # Onset marker
        ax.scatter(
            PC[first_min_idx, 0],
            PC[first_min_idx, 1],
            s=210,
            marker="D",
            c="#984ea3",
            edgecolor="black",
            linewidth=0.9,
            label="Onset of stick-slip",
            zorder=6,
        )

        # Stick-slip stress maxima
        if len(ss_maxs) > 0:
            ax.scatter(
                PC[ss_maxs, 0],
                PC[ss_maxs, 1],
                s=140,
                marker="^",
                c="#e41a1c",
                edgecolor="black",
                linewidth=0.8,
                label="Stick-slip stress maxima",
                zorder=5,
            )

        # Stick-slip stress minima
        if len(ss_mins) > 0:
            ax.scatter(
                PC[ss_mins, 0],
                PC[ss_mins, 1],
                s=140,
                marker="v",
                c="#377eb8",
                edgecolor="black",
                linewidth=0.8,
                label="Stick-slip stress minima",
                zorder=5,
            )

        # Direction arrows in post-peak transition
        step = max(1, len(transition) // 7)

        for j in transition[::step]:
            if j + 1 <= transition[-1]:
                ax.annotate(
                    "",
                    xy=(PC[j + 1, 0], PC[j + 1, 1]),
                    xytext=(PC[j, 0], PC[j, 1]),
                    arrowprops=dict(
                        arrowstyle="->",
                        color="black",
                        lw=1.6,
                        alpha=0.75,
                    ),
                    zorder=7,
                )

        # Direct labels
        ax.text(
            np.median(PC[pre, 0]),
            np.median(PC[pre, 1]),
            "elastic\nloading",
            fontsize=18,
            weight="bold",
            color="#1f5f8b",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#2c7fb8",
                alpha=0.85,
            ),
            zorder=8,
        )

        ax.text(
            np.mean(PC[transition, 0]),
            np.mean(PC[transition, 1]),
            "post-peak\ntransition",
            fontsize=18,
            weight="bold",
            color="#9b4d00",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#fdae61",
                alpha=0.88,
            ),
            zorder=8,
        )

        ax.text(
            np.median(PC[stickslip, 0]),
            np.median(PC[stickslip, 1]),
            "stick-slip\ncycles",
            fontsize=18,
            weight="bold",
            color="#136d37",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#1a9850",
                alpha=0.86,
            ),
            zorder=8,
        )

        ax.set_xlabel(f"PC1 ({variance[0] * 100:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({variance[1] * 100:.1f}% variance)")
        ax.set_title("Viscoelastic-state trajectory from velocity and damping profiles")

        ax.grid(False, linestyle="--", linewidth=0.8, alpha=0.35)

        for spine in ax.spines.values():
            spine.set_linewidth(1.4)

        legend = ax.legend(
            loc="best",
            frameon=True,
            framealpha=0.94,
            borderpad=0.8,
            labelspacing=0.6,
            handletextpad=0.6,
        )

        legend.get_frame().set_edgecolor("0.25")
        legend.get_frame().set_linewidth(1.0)

        fig.tight_layout()
        savefig(fig, f"pca_viscoelastic_state_trajectory_{cut_tag}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab_uw.analysis pca", description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    cut = parser.add_mutually_exclusive_group()
    cut.add_argument("--t-start-s", type=float, default=11000.0)
    cut.add_argument("--all-times", dest="t_start_s", action="store_const", const=None)
    parser.add_argument("--skip-initial", type=int, default=0)
    parser.add_argument("--cycle-distance-s", type=float, default=20.0)
    parser.add_argument("--stress-prominence-mpa", type=float, default=0.05)
    parser.add_argument("--cmap", default="OrRd")
    parser.add_argument("--dpi", type=int, default=300)
    analyze(**vars(parser.parse_args(argv)))
