"""Plot material score profiles from DDS and multimodal searches."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from lab_uw.inversion.search_profiles import REVISION, make_profiles


def _axis_scale(axis, values, which):
    setter = axis.set_xscale if which == "x" else axis.set_yscale
    if np.min(values) > 0:
        setter("log")
    elif np.any(values > 0):
        setter(
            "symlog",
            linthresh=float(np.min(values[values > 0])) / 2,
            linscale=0.6,
        )


def _save_rows(rows, path):
    keys = list(
        dict.fromkeys(
            k for r in rows for k in r if np.isscalar(r[k]) or r[k] is None
        )
    )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in keys})


def _save_figure(fig, path, **kwargs):
    """Publish a complete figure atomically, including during live
    inspection.
    """
    buffer = io.BytesIO()
    fig.savefig(buffer, format=path.suffix[1:], **kwargs)
    payload = buffer.getvalue()
    if path.suffix == ".png" and not payload.endswith(
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    ):
        raise OSError("Incomplete PNG render.")
    descriptor, name = tempfile.mkstemp(
        prefix="." + path.name + ".", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def plot_material_maps(
    results,
    *,
    metric_key,
    metric_label,
    output_path,
    elastic_only=False,
    scale_policy="not_recorded",
    context_label="",
):
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows, best, profiles, native = make_profiles(results, metric_key)
    stem = output_path.with_suffix("")
    _save_rows(rows, stem.with_name(stem.name + "_candidates_moduli.csv"))
    if not profiles:
        # A diagnostic must not abort a valid one-candidate/one-variable
        # search.
        fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
        variables = [
            k
            for k in ["rho_kg_m3", "modulus_Pa", "viscosity_Pa_s"]
            if len({r[k] for r in rows}) > 1
        ]
        if variables:
            key = variables[0]
            ordered = sorted(rows, key=lambda r: r[key])
            axis.plot(
                [r[key] for r in ordered],
                [
                    float(r[metric_key]) - float(best[metric_key])
                    for r in ordered
                ],
                "o-",
            )
            _axis_scale(axis, np.array([r[key] for r in ordered]), "x")
            axis.set(xlabel=key, ylabel="Punteggio − minimo")
        else:
            axis.axis("off")
            axis.text(
                0.5,
                0.5,
                "Un solo candidato: nessun piano di ricerca"
                f" 2D.\nρ={best['rho_kg_m3']:.6g} kg/m³;"
                f" M={best['modulus_Pa']:.6g} Pa;"
                f" η={best['viscosity_Pa_s']:.6g} Pa"
                f" s\nPunteggio={float(best[metric_key]):.6g}",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set_title(
            f'{context_label + ": " if context_label else ""}{metric_label}:'
            " ricerca con meno di due dimensioni libere"
        )
        _save_figure(fig, output_path, dpi=180)
        _save_figure(fig, output_path.with_suffix(".pdf"))
        plt.close(fig)
        metadata = dict(
            revision=REVISION,
            metric=metric_key,
            amplitude_scale_policy=scale_policy,
            reference_minimum=float(best[metric_key]),
            profiles=[],
            status="fewer_than_two_varying_coordinates",
            native_grid_shape=list(native.grid.shape),
            confidence_intervals=False,
        )
        stem.with_name(stem.name + "_moduli_profiles.json").write_text(
            json.dumps(metadata, indent=2)
        )
        np.savez_compressed(
            stem.with_name(stem.name + "_moduli_profiles.npz"),
            candidate_score=np.array([float(r[metric_key]) for r in rows]),
        )
        return metadata
    positive = np.concatenate(
        [
            p["delta"][np.isfinite(p["delta"]) & (p["delta"] > 1.0e-14)]
            for p in profiles
        ]
    )
    vmax = float(np.max(positive)) if len(positive) else 1.0
    linear_width = (
        max(float(np.percentile(positive, 5)), vmax * 1.0e-6)
        if len(positive)
        else 1.0
    )
    norm = SymLogNorm(linthresh=linear_width, vmin=0.0, vmax=vmax, base=10)
    titles = {
        "rho_M": r"$\min_{\eta}\,J(\rho,M,\eta)$",
        "rho_eta": r"$\min_{M}\,J(\rho,M,\eta)$",
        "M_eta": r"$\min_{\rho}\,J(\rho,M,\eta)$",
    }
    labels = {
        "modulus_Pa": r"Modulo $M$ [Pa]",
        "viscosity_Pa_s": r"Viscosità $\eta$ [Pa s]",
        "rho_kg_m3": r"Densità $\rho$ [kg/m³]",
    }
    fig, axes = plt.subplots(
        1,
        len(profiles),
        figsize=(5.2 * len(profiles), 5.0),
        squeeze=False,
        constrained_layout=True,
    )
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#d9d9d9")
    levels = (
        np.geomspace(max(linear_width, vmax * 1.0e-6), vmax, 7)
        if vmax > linear_width
        else []
    )
    for axis, p in zip(axes.flat, profiles):
        axis.set_facecolor("#d9d9d9")
        image = axis.pcolormesh(
            p["x"],
            p["y"],
            np.ma.masked_invalid(p["delta"]),
            shading="auto",
            cmap=cmap,
            norm=norm,
            rasterized=True,
        )
        if len(levels) > 1 and np.count_nonzero(np.isfinite(p["delta"])) > 4:
            axis.contour(
                p["x"],
                p["y"],
                np.ma.masked_invalid(p["delta"]),
                levels=levels,
                colors="white",
                linewidths=0.45,
                alpha=0.65,
            )
        _axis_scale(axis, p["x"], "x")
        _axis_scale(axis, p["y"], "y")
        axis.set_xlim(p["x"][0], p["x"][-1])
        axis.set_ylim(p["y"][0], p["y"][-1])
        axis.scatter(
            best[p["x_key"]],
            best[p["y_key"]],
            marker="*",
            s=125,
            c="white",
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
        )
        minima = [
            min(
                (
                    r
                    for r in rows
                    if r["gouge_density_g_cm3"] == density
                    and np.isfinite(float(r[metric_key]))
                ),
                key=lambda r: float(r[metric_key]),
            )
            for density in native.axes[0]
            if any(
                r["gouge_density_g_cm3"] == density
                and np.isfinite(float(r[metric_key]))
                for r in rows
            )
        ]
        axis.scatter(
            [r[p["x_key"]] for r in minima],
            [r[p["y_key"]] for r in minima],
            marker="o",
            s=14,
            c="none",
            edgecolors="black",
            linewidths=0.6,
            zorder=4,
            label="Minimi campionati a ρ fissata",
        )
        # Reference paths preserve bulk k; they are not fitted Hessian
        # eigenvectors.
        x = p["x"]
        if p["name"] == "rho_M":
            y = x / (best["velocity_m_s"] ** 2)
        elif p["name"] == "rho_eta":
            y = (
                x / best["nu_m2_s"]
                if best["nu_m2_s"] > 0
                else np.full_like(x, np.nan)
            )
        else:
            y = x * (best["viscosity_Pa_s"] / best["modulus_Pa"])
        keep = (y >= p["y"][0]) & (y <= p["y"][-1])
        if np.count_nonzero(keep) > 1:
            axis.plot(
                x[keep],
                y[keep],
                "--",
                c="#e9553b",
                lw=1.5,
                label="Scala comune di ρ, M, η",
            )
        axis.legend(fontsize=7, loc="best", framealpha=0.85)
        axis.set(
            xlabel=labels[p["x_key"]],
            ylabel=labels[p["y_key"]],
            title=titles[p["name"]],
        )
        axis.grid(alpha=0.12)
    diagnostic = metric_key == "spectral_shape_distance"
    color_label = (
        r"$\Delta D_f=D_f-D_{f,\min}$"
        if diagnostic
        else r"$\Delta J=J-J_{\min}$"
    )
    fig.colorbar(
        image,
        ax=list(axes.flat),
        label=color_label + " (scala log oltre la zona lineare)",
        shrink=0.88,
    )
    label = (
        "Omogeneo elastico (η=0)" if elastic_only else "Omogeneo Kelvin–Voigt"
    )
    fig.suptitle(
        f'{context_label + ": " if context_label else ""}{label} ·'
        f' {metric_label}\n{"D_f" if diagnostic else "J"} minimo campionato ='
        f" {float(best[metric_key]):.6g}; ampiezza: {scale_policy}",
        fontsize=12,
    )
    fig.supxlabel(
        "Minimo sui nodi del parametro escluso; interpolazione nella griglia"
        " originaria. Grigio: fuori supporto.",
        fontsize=9,
    )
    _save_figure(fig, output_path, dpi=180)
    _save_figure(fig, output_path.with_suffix(".pdf"))
    plt.close(fig)
    arrays = {}
    for p in profiles:
        for key in [
            "x",
            "y",
            "score",
            "delta",
            "nuisance_at_min",
            "support_count",
        ]:
            arrays[p["name"] + "_" + key] = p[key]
    np.savez_compressed(
        stem.with_name(stem.name + "_moduli_profiles.npz"), **arrays
    )
    metadata = dict(
        revision=REVISION,
        metric=metric_key,
        metric_label=metric_label,
        amplitude_scale_policy=scale_policy,
        context_label=context_label,
        reference_minimum=float(best[metric_key]),
        best={
            k: float(best[k])
            for k in [
                "rho_kg_m3",
                "velocity_m_s",
                "nu_m2_s",
                "modulus_Pa",
                "viscosity_Pa_s",
            ]
        },
        native_grid_shape=list(native.grid.shape),
        evaluated_nodes=int(np.count_nonzero(np.isfinite(native.grid))),
        interpolation=(
            "linear in native rho_g_cm3,v_cm_us,nu_cm2_us; no extrapolation;"
            " missing cells masked"
        ),
        profiling=(
            "min over original nuisance samples, not a continuous new forward"
            " optimization"
        ),
        display_axes=(
            "log positive coordinates; symlog includes actual eta=0 without"
            " replacing it"
        ),
        color_linear_width=linear_width,
        confidence_intervals=False,
        warning=(
            "Contour levels are score differences, not statistical confidence"
            " thresholds. Finite search bounds and changing nuisance coverage"
            " can truncate valleys."
        ),
        profiles=[
            {
                k: v
                for k, v in p.items()
                if k in [
                    "name",
                    "x_key",
                    "y_key",
                    "nuisance_key",
                    "nuisance_total",
                ]
            }
            for p in profiles
        ],
    )
    stem.with_name(stem.name + "_moduli_profiles.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return metadata


def plot_teeth_maps(rows, outdir, mode=None, context_label=""):
    """Keep Poisson fixed on each page: its effect in teeth is not a 1D
    modulus.
    """
    if mode is None:
        modes = {r.get("mode") for r in rows}
        if modes == {"_p"}:
            mode = 0
        elif modes == {"_s"}:
            mode = 1
        else:
            raise ValueError(
                "Cannot infer P/S polarization from bank results."
            )
    poissons = sorted({float(r["nu"]) for r in rows})
    outdir = Path(outdir)
    for index, poisson in enumerate(poissons):
        normalized = []
        for r in rows:
            if float(r["nu"]) != poisson:
                continue
            normalized.append(
                dict(
                    r,
                    gouge_density_g_cm3=float(r["rho"]),
                    gouge_velocity=float(r["cp" if mode == 0 else "cs"])
                    / 10.0,
                    gouge_damping=float(
                        r.get("damping_cm2_us", r.get("damping", 0.0))
                    ),
                    waveform_shape_misfit=float(r["misfit"]),
                    spectral_shape_distance=float(r["spectral_distance"]),
                )
            )
        suffix = "" if len(poissons) == 1 else f"_poisson_{index+1:02d}"
        elastic = all(r["gouge_damping"] == 0 for r in normalized)
        for metric, filename, label in [
            ("waveform_shape_misfit", "complete_misfit", "J globale"),
            (
                "spectral_shape_distance",
                "spectral_shape_distance",
                "Distanza spettrale",
            ),
        ]:
            plot_material_maps(
                normalized,
                metric_key=metric,
                metric_label=label,
                output_path=outdir / (filename + suffix + ".png"),
                elastic_only=elastic,
                scale_policy="profilata per candidato",
                context_label=(
                    f'{context_label + "; " if context_label else ""}'
                    f"Poisson={poisson:g}"
                ),
            )


def load_results(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as stream:
            raw = list(csv.DictReader(stream))
        rows = []
        for r in raw:
            row = {}
            for k, v in r.items():
                try:
                    row[k] = float(v)
                except (ValueError, TypeError):
                    row[k] = v
            rows.append(row)
        return rows
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as a:
            aliases = {
                "gouge_velocity": "gouge_velocity_list",
                "gouge_damping": "gouge_damping_list",
                "gouge_density_g_cm3": "gouge_density_list_g_cm3",
                "waveform_shape_misfit": "waveform_shape_misfit_list",
                "spectral_shape_distance": "spectral_shape_distance_list",
                "trace_scale": "trace_scale_list",
            }
            columns = {
                k: np.asarray(a[v]) for k, v in aliases.items() if v in a
            }
            if not all(k in columns for k in list(aliases)[:4]):
                raise ValueError(
                    "NPZ lacks the candidate density/velocity/damping/misfit"
                    " vectors."
                )
            n = len(columns["gouge_velocity"])
            if "poisson_list" in a:
                columns.update(
                    nu=np.asarray(a["poisson_list"]),
                    cp=np.asarray(a["cp_m_s_list"]) / 1000.0,
                    cs=np.asarray(a["cs_m_s_list"]) / 1000.0,
                    rho=columns["gouge_density_g_cm3"],
                    damping_cm2_us=columns["gouge_damping"],
                    misfit=columns["waveform_shape_misfit"],
                )
                if "spectral_shape_distance" in columns:
                    columns["spectral_distance"] = columns[
                        "spectral_shape_distance"
                    ]
            rows = [
                {k: float(v[i]) for k, v in columns.items()} for i in range(n)
            ]
            if "nu" in columns:
                is_p = np.allclose(
                    columns["gouge_velocity"] * 10,
                    columns["cp"],
                    rtol=1.0e-10,
                    atol=0.0,
                )
                is_s = np.allclose(
                    columns["gouge_velocity"] * 10,
                    columns["cs"],
                    rtol=1.0e-10,
                    atol=0.0,
                )
                if is_p != is_s:
                    for row in rows:
                        row["mode"] = "_p" if is_p else "_s"
            return rows
    raise ValueError("Use the saved candidate CSV or global_results.npz.")


def plot_velocity_contrast_search(
    results: list[dict[str, float]],
    output_path: Path,
) -> None:
    """Plot the contrast misfit and the corresponding constant-time
    pair.
    """

    ordered = sorted(results, key=lambda item: item["log_contrast"])
    delta = np.asarray([item["log_contrast"] for item in ordered])
    misfit = np.asarray([item["misfit"] for item in ordered])
    c1 = 1.0e4 * np.asarray([item["gouge_velocity_1"] for item in ordered])
    c2 = 1.0e4 * np.asarray([item["gouge_velocity_2"] for item in ordered])
    best = int(np.argmin(misfit))

    fig, (ax_misfit, ax_velocity) = plt.subplots(
        2,
        1,
        figsize=(8, 8),
        sharex=True,
        constrained_layout=True,
    )
    ax_misfit.plot(delta, misfit, marker="o")
    ax_misfit.scatter(delta[best], misfit[best], marker="*", s=140, zorder=3)
    ax_misfit.set_ylabel(r"Misfit ($J_\gamma$)")
    ax_misfit.grid(alpha=0.25)

    ax_velocity.plot(delta, c1, marker="o", label="gouge 1")
    ax_velocity.plot(delta, c2, marker="s", label="gouge 2")
    ax_velocity.set_xlabel(r"Log-contrast $\delta$")
    ax_velocity.set_ylabel("Velocity [m/s]")
    ax_velocity.grid(alpha=0.25)
    ax_velocity.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_gouge_thickness_search(
    results: list[dict[str, float]],
    output_path: Path,
) -> None:
    """Plot misfit and the two layer widths at fixed total thickness."""

    ordered = sorted(results, key=lambda item: item["thickness_offset_mm"])
    offsets = np.asarray([item["thickness_offset_mm"] for item in ordered])
    misfit = np.asarray([item["misfit"] for item in ordered])
    h1_mm = 10.0 * np.asarray(
        [item["gouge_thickness_1_cm"] for item in ordered]
    )
    h2_mm = 10.0 * np.asarray(
        [item["gouge_thickness_2_cm"] for item in ordered]
    )
    best = int(np.argmin(misfit))

    spectral_distance = np.asarray(
        [item["spectral_shape_distance"] for item in ordered]
    )
    best_spectral = int(np.argmin(spectral_distance))
    fig, (ax_misfit, ax_spectral, ax_thickness) = plt.subplots(
        3,
        1,
        figsize=(8, 10),
        sharex=True,
        constrained_layout=True,
    )
    ax_misfit.plot(offsets, misfit, marker="o")
    ax_misfit.scatter(offsets[best], misfit[best], marker="*", s=140, zorder=3)
    ax_misfit.set_ylabel(r"Misfit ($J_\gamma$)")
    ax_misfit.grid(alpha=0.25)

    ax_spectral.plot(
        offsets, spectral_distance, marker="o", color="tab:orange"
    )
    ax_spectral.scatter(
        offsets[best_spectral],
        spectral_distance[best_spectral],
        marker="*",
        s=140,
        color="tab:orange",
        zorder=3,
        label=r"minimum $D_f$",
    )
    ax_spectral.scatter(
        offsets[best],
        spectral_distance[best],
        marker="x",
        s=80,
        color="black",
        zorder=4,
        label=r"model selected by $J_{shape}$",
    )
    ax_spectral.set_ylabel(r"Spectral distance $D_f$")
    ax_spectral.grid(alpha=0.25)
    ax_spectral.legend()

    ax_thickness.plot(offsets, h1_mm, marker="o", label="gouge 1")
    ax_thickness.plot(offsets, h2_mm, marker="s", label="gouge 2")
    ax_thickness.set_xlabel(r"Thickness transfer $\Delta h$ [mm]")
    ax_thickness.set_ylabel("Gouge thickness [mm]")
    ax_thickness.grid(alpha=0.25)
    ax_thickness.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_joint_kinematic_search(
    log_contrasts, offsets_mm, misfit_grid, best, output_path
):
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    image = ax.pcolormesh(
        log_contrasts,
        offsets_mm,
        misfit_grid,
        shading="auto",
        cmap="viridis",
    )
    ax.scatter(
        best["log_contrast"],
        best["thickness_offset_mm"],
        marker="*",
        s=180,
        facecolor="white",
        edgecolor="black",
        linewidth=0.8,
        zorder=3,
    )
    ax.set_xlabel(r"Velocity log-contrast $\delta_c$")
    ax.set_ylabel(r"Thickness transfer $\Delta h$ [mm]")
    ax.set_title("Joint kinematic search at constant travel time")
    fig.colorbar(image, ax=ax, label=r"Misfit ($J_\gamma$)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_density_search(
    results: list[dict[str, float]], output_path: Path
) -> None:
    ordered = sorted(results, key=lambda item: item["gouge_density"])
    density = np.asarray([item["gouge_density"] for item in ordered])
    misfit = np.asarray([item["misfit"] for item in ordered])
    echo = np.asarray([item["nominal_echo_factor"] for item in ordered])
    best = int(np.argmin(misfit))
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(density, misfit, marker="o", color="tab:blue")
    ax.scatter(density[best], misfit[best], marker="*", s=150, zorder=3)
    ax.set_xlabel(r"Common gouge density [g/cm$^3$]")
    ax.set_ylabel(r"Misfit ($J_\gamma$)", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(alpha=0.25)
    echo_axis = ax.twinx()
    echo_axis.plot(density, echo, linestyle="--", color="tab:orange")
    echo_axis.set_ylabel(
        r"Nominal internal echo factor $|R_1R_2|$", color="tab:orange"
    )
    echo_axis.tick_params(axis="y", labelcolor="tab:orange")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wave", choices=["P", "S"])
    args = parser.parse_args(argv)
    rows = load_results(args.input)
    out = args.output or args.input.parent / "moduli_maps"
    if "gouge_velocity" not in rows[0] or all(
        k in rows[0] for k in ["cp", "cs", "nu", "rho"]
    ):
        plot_teeth_maps(rows, out, mode={"P": 0, "S": 1}.get(args.wave))
    else:
        out.mkdir(parents=True, exist_ok=True)
        for metric, name in [
            ("waveform_shape_misfit", "complete_misfit"),
            ("spectral_shape_distance", "spectral_shape_distance"),
        ]:
            if metric not in rows[0]:
                continue
            plot_material_maps(
                rows,
                metric_key=metric,
                metric_label=metric,
                output_path=out / (name + ".png"),
                scale_policy="vedere metadati della ricerca originale",
                elastic_only=all(float(r["gouge_damping"]) == 0 for r in rows),
            )
    print(f"Mappe salvate in {out.resolve()}")


if __name__ == "__main__":
    main()


def _save_gain_figure(fig, path):
    try:
        _save_figure(fig, path, dpi=200, facecolor="white")
    finally:
        plt.close(fig)


def gain_scan_figure_paths(output, gains):
    """Return the per-gain paths followed by the density summary."""
    maps = output / 'maps_by_gain'
    per_gain = [
        maps / (f'{index:03d}_a_{gain:.8g}'.replace('.', 'p') + '.png')
        for index, gain in enumerate(gains)
    ]
    return per_gain, output / 'gain_density_summary.png'


def plot_gain_scan(
    c, nu, rho, gains, J, density_profile, minima, output, context
):
    from matplotlib.colors import SymLogNorm, LogNorm
    from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter

    # All maps use native candidate nodes and a COMMON colour scale.
    deltas = J - np.min(J, axis=(0, 1, 2), keepdims=True)
    positive = deltas[deltas > 1e-14]
    vmax = max(float(np.max(positive)) if positive.size else 1.0, 1e-12)
    width = max(
        float(np.percentile(positive, 2)) if positive.size else vmax,
        vmax * 1e-8,
    )
    norm = SymLogNorm(linthresh=width, vmin=0.0, vmax=vmax, base=10)
    map_paths, summary_path = gain_scan_figure_paths(output, gains)
    map_paths[0].parent.mkdir(exist_ok=True)
    for ia, (a, path) in enumerate(zip(gains, map_paths, strict=True)):
        slab = deltas[..., ia]
        best = minima[ia]
        fig, axes = plt.subplots(
            1, 3, figsize=(13.5, 4.1), layout='constrained'
        )
        panels = [
            (
                c * 1e4,
                rho * 1e3,
                slab.min(axis=1).T,
                'Velocity [m/s]',
                r'Density [kg/m$^3$]',
                best['velocity_cm_us'] * 1e4,
                best['density_g_cm3'] * 1e3,
            ),
            (
                nu * 100,
                rho * 1e3,
                slab.min(axis=0).T,
                r'Kinematic damping [m$^2$/s]',
                r'Density [kg/m$^3$]',
                best['damping_cm2_us'] * 100,
                best['density_g_cm3'] * 1e3,
            ),
            (
                c * 1e4,
                nu * 100,
                slab.min(axis=2).T,
                'Velocity [m/s]',
                r'Kinematic damping [m$^2$/s]',
                best['velocity_cm_us'] * 1e4,
                best['damping_cm2_us'] * 100,
            ),
        ]
        for ax, (xx, yy, zz, xl, yl, bx, by) in zip(axes, panels):
            mesh = ax.pcolormesh(
                xx, yy, zz, shading='nearest', cmap='viridis_r', norm=norm
            )
            ax.scatter(
                [bx],
                [by],
                marker='*',
                s=115,
                facecolor='#f7c95a',
                edgecolor='black',
                linewidth=0.6,
            )
            ax.set(xlabel=xl, ylabel=yl)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.ticklabel_format(style='plain', useOffset=False)
        fig.colorbar(
            mesh, ax=axes, label=r'$\Delta J=J-J_{\min}(a)$; common scale'
        )
        fig.suptitle(
            f'{context}   |   a={a:.6g}   |   Jmin={best["misfit"]:.6g}   |   '
            f'rho at minimum={best["density_g_cm3"]*1000:.0f} kg/m³',
            fontsize=11,
        )
        _save_gain_figure(fig, path)
    R = density_profile
    positive = R[R > 0]
    low = max(float(positive.min()) if positive.size else 1e-12, 1e-12)
    high = max(float(R.max()), low * 1.001)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.1), layout='constrained')
    mesh = axes[0].pcolormesh(
        gains,
        rho * 1e3,
        np.maximum(R, low),
        shading='nearest',
        norm=LogNorm(low, high),
        cmap='viridis_r',
    )
    axes[0].set(
        xscale='log',
        xlabel='Fixed source gain a',
        ylabel=r'Density [kg/m$^3$]',
    )
    fig.colorbar(mesh, ax=axes[0], label=r'$\min_{c,\nu} J$')
    axes[1].plot(
        gains, [r['density_g_cm3'] * 1000 for r in minima], 'o-', ms=3
    )
    axes[1].set(
        xscale='log',
        xlabel='Fixed source gain a',
        ylabel=r'Density at minimum [kg/m$^3$]',
    )
    for ax in axes:
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[1].grid(alpha=0.2)
    fig.suptitle(context)
    _save_gain_figure(fig, summary_path)
