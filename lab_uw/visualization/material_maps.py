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
from ._style import DDS_MODE_LABELS


OBJECTIVE_LEVELS = (
    .35, .40, .45, .50, .60, .75, 1., 1.25, 1.5, 2., 3., 5., 10., 30., 100.,
)


def objective_levels(values):
    levels = np.asarray(values, dtype=float)
    if (
        levels.ndim != 1 or len(levels) < 2
        or not np.all(np.isfinite(levels))
        or levels[0] < 0 or np.any(np.diff(levels) <= 0)
    ):
        raise ValueError("I livelli devono essere finiti e crescenti, ≥ 0.")
    return levels


def sampled_sections(contract, velocity, damping, density, scores):
    """Place saved scores on cells and flag conflicting evaluations."""
    velocity, damping, density, scores = (
        np.asarray(values, dtype=float)
        for values in (velocity, damping, density, scores)
    )
    if (
        scores.ndim != 1
        or any(values.shape != scores.shape
               for values in (velocity, damping, density))
    ):
        raise ValueError("Coordinate e obiettivi dei candidati non allineati.")
    axes = contract["axes"]
    mode = contract["mode"]
    elastic = mode == "elastic"
    x = np.unique(np.asarray(axes["velocity_cm_us"], dtype=float))
    y = np.unique(np.asarray(
        axes["density_g_cm3" if elastic else "damping_cm2_us"], dtype=float,
    ))
    normalized = mode == "normalized_density"
    densities = (
        [None] if elastic or normalized else np.unique(axes["density_g_cm3"])
    )
    finite = np.isfinite(scores)
    best = int(np.flatnonzero(finite)[np.argmin(scores[finite])]) if (
        np.any(finite)
    ) else None
    sections = []
    for rho in densities:
        grid = np.full((len(y), len(x)), np.nan)
        present = np.zeros(grid.shape, dtype=bool)
        discordant = np.zeros(grid.shape, dtype=bool)
        indices = (
            np.arange(len(scores)) if elastic or normalized
            else np.flatnonzero(density == rho)
        )
        valid = indices[finite[indices]]
        minimum = int(valid[np.argmin(scores[valid])]) if valid.size else None
        ys = density if elastic else damping
        for i in indices:
            ix, iy = np.searchsorted(x, velocity[i]), np.searchsorted(y, ys[i])
            if (
                ix == len(x) or iy == len(y)
                or x[ix] != velocity[i] or y[iy] != ys[i]
            ):
                raise ValueError(
                    "Campione fuori dagli assi salvati."
                )
            previous = grid[iy, ix]
            if present[iy, ix]:
                previous_valid = np.isfinite(previous)
                discordant[iy, ix] |= previous_valid != finite[i] or (
                    finite[i] and scores[i] != previous
                )
            present[iy, ix] = True
            if finite[i] and (
                not np.isfinite(previous) or scores[i] < previous
            ):
                grid[iy, ix] = scores[i]
        sections.append({
            "density": rho, "x": x * 1e4, "y": y * (1e3 if elastic else 1e2),
            "values": grid, "present": present, "discordant": discordant,
            "evaluations": len(indices),
            "minimum": None if minimum is None else (
                velocity[minimum] * 1e4,
                ys[minimum] * (1e3 if elastic else 1e2),
            ),
            "winner": best is not None and minimum == best,
            "minimum_score": None if minimum is None else scores[minimum],
        })
    if elastic:
        if np.any(damping != 0):
            raise ValueError("Damping non nullo nel risultato elastico.")
    elif not normalized and not np.all(np.isin(density, densities)):
        raise ValueError("Densità dei campioni fuori dall’asse salvato.")
    return sections


def sample_edges(samples):
    """Return midpoint boundaries for regular and irregular cells."""
    samples = np.asarray(samples, dtype=float)
    if not len(samples) or np.any(~np.isfinite(samples)):
        raise ValueError("Asse campionato assente o non finito.")
    steps = np.diff(samples)
    if np.any(steps <= 0):
        raise ValueError("L’asse campionato deve essere crescente.")
    if len(samples) == 1:
        width = max(abs(samples[0]) * .03, 1e-8)
        return samples[0] + np.array([-width, width])
    return np.r_[samples[0] - steps[0] / 2, samples[:-1] + steps / 2,
                 samples[-1] + steps[-1] / 2]


def plot_sampled_sections(sections, mode, output, *, levels=OBJECTIVE_LEVELS,
                          context="", metric=r"$J_\gamma$"):
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

    if not sections:
        return []
    levels = objective_levels(levels)
    cmap = LinearSegmentedColormap.from_list(
        "dds_objective",
        ["#2d153c", "#41429e", "#4277e8", "#29a7e3", "#13cdbd",
         "#27e889", "#7cfa50", "#aff029", "#ebd43d", "#ffa733",
         "#fa751e", "#dc3907", "#a61908", "#760807"], N=len(levels) - 1,
    )
    cmap.set_bad("#e4e8ed")
    cmap.set_under("#281752")
    cmap.set_over("#7e192e")
    norm = BoundaryNorm(levels, cmap.N)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = min(3 if len(sections) > 6 else 2, len(sections))
    rows = (len(sections) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(5.25 * columns + 1.3, max(5., rows * 3.7)),
        squeeze=False, layout="constrained",
    )
    label = DDS_MODE_LABELS.get(
        mode, "Homogeneous seed, normalized density",
    )
    fig.suptitle(f"{context + ' · ' if context else ''}{label}\n{metric}",
                 color="#203a7a")
    for ax, section in zip(axes.flat, sections):
        x, y = section["x"], section["y"]
        values = section["values"]
        mesh = ax.pcolormesh(
            sample_edges(x), sample_edges(y), np.ma.masked_invalid(values),
            cmap=cmap, norm=norm, shading="flat",
        )
        failed = section["present"] & ~np.isfinite(values)
        iy, ix = np.nonzero(failed)
        if ix.size:
            ax.scatter(x[ix], y[iy], marker="x", c="#444e5c", s=26)
        conflicts = section["discordant"]
        iy, ix = np.nonzero(conflicts)
        if ix.size:
            ax.scatter(x[ix], y[iy], marker="D", facecolors="none",
                       edgecolors="#24232a", s=105, zorder=5)
        if section["minimum"] is not None:
            ax.scatter(*section["minimum"], marker="*", s=135,
                       color="white", edgecolor="#192b46", zorder=4)
            if (
                section["winner"]
                and mode == "kelvin_voigt_variable_density"
            ):
                ax.scatter(
                    *section["minimum"], marker="o", s=210,
                    facecolor="none", edgecolor="#fbe4a4", zorder=3,
                )
        rho = section["density"]
        if mode == "elastic":
            title = "Damping = 0 m²/s"
        elif rho is not None:
            title = f"Density = {1000 * rho:g} kg/m³"
        else:
            title = "Normalized density"
        if section.get("context"):
            title = f"{section['context']}\n{title}"
        if section["minimum_score"] is not None:
            title += f" · minimum {section['minimum_score']:.4g}"
        count = np.count_nonzero(section["present"])
        if section["evaluations"] != count:
            title += (
                f"\nEvaluations {section['evaluations']} · "
                f"unique coordinates {count}"
            )
        ax.set(title=title, xlabel="Velocity [m/s]",
               ylabel="Density [kg/m³]" if mode == "elastic"
               else "Damping [m²/s]")
        ax.title.set_color("#203a7a")
    for ax in list(axes.flat)[len(sections):]:
        ax.set_visible(False)
    bar = fig.colorbar(
        mesh, ax=list(axes.flat)[:len(sections)], ticks=levels,
        extend="both", fraction=.09, pad=.035,
    )
    bar.set_label(f"{metric} · saturation at both ends")
    bar.ax.tick_params(labelsize=8)
    explanation = "★ sampled minimum   × failed   gray: missing"
    if mode == "kelvin_voigt_variable_density":
        explanation += "   ○ global winner"
    if any(section["discordant"].any() for section in sections):
        explanation += "\n◇ conflicting samples · showing the valid minimum"
    fig.supxlabel(explanation, fontsize=9, color="#203a7a")
    try:
        _save_figure(fig, output, dpi=180)
    finally:
        plt.close(fig)
    return [output]


def plot_homogeneous_maps(results, output, *, spectral_gamma, levels=None):
    """Render the historic normalized-density seed on sampled cells."""
    velocity = [row[0] for row in results]
    damping = [row[3] for row in results]
    contract = {
        "mode": "normalized_density",
        "axes": {
            "velocity_cm_us": np.unique(velocity),
            "damping_cm2_us": np.unique(damping),
            "density_g_cm3": [None],
        },
    }
    # The normalized path has no physical density axis.
    objective_label = rf"$J_\gamma$ ($\gamma={spectral_gamma:g}$)"
    for index, name, label, boundaries in (
        (1, "complete_misfit.png", objective_label,
         OBJECTIVE_LEVELS if levels is None else levels),
        (4, "spectral_shape_distance.png", r"$D_f$", np.linspace(0., 1., 11)),
    ):
        sections = sampled_sections(
            contract, velocity, damping, np.zeros(len(results)),
            [row[index] for row in results],
        )
        plot_sampled_sections(
            sections, contract["mode"], Path(output) / name,
            levels=boundaries, metric=label,
        )


def _saved_objective_sections(row):
    if row.get("diagnostic_profiles_only"):
        raise ValueError("Mappa materiale DDS indisponibile per i dentini.")
    contract = row.get("global_material_search")
    if not contract:
        raise ValueError("Mancano modalità e assi della ricerca globale DDS.")
    mode = contract["mode"]
    if mode not in DDS_MODE_LABELS:
        raise ValueError(f"Modalità DDS non riconosciuta: {mode}")
    prefix = "elastic" if mode == "elastic" else "impedance"
    try:
        sections = sampled_sections(
            contract, row["gouge_velocity_list"], row["gouge_damping_list"],
            row[f"{prefix}_density_list_g_cm3"], row["global_objective_list"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError("Mancano candidati o punteggi salvati.") from error
    return mode, sections


def plot_saved_objective(
    row, output, *, levels=OBJECTIVE_LEVELS, paired=None, time_tolerance_s=0.,
):
    from lab_uw.visualization.inversion import (
        saved_result_title, verify_saved_pair,
    )

    mode, sections = _saved_objective_sections(row)
    gamma = row["global_spectral_gamma"]
    context = saved_result_title(row).splitlines()[0]
    if paired is not None:
        verify_saved_pair((row, paired), time_tolerance_s=time_tolerance_s)
        other_mode, other = _saved_objective_sections(paired)
        if mode != other_mode or gamma != paired["global_spectral_gamma"]:
            raise ValueError("Mappe P/S: modalità o gamma incompatibili.")
        for panels, record in ((sections, row), (other, paired)):
            context = saved_result_title(record).splitlines()[0]
            for section in panels:
                section["context"] = context
        sections = sorted(
            sections + other, key=lambda section: section["density"] or 0.,
        )
        context = "Ricerca globale P/S"
    return plot_sampled_sections(
        sections, mode, output, levels=levels, context=context,
        metric=rf"$J_\gamma$ ($\gamma={gamma:g}$)",
    )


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
            axis.set(xlabel=key, ylabel="Score − minimum")
        else:
            axis.axis("off")
            axis.text(
                0.5,
                0.5,
                "One candidate: no search plane"
                f" 2D.\nρ={best['rho_kg_m3']:.6g} kg/m³;"
                f" M={best['modulus_Pa']:.6g} Pa;"
                f" η={best['viscosity_Pa_s']:.6g} Pa"
                f" s\nScore={float(best[metric_key]):.6g}",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set_title(
            f'{context_label + ": " if context_label else ""}{metric_label}:'
            " fewer than two varying coordinates"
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
        "modulus_Pa": r"Modulus $M$ [Pa]",
        "viscosity_Pa_s": r"Viscosity $\eta$ [Pa s]",
        "rho_kg_m3": r"Density $\rho$ [kg/m³]",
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
            label="Sampled minima at fixed ρ",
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
                label="Common scaling of ρ, M, η",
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
        label=color_label + " (log scale beyond the linear range)",
        shrink=0.88,
    )
    label = (
        "Homogeneous elastic (η=0)" if elastic_only else "Homogeneous Kelvin–Voigt"
    )
    fig.suptitle(
        f'{context_label + ": " if context_label else ""}{label} ·'
        f' {metric_label}\n{"D_f" if diagnostic else "J"} sampled minimum ='
        f" {float(best[metric_key]):.6g}; amplitude: {scale_policy}",
        fontsize=12,
    )
    fig.supxlabel(
        "Minimum across the omitted parameter; interpolation on the"
        " original grid. Gray: outside support.",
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
                scale_policy="profiled per candidate",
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


def _render_pickle(args, parser):
    from lab_uw.data_io.adaptive_results import iter_result_rows
    from lab_uw.visualization.inversion import (
        dds_result_state, plot_dds_comparisons, plot_dds_record,
        verify_saved_pair,
    )
    from lab_uw.visualization.profiles import plot_dds_profiles

    if args.paired_input and (
        args.paired_record is None or args.record is None
    ):
        parser.error("Per un confronto P/S specificare entrambi i record.")
    if args.paired_record is not None and not args.paired_input:
        parser.error("--paired-record richiede --paired-input.")

    def select(path, record, phase):
        matched = [
            row for row in iter_result_rows(path)
            if ("global_best_misfit" in row) == (phase == "global")
            and (record is None or row.get("rec_n") == record)
        ]
        if len(matched) > 1:
            parser.error(f"Selezione ambigua in {path}: indicare il record.")
        return matched

    products = set(args.products)
    out = args.output or args.input.parent / "dds_figures"
    phases = ("global", "local") if args.phase == "both" else (args.phase,)
    for phase in phases:
        rows = select(args.input, args.record, phase)
        if not rows:
            print(f"{phase}: nessun risultato selezionato.")
            continue
        if args.paired_input:
            pair = select(args.paired_input, args.paired_record, phase)
            try:
                rows += pair
                verify_saved_pair(
                    rows, time_tolerance_s=args.pair_time_tolerance_s,
                )
                rows.sort(key=lambda row: dds_result_state(row)[
                    "assembly_dict"
                ]["wave_type"].lower())
            except (KeyError, ValueError) as error:
                parser.error(str(error))
        folder = out / phase
        for name in sorted(products):
            try:
                if name == "maps" and phase == "global":
                    plot_saved_objective(
                        rows[0], folder / "objective.png", levels=args.levels,
                        paired=rows[1] if len(rows) == 2 else None,
                        time_tolerance_s=args.pair_time_tolerance_s,
                    )
                elif name == "comparisons":
                    plot_dds_comparisons(
                        rows, folder / "waveforms_and_spectra.png",
                        time_tolerance_s=args.pair_time_tolerance_s,
                    )
                elif name == "profiles":
                    plot_dds_profiles(
                        rows, folder / "profiles.png",
                        time_tolerance_s=args.pair_time_tolerance_s,
                    )
                elif name == "convergence" and phase == "local":
                    for row in rows:
                        dest = folder / f"record_{row['rec_n']}"
                        if len(rows) == 2:
                            wave = dds_result_state(row)["assembly_dict"][
                                "wave_type"
                            ].lstrip("_")
                            dest = dest.with_name(f"{dest.name}_{wave}")
                        if not plot_dds_record(
                            row, dest, comparisons=False, profiles=False,
                        ):
                            print(
                                f"{phase} · {name} · record {row['rec_n']}: "
                                "prodotto indisponibile (cronologia locale "
                                "assente o vuota, oppure gamma assente)."
                            )
            except (ValueError, KeyError, TypeError) as error:
                print(f"{phase} · {name}: prodotto indisponibile ({error}).")


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wave", choices=["P", "S"])
    parser.add_argument("--record", type=int)
    parser.add_argument("--phase", choices=["global", "local", "both"],
                        default="global")
    parser.add_argument("--paired-input", type=Path)
    parser.add_argument("--paired-record", type=int)
    parser.add_argument("--pair-time-tolerance-s", type=float, default=0.)
    parser.add_argument("--levels", type=float, nargs="+",
                        default=OBJECTIVE_LEVELS)
    products = ["maps", "comparisons", "profiles", "convergence"]
    parser.add_argument("--products", nargs="+",
                        choices=products, default=products)
    args = parser.parse_args(argv)
    if args.input.suffix.lower() == ".pkl":
        _render_pickle(args, parser)
        return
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
                scale_policy="see original search metadata",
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


def plot_common_gain_minima(gains, records, mean, counts, output):
    """Plot the objective and material winners for every fixed common gain."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    ax_misfit, *material_axes = axes.flat
    ax_misfit.plot(gains, mean, color='black', lw=2, label='Mean')
    all_interior = counts == len(records)
    if all_interior.any():
        ax_misfit.scatter(
            gains[all_interior], mean[all_interior], facecolors='none',
            edgecolors='black', s=75, label='All winners interior',
        )
    best = int(np.argmin(mean))
    ax_misfit.scatter(gains[best], mean[best], marker='*', s=120,
                      color='black', zorder=4, label='Lowest mean')
    if all_interior.any():
        best_interior = int(np.argmin(np.where(all_interior, mean, np.inf)))
        ax_misfit.scatter(
            gains[best_interior], mean[best_interior], marker='D', s=36,
            color='black', zorder=4, label='Lowest mean, all interior',
        )
    material = (
        ('velocity_cm_us', 1e4, 'Velocity [m/s]'),
        ('damping_cm2_us', 100, r'Kinematic damping [m$^2$/s]'),
        ('density_g_cm3', 1, r'Density [g/cm$^3$]'),
    )
    for rec_n, minima in records:
        trace, = ax_misfit.plot(
            gains, [float(row['misfit']) for row in minima], lw=1,
            label=str(rec_n),
        )
        for ax, (key, scale, label) in zip(material_axes, material, strict=True):
            ax.plot(
                gains, [scale * float(row[key]) for row in minima],
                'o-', ms=2.5, lw=1, color=trace.get_color(),
            )
            ax.set_ylabel(label)
    for ax in axes.flat:
        ax.set(xscale='log', xlabel='Fixed source gain')
        ax.grid(alpha=0.2)
    for ax in material_axes:
        ax.axvline(gains[best], color='0.45', lw=1, linestyle=':')
        if all_interior.any():
            ax.axvline(gains[best_interior], color='0.45', lw=1, linestyle='--')
    ax_misfit.set_ylabel('Minimum misfit')
    ax_misfit.legend(fontsize='small', ncols=2)
    fig.suptitle('Common source gain and per-record material minima')
    _save_gain_figure(fig, output)
