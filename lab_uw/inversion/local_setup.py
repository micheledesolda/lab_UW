"""Immutable local material settings and experimental scale identity."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from lab_uw.inversion.parameters import (
    ACTIVE_MATERIAL_PARAMETERS,
    GAIN_FIELDS,
    POLICY_KEYS,
    active_axes,
    density_bounds,
    parameterization,
    select_parameters,
    validate_controls,
)
from lab_uw.inversion.parameters import (
    settings as optimizer_settings,
)
from lab_uw.processing.windows import (
    noise_window,
    sample_interval_mask,
    window_energies,
)


def observation_gain(params: Mapping) -> tuple[float, str, str, str]:
    """Validate a prescribed scale and its mounting and excitation identity."""
    value, *identity = (params.get(k) for k in GAIN_FIELDS)
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError("Observation gain must be positive and finite")
    if any(not isinstance(item, str) or not item.strip() for item in identity):
        raise ValueError("Missing gain provenance, instrument or excitation")
    return (float(value), *identity)


@dataclass(frozen=True, slots=True, kw_only=True)
class MaterialInversionConfig:
    """One prescribed experiment and one validated numerical selection."""

    gain: float
    gain_provenance: str
    instrument_configuration: str
    excitation: str
    n_iterations: int
    spectral_gamma: float
    taper_fraction: float
    optimizer: Mapping[str, float | int | str | bool | tuple | None]
    retain_wavefield: bool = False

    def __post_init__(self):
        if type(self.n_iterations) is not int or self.n_iterations < 0:
            raise ValueError("Expected a nonnegative iteration budget")
        if type(self.retain_wavefield) is not bool:
            raise ValueError("Expected a wavefield retention flag")
        for value in (self.spectral_gamma, self.taper_fraction):
            if type(value) not in (float, int) or not np.isfinite(value) or value < 0:
                raise ValueError("Invalid spectral weight or taper")
        if self.taper_fraction > 1:
            raise ValueError("Taper must lie in [0,1]")
        observation_gain({key: getattr(self, key) for key in GAIN_FIELDS})
        policy = _material_policy(self.optimizer)
        object.__setattr__(self, "optimizer", MappingProxyType(policy))

    @property
    def active_parameters(self) -> tuple[str, ...]:
        """Optimization coordinates, in canonical order."""
        return self.optimizer["active_parameters"]

    @property
    def invert_density(self) -> bool:
        return "rho" in self.active_parameters

    @property
    def gain_identity(self) -> tuple[float, str, str, str]:
        return (
            self.gain,
            self.gain_provenance,
            self.instrument_configuration,
            self.excitation,
        )

    def numerical_policy(self) -> dict:
        """Export independent lists in the persisted optimizer convention."""
        p = {
            k: list(v) if isinstance(v, tuple) else v for k, v in self.optimizer.items()
        }
        p["invert_density"] = self.invert_density
        select_parameters(p, p.get("material_mode"))
        return p

    @classmethod
    def from_experiment(
        cls,
        params: Mapping,
        *,
        objective: Mapping | None = None,
        iterations: int | None = None,
    ) -> MaterialInversionConfig:
        """Bind the selected experimental profile and local window settings."""
        return cls(
            gain=params["gain"],
            gain_provenance=params["gain_provenance"],
            instrument_configuration=params["instrument_configuration"],
            excitation=params["excitation"],
            n_iterations=params["n_iterations"] if iterations is None else iterations,
            spectral_gamma=params["local_spectral_gamma"]
            if objective is None
            else objective["spectral_gamma"],
            taper_fraction=params["local_objective_taper_fraction"]
            if objective is None
            else objective["taper_fraction"],
            retain_wavefield=params.get("local_retain_wavefield", False),
            optimizer=optimizer_settings(params),
        )


def _material_policy(options):
    p = {k: list(v) if type(v) is tuple else v for k, v in options.items()}
    if set(p) - set(POLICY_KEYS) or p.get("enabled") is not True:
        raise ValueError("A supported enabled L-BFGS policy is required")
    mode = p.get("material_mode")
    if mode is not None and mode not in ACTIVE_MATERIAL_PARAMETERS:
        raise ValueError("Unknown material mode")
    parameterization(p)
    validate_controls(p)
    select_parameters(p, mode)
    density_bounds(p, {})
    first, second, _ = active_axes(p)
    names = [first] if mode == "elastic" else [first, second]
    if p.pop("invert_density"):
        names.append("rho")
    p["active_parameters"] = tuple(p.get("active_parameters", names))
    if p.get("density_bounds_g_cm3") is not None:
        p["density_bounds_g_cm3"] = tuple(p["density_bounds_g_cm3"])
    if any(
        type(v) not in (int, float, str, bool, type(None))
        for value in p.values()
        for v in (value if type(value) is tuple else (value,))
    ):
        raise ValueError("Invalid optimizer control")
    return p


def configure_local_optimizer(simulation, params):
    """Prepare optional adaptive noise diagnostics for this measurement."""
    simulation.optimization_resume_state = params.get("_adaptive_resume_monitor")
    s = params.get("adaptive_inversion", {})
    if not s.get("enabled"):
        return
    signal = sample_interval_mask(
        simulation.misfit_interval, len(simulation.observed_time)
    )
    if hasattr(simulation, "adaptive_noise_mask"):
        noise = simulation.adaptive_noise_mask
    else:
        _, noise = noise_window(
            np.asarray(simulation.observed_time),
            signal,
            {
                "noise_enabled": True,
                "noise_window_us": s["noise_window_us"],
                "noise_end_us": s["noise_end_us"],
            },
        )
    if params.get("_adaptive_reuse", False):
        return
    taper = float(params["local_objective_taper_fraction"])
    ed, en, factor = window_energies(
        simulation.observed_waveform,
        signal,
        noise,
        taper,
        s["minimum_signal_energy"],
    )
    b = factor * en / ed
    simulation.optimization_noise_level = b
    simulation.adaptive_stop_context = (
        "first_reference"
        if params.get("_adaptive_first_reference", False)
        else "new_acquisition"
    )
