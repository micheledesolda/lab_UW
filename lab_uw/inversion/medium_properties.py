"""Prescribed-amplitude inverse problem on a prepared measurement chain."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

import numpy as np

from lab_uw.modeling import geometry
from lab_uw.modeling.fd1d import sample_receiver

from .kinematics import ensure_reference, update_model_kinematics
from .local_setup import MaterialInversionConfig
from .objective import _waveform_interval_indices, relative_waveform_objective
from .optimizer import make_optimizer
from .parameters import parameterization, pure_gouge_indices


def prepare_record_geometry(model: Any, assembly: dict) -> np.ndarray:
    """Apply the historical DDS contraction before binding a local problem."""
    ensure_reference(model)
    material = model.velocity_model_handler
    grid = model.grid_handler
    source, receiver = model.source_handler, model.receiver_handler
    assembly, indices, x, v, nu, tx, rx, removed = (
        geometry.shrink_grid_if_gouge_shrinks(
            assembly_dict=assembly,
            idx_dict=material.idx_dict,
            spatial_axis=grid.spatial_axis,
            dx=grid.dx,
            velocity_model=material.velocity_array,
            damping_model=material.damping_array,
            source_spatial_function=source.spatial_function,
            receiver_spatial_function=receiver.spatial_function,
        )
    )
    model.assembly_dict = assembly
    if removed.size:
        density = np.delete(material.density_array, removed)
        grid.spatial_axis = material.x = x
        grid.total_grid_points = x.size
        material.idx_dict = indices
        material.velocity_array, material.damping_array, material.density_array = (
            v,
            nu,
            density,
        )
        source.spatial_function, receiver.spatial_function = tx, rx
        model.wavefield_forward = None
    return removed


class MaterialInversion:
    """Invert one selected UltrasonicDataHandler on an existing UltrasonicModeler.

    The caller owns observation storage. The copied trace, sample selection and
    immutable settings define this problem. No time, geometry or source updates
    are permitted between a forward and its derivative.
    """

    def __init__(
        self,
        modeler: Any,
        observed: Any,
        interval: np.ndarray,
        settings: MaterialInversionConfig,
        *,
        first_association: bool = False,
    ):
        """Bind a fresh chain explicitly or verify a recorded experimental identity."""
        if not isinstance(settings, MaterialInversionConfig):
            raise TypeError("Expected MaterialInversionConfig")
        self.modeler = modeler
        self.observed = observed
        self.settings = settings
        t = np.asarray(observed.metadata["time_ax_waveform"])
        data = np.asarray(observed.waveform_data, dtype=float)
        if data.shape != (1, t.size) or not np.array_equal(t, modeler.observed_time):
            raise ValueError("Select exactly one observation on the prepared clock")
        self.data = data[0].copy()
        self.interval = _waveform_interval_indices(interval, t.size).copy()
        if not self.interval.size or not np.isfinite(self.data[self.interval]).all():
            raise ValueError("Expected finite observations in a nonempty window")
        self.interval.flags.writeable = self.data.flags.writeable = False
        if (
            getattr(modeler, "source_calibration", None) is not None
            and settings.gain != 1
        ):
            raise ValueError("A calibrated source requires unit gain")
        if type(first_association) is not bool:
            raise TypeError("Expected an explicit first-association flag")
        if first_association:
            if (
                hasattr(modeler, "observation_gain")
                or hasattr(modeler, "local_inversion_history")
                or getattr(modeler, "optimization_resume_state", None) is not None
                or getattr(modeler, "global_material_search", None) is not None
                or getattr(modeler, "trace_scale", settings.gain) != settings.gain
            ):
                raise ValueError("First association requires a fresh, unbound model")
            modeler.observation_gain = settings.gain_identity
        elif getattr(modeler, "observation_gain", None) != settings.gain_identity:
            raise ValueError("Missing or incompatible gain or instrument configuration")
        self.optimizer = None
        self.history = []
        self.objective = {}
        self.diagnostics = None

    @property
    def material(self) -> Any:
        return self.modeler.velocity_model_handler

    @property
    def misfit(self) -> float:
        return self.objective["total"]

    def _prepare_local(self, parameterization_name, method):
        m = self.modeler
        if method != "lbfgs" or parameterization_name != "profiles":
            raise ValueError("Local inversion supports projected L-BFGS on profiles")
        if self.history:
            raise RuntimeError("Start a new inverse problem for continuation")
        m.require_local_model_adjoint_configuration()
        if m.embedding_mode != "effective_surface":
            raise NotImplementedError(
                "Projected material search requires effective_surface"
            )
        policy = self.settings.numerical_policy()
        if policy.get("material_mode") == "elastic" and np.any(
            self.material.damping_array
        ):
            raise ValueError("Elastic inversion requires zero damping")
        if self.settings.invert_density and m.geometry_type != "dds":
            raise ValueError("Density inversion requires DDS")
        ensure_reference(m)
        indices = self.material.idx_dict
        regions = _material_update_indices(m.geometry_type, indices)
        v = self.material.velocity_array
        self.bounds = _material_velocity_bounds(m, v, regions, indices, len(v), policy)
        if self.settings.n_iterations:
            self.optimizer = make_optimizer(
                policy,
                v,
                self.material.damping_array,
                regions,
                *self.bounds,
                True,
                True,
                resume=getattr(m, "optimization_resume_state", None),
                density_model=self.material.density_array,
                density_regions=pure_gouge_indices(indices)
                if self.settings.invert_density
                else None,
            )
        self.policy = policy

    def _objective(self, prediction, *, gradient=False):
        result = relative_waveform_objective(
            self.data,
            prediction,
            self.interval,
            spectral_gamma=self.settings.spectral_gamma,
            taper_fraction=self.settings.taper_fraction,
            return_gradient=gradient,
        )
        if not np.isfinite(result["total"]):
            raise FloatingPointError("Nonfinite material objective")
        return result

    def _evaluate(self, material, store):
        trace, field = self.modeler.forward(material, store_wavefield=store)
        prediction = self.settings.gain * trace
        return trace, prediction, field, self._objective(prediction)

    def evaluate_trial(
        self, velocity: np.ndarray, nu: np.ndarray, density: np.ndarray | None = None
    ) -> float:
        """Score receiver data only. No proposal is published."""
        trial = self.material.with_properties(velocity=velocity, nu=nu, density=density)
        return self._evaluate(trial, False)[3]["total"]

    def material_gradient(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Differentiate J_gamma/2 through prescribed gain on the accepted field."""
        m = self.modeler
        if not self.history or m.wavefield_forward is None:
            raise RuntimeError("The accepted forward field is required")
        derivative = self._objective(m.synthetic_waveform, gradient=True)[
            "gradient_predicted"
        ]
        return m.material_gradient(
            self.material,
            m.wavefield_forward,
            self.settings.gain * derivative,
            include_density=self.settings.invert_density,
        )

    def _initialize(self):
        full = self.optimizer is not None or self.settings.retain_wavefield
        evaluation = self._evaluate(self.material, full)
        if self.optimizer is not None:
            check = self._evaluate(self.material, False)
            for i in (1, 3):
                left, right = evaluation[i], check[i]
                if i == 3:
                    left, right = left["total"], right["total"]
                np.testing.assert_allclose(
                    left,
                    right,
                    rtol=self.policy["forward_consistency_rtol"],
                    atol=self.policy["forward_consistency_atol"],
                )
        self._publish(self.material, evaluation)
        self.history.append(
            dict(
                iteration=0,
                trial_misfit=self.misfit,
                best_misfit=self.misfit,
                accepted=True,
                update_strategy="material_search",
                parameter_block="initial",
            )
        )
        self.modeler.adaptive_initial_consistency = self._reference_comparison()

    def _reference_comparison(self):
        m = self.modeler
        previous = getattr(m, "adaptive_reference_observed", None)
        if previous is None or np.shape(previous) != self.data.shape:
            return None
        ref = np.asarray(previous, float)
        objective = relative_waveform_objective(
            ref,
            m.synthetic_waveform,
            self.interval,
            spectral_gamma=self.settings.spectral_gamma,
            taper_fraction=self.settings.taper_fraction,
        )
        samples = ref[self.interval]
        diff = self.data[self.interval] - samples
        return dict(
            previous_accepted_misfit=getattr(
                m, "adaptive_previous_accepted_misfit", None
            ),
            previous_wave_on_new_forward=objective["total"],
            current_wave_on_new_forward=self.misfit,
            data_relative_l2_squared=float(
                diff @ diff / max(samples @ samples, np.finfo(float).tiny)
            ),
            reference_scale_on_new_forward=self.settings.gain,
            current_scale_on_new_forward=self.settings.gain,
            window_start_us=float(m.observed_time[self.interval[0]]),
            window_stop_us=float(m.observed_time[self.interval[-1]]),
        )

    def _confirm_proposal(self, proposal):
        if proposal["selected"] == "current":
            return None
        candidate = self.material.with_properties(
            velocity=proposal["velocity"],
            nu=proposal["damping"],
            density=proposal.get("density"),
        )
        evaluation = self._evaluate(candidate, True)
        full = evaluation[3]["total"]
        if not np.isclose(full, proposal["misfit"], rtol=1e-9, atol=1e-12):
            raise RuntimeError("Receiver-only and full-field objectives disagree")
        proposal["misfit"] = full
        if full >= self.misfit:
            return None
        return candidate, evaluation

    def _publish(self, material, evaluation):
        raw, prediction, field, self.objective = evaluation
        accepted = self.material
        accepted.velocity_array = material.velocity_array
        accepted.damping_array = material.damping_array
        accepted.density_array = material.density_array
        self.modeler.raw_synthetic_waveform = raw
        self.modeler.synthetic_waveform = prediction
        self.modeler.wavefield_forward = field

    def _complete_step(self, iteration, proposal, trial):
        opt = self.optimizer
        best = self.misfit if trial is None else trial[1][3]["total"]
        row = dict(
            iteration=iteration,
            accepted=trial is not None,
            parameter_block=proposal["selected"],
            trial_misfit=proposal["misfit"],
            best_misfit=best,
            update_strategy="material_search",
            optimizer_search=deepcopy(opt.last_info),
        )
        stop = opt.observe(
            accepted=trial is not None,
            best_misfit=best,
            iteration=iteration + opt.iteration_offset,
        )
        if trial is not None:
            self._publish(*trial)
        self.history.append(row)
        return stop

    @contextmanager
    def _iteration(self) -> Generator[None, None, None]:
        """Keep material references live until the optimizer closes the same step."""
        completed = len(self.history)
        previous = (
            self.material.velocity_array,
            self.material.damping_array,
            self.material.density_array,
            self.modeler.raw_synthetic_waveform,
            self.modeler.synthetic_waveform,
            self.modeler.wavefield_forward,
            self.objective,
        )
        try:
            with self.optimizer.iteration():
                yield
        except BaseException:
            (
                self.material.velocity_array,
                self.material.damping_array,
                self.material.density_array,
                self.modeler.raw_synthetic_waveform,
                self.modeler.synthetic_waveform,
                self.modeler.wavefield_forward,
                self.objective,
            ) = previous
            del self.history[completed:]
            raise

    def run_local(
        self, *, parameterization: str = "profiles", method: str = "lbfgs"
    ) -> None:
        """Solve once and retain the last complete step on interruption."""
        self._prepare_local(parameterization, method)
        try:
            self._initialize()
            if self.optimizer is None:
                self._finish("evaluation_only")
                return

            for iteration in range(1, self.settings.n_iterations + 1):
                gradient = self.material_gradient()
                with self._iteration():
                    proposal = self.optimizer.search(
                        model=self.material,
                        gradient=gradient,
                        current_misfit=self.misfit,
                        evaluate=self.evaluate_trial,
                    )
                    trial = self._confirm_proposal(proposal)
                    stop = self._complete_step(iteration, proposal, trial)
                del trial
                if stop:
                    break
        except BaseException as error:
            reason = (
                "numerical_failure"
                if isinstance(error, ArithmeticError)
                else "interrupted"
            )
            if self.history:
                self._finish(reason)
            raise
        else:
            self._finish(self.optimizer.reason or "budget_exhausted")
        finally:
            if not self.settings.retain_wavefield and self.history:
                self.modeler.wavefield_forward = None

    def _diagnostics(self, reason):
        if self.optimizer is None:
            self.diagnostics = dict(
                reason=reason, converged=False, mathematically_converged=False
            )
        else:
            self.diagnostics = self.optimizer.finish(
                reason, getattr(self.modeler, "optimization_noise_level", None)
            )
        self.modeler.local_stop_diagnostics = self.diagnostics

    def _finish(self, reason):
        m = self.modeler
        self._diagnostics(reason)
        m.local_inversion_history = self.history
        m.observed_waveform = self.data.copy()
        m.misfit_interval = self.interval.copy()
        m.trace_scale = m.reference_trace_scale = self.settings.gain
        m.amplitude_scale_mode = "fixed"
        m.normalize_waveform = False
        m.spectral_gamma = self.settings.spectral_gamma
        m.objective_taper_fraction = self.settings.taper_fraction
        m.local_update_strategy = "material_search"
        m.local_material_parameterization = parameterization(self.policy)
        m.local_density_inverted = self.settings.invert_density
        m.local_density_bounds_g_cm3 = self.policy.get("density_bounds_g_cm3")
        m.optimization_policy = self.policy
        m.material_velocity_bounds_cm_us = self.bounds
        m.objective_components = dict(self.objective)
        m.misfit = self.misfit
        if m.geometry_type == "dds" and reason not in (
            "interrupted",
            "numerical_failure",
        ):
            self._publish_dds()

    def _publish_dds(self):
        m = self.modeler
        idx = self.material.idx_dict
        gouge = np.concatenate([idx["gouge_1"], idx["gouge_2"]])
        m.average_gouge_velocity = np.mean(self.material.velocity_array[gouge])
        m.average_gouge_damping = np.mean(self.material.damping_array[gouge])
        native = None
        if m.wavefield_forward is not None:
            native = sample_receiver(
                m.wavefield_forward,
                m.receiver_handler.spatial_function,
                quantity=m.receiver_quantity,
                delta_t=m.sim_time_handler.dt,
                delta_x=m.grid_handler.dx,
            )
        update_model_kinematics(m, native_trace=native)


def _material_update_indices(geometry_type: str, idx_dict) -> np.ndarray:
    """Return the eligible velocity and damping nodes in geometry order."""
    if geometry_type == "dds":
        return np.concatenate(
            [
                idx_dict["groove_sb1"],
                idx_dict["gouge_1"],
                idx_dict["groove_cb1"],
                idx_dict["groove_cb2"],
                idx_dict["gouge_2"],
                idx_dict["groove_sb2"],
            ]
        )
    if geometry_type == "block":
        return np.concatenate(
            [
                idx_dict["pzt_1"],
                idx_dict["steel_block"][: len(idx_dict["pzt_1"])],
                idx_dict["steel_block"][-len(idx_dict["pzt_1"]) :],
                idx_dict["pzt_2"],
            ]
        )
    raise ValueError(f"Unknown geometry_type: {geometry_type}")


def _material_velocity_bounds(
    modeler, initial_velocity_model, regions, idx_dict, num_x, material_policy
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare nodewise velocity limits in cm/µs, including saved overrides."""
    v_lower = np.full(num_x, -np.inf, dtype=float)
    v_upper = np.full(num_x, np.inf, dtype=float)
    is_dds = modeler.geometry_type == "dds"
    if is_dds:
        side1_params = modeler.assembly_dict["side1_params"]
        side2_params = modeler.assembly_dict["side2_params"]
        central_params = modeler.assembly_dict["central_params"]
        v_side1 = side1_params["velocity" + modeler.wave_type]
        v_side2 = side2_params["velocity" + modeler.wave_type]
        v_central = central_params["velocity" + modeler.wave_type]

    fraction = (
        float(material_policy["velocity_lower_bound_fraction"])
        if material_policy is not None
        else 0.25
    )
    vmin_update = max(1e-12, fraction * np.min(initial_velocity_model[regions]))
    fixed_lower = getattr(modeler, "independent_velocity_lower_bound_cm_us", None)
    if fixed_lower is not None:
        vmin_update = float(fixed_lower)
        if not np.isfinite(vmin_update) or vmin_update <= 0:
            raise ValueError(
                "Independent velocity lower bound must be positive and finite."
            )
    vmax_update = None if is_dds else np.max(initial_velocity_model[regions])
    v_lower[regions] = vmin_update

    if is_dds:
        # Cap gouges and grooves at the velocity of their adjacent host.
        v_upper[idx_dict["gouge_1"]] = v_side1
        v_upper[idx_dict["gouge_2"]] = v_side2
        v_upper[idx_dict["groove_sb1"]] = v_side1
        v_upper[idx_dict["groove_cb1"]] = v_central
        v_upper[idx_dict["groove_cb2"]] = v_central
        v_upper[idx_dict["groove_sb2"]] = v_side2
    else:
        v_upper[regions] = vmax_update

    if material_policy is not None:
        saved_bounds = getattr(modeler, "_restart_material_velocity_bounds", None)
        if saved_bounds is not None:
            v_lower, v_upper = (np.asarray(v).copy() for v in saved_bounds)
            if v_lower.shape != (num_x,) or v_upper.shape != (num_x,):
                raise ValueError("Saved material limits do not match the grid")
    return v_lower, v_upper
