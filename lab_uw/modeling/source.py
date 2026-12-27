"""Source for experimental mounts and effective one-dimensional simulations."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

from lab_uw.instrumentation import Pulse
from lab_uw.instrumentation.response import connection, port_response

from . import operators

if TYPE_CHECKING:
    from .grid import Grid1D


class Source:
    """Bind an optional installed transducer to its experimental role."""

    def __init__(
        self,
        transducer: dict | None = None,
        *,
        devices: tuple = (),
        position: float = 0.0,
        pzt_layer_width: float = 0.0,
        radius: int = 4,
        extension: float | None = None,
        normalization: operators.SpatialNormalization = "legacy_peak",
        boundary_mode: operators.SpatialBoundaryMode = "legacy_odd",
        stf_time: np.ndarray | None = None,
        stf_waveform: np.ndarray | None = None,
    ):
        self.transducer = deepcopy(transducer)
        self._devices = devices
        self.device = self.cable = None
        self.position = position
        self.radius = radius
        self.extension = extension
        self.pzt_layer_width = pzt_layer_width
        self.normalization = normalization
        self.boundary_mode = boundary_mode
        self.spatial_function = None
        self._time = stf_time
        self._samples = stf_waveform
        self.amplitude = 1.0
        self._calibrated_frame = None
        self.time_function = None
        self._excitation = None
        self.injection = "legacy_increment"
        self.config = None

    def configure(
        self,
        waveform: object,
        config: dict | None,
        perturbation: dict | None,
        embedding: str,
        injection: str | None,
    ) -> None:
        """Resolve the effective drive before any FD allocation."""
        amplitude = float(
            (config or {}).get(
                "source_amplitude", (perturbation or {}).get("multiplier_STF", 1.0)
            )
        )
        self.set_effective_stf(waveform, amplitude=amplitude)
        self.config = deepcopy(config)
        self.injection = (
            injection
            if injection is not None
            else (
                "body_force" if embedding == "effective_surface" else "legacy_increment"
            )
        )

    def connect(self, device: str, *, cable: str | None = None) -> None:
        """Assign a catalog connection without assuming electrical parameters."""
        self.device, self.cable = connection(self._devices, device, cable, "generator")

    def create_spatial_function(self, spatial_axis: np.ndarray, dx: float) -> None:
        """Sample the spatial weights on an axis in cm."""
        self.spatial_function = operators.spatial_weights(self, spatial_axis, dx)

    def transfer_to(self, next_grid: Grid1D) -> "Source":
        """Transfer support relative to the rigid outer block."""
        result = operators._transfer_operator(self, next_grid, False)
        for key in (
            "_time",
            "_samples",
            "time_function",
            "_calibrated_frame",
            "config",
            "_excitation",
        ):
            setattr(result, key, deepcopy(getattr(self, key)))
        return result

    @property
    def excitation(self) -> object:
        """Nominal command or recorded voltage with its own electrical reference."""
        return self._excitation

    @excitation.setter
    def excitation(self, value: object) -> None:
        if not isinstance(value, Pulse):
            if not hasattr(value, "waveform_data") or getattr(
                value, "metadata", {}
            ).get("voltage_reference") not in ("thevenin", "terminals"):
                raise ValueError(
                    "Recorded voltage requires a thevenin or terminals reference"
                )
        self._excitation = deepcopy(value)

    @property
    def stf_time(self) -> np.ndarray:
        """Original microsecond axis, independent of the FD clock."""
        if self._calibrated_frame is not None:
            return self._calibrated_frame.metadata["time_ax_waveform"]
        return self._time

    @property
    def stf_waveform(self) -> np.ndarray:
        """Effective samples before the optional numerical multiplier."""
        if self._calibrated_frame is not None:
            return self._calibrated_frame.waveform_data
        return self._samples

    @property
    def calibration(self) -> dict | None:
        """Calibration attached to the original samples."""
        if self._calibrated_frame is not None:
            return self._calibrated_frame.metadata["source_calibration"]
        return None

    def verified_calibration(self) -> dict | None:
        """Verify provenance against the effective waveform before persistence."""
        if self.calibration is None:
            return None
        if self.amplitude != 1.0:
            raise ValueError("A calibrated source requires unit gain")
        return self._calibrated_frame.verified_calibration()

    def set_effective_stf(self, waveform: object, *, amplitude: float = 1.0) -> None:
        """Keep original samples and gain separate. Reject altered calibrations."""
        meta = waveform.metadata.get("source_calibration")
        frame = None
        if meta is not None:
            frame = deepcopy(getattr(waveform, "frame", waveform))
            if not hasattr(frame, "verified_calibration"):
                raise ValueError(
                    "A calibrated source requires a verified waveform frame"
                )
            frame.verified_calibration()
        if meta is not None and amplitude != 1.0:
            raise ValueError(
                "Il guadagno è già nella sorgente calibrata: "
                "source_amplitude deve essere 1."
            )
        time = np.array(waveform.metadata["time_ax_waveform"], copy=True)
        samples = np.array(waveform.waveform_data, copy=True)
        self._time, self._samples = (time, samples) if frame is None else (None, None)
        self.amplitude = amplitude
        self._calibrated_frame = frame
        self.time_function = None

    def interpolate_time_function(self, dt: float, simulation_time: np.ndarray):
        """
        Interpolate the source time function to match the simulation
        time discretization.

        Args:
            dt (float): Time step size of the simulation.
            simulation_time (np.ndarray): Simulation time array.
        """
        stf_time = np.asarray(self.stf_time, dtype=float).reshape(-1)
        stf_waveform = np.asarray(
            self.stf_waveform * self.amplitude, dtype=float
        ).reshape(-1)
        simulation_time = np.asarray(simulation_time, dtype=float).reshape(-1)

        if stf_time.size != stf_waveform.size:
            raise ValueError("STF time and waveform must have the same length")
        if stf_time.size < 2 or np.any(np.diff(stf_time) <= 0):
            raise ValueError("STF time axis must be strictly increasing")

        # The HDF5 wavelet keeps the absolute experimental arrival time
        # for
        # provenance.  Numerically it is an effective source and must
        # start at
        # simulation time zero.
        relative_stf_time = stf_time - stf_time[0]
        self.time_function = np.interp(
            simulation_time,
            relative_stf_time,
            stf_waveform,
            left=0.0,
            right=0.0,
        )

    def prepare(
        self,
        grid: Grid1D,
        width: float,
        embedding: str,
        config: dict,
        perturbation: dict,
    ) -> None:
        """Bind numerical support in cm without changing physical mounting data."""
        effective = embedding == "effective_surface"
        self.grid = grid
        self.pzt_layer_width = width
        self.boundary_mode = config.get(
            "spatial_boundary_mode", "truncate" if effective else "legacy_odd"
        )
        default = "integral" if self.injection == "body_force" else "sum"
        norm = config.get(
            "spatial_normalization", default if effective else "legacy_peak"
        )
        self.normalization = config.get("source_normalization", norm)
        offset = perturbation.get("position2edge_transmitter", 0.0)
        position = 0.0 if effective else width + offset * width
        self.position = float(config.get("source_position_cm", position))
        self.radius, self.extension = operators._spatial_support(
            role="source",
            config=config,
            embedding_mode=embedding,
            pzt_layer_width=width,
            dx=grid.dx,
            radius_factor=perturbation.get("radius_factor_transmitter", 1.0),
            spreading_factor=perturbation.get("spreading_factor_transmitter", 0.1),
        )
        self.create_spatial_function(grid.spatial_axis, grid.dx)

    def compute_response(
        self, s: np.ndarray, properties: dict, mount: dict, *, reference=None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return force per Thevenin volt (N/V) and impedance (N s/m) at s in 1/s."""
        return port_response(
            s, properties, mount, transmitting=True, reference=reference
        )
