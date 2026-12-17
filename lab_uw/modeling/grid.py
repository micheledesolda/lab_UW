"""Numerical axes in cm and µs, independent of material parameter sampling."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from .dds import DDS, REGIONS
from .medium import GougeLayer, HomogeneousMedium, Medium, _positive


def model_grid_length(sample_dimensions, embedding_mode, pzt_width) -> float:
    """Return the FD span including explicit exterior layers only."""
    total_length = float(np.sum(sample_dimensions))
    if embedding_mode == "legacy_stack":
        total_length += 2 * pzt_width
    return total_length


def _count(value, name):
    if not isinstance(value, Integral) or value < 2:
        raise ValueError(f"{name} must be an integer of at least two")
    return int(value)


def _resolution(length, cmin, fmax, ppt, intervals, dx):
    wavelength = any(v is not None for v in (cmin, fmax, ppt))
    if sum((wavelength, intervals is not None, dx is not None)) != 1:
        raise ValueError("Choose exactly one resolution: wavelength, intervals or dx")
    if intervals is not None:
        return _count(intervals, "intervals"), None
    if wavelength:
        _positive(cmin, "minimum_velocity")
        _positive(fmax, "maximum_frequency")
        dx = (float(cmin) / float(fmax)) / _count(ppt, "points_per_wavelength")
    _positive(dx, "dx")
    return max(2, int(np.ceil(length / dx))), float(dx)


def _physical_regions(medium):
    if isinstance(medium, DDS):
        return REGIONS, medium.region_thicknesses_cm
    if isinstance(medium, HomogeneousMedium) and not medium.toothed_faces:
        return ("block",), (medium.length_cm,)
    if isinstance(medium, GougeLayer):
        return ("gouge",), (medium.length_cm,)
    raise ValueError("A toothed solid requires its DDS contact materials")


class Grid1D:
    """Uniform closed spatial axis with explicit numerical region ownership."""

    def __init__(
        self,
        cmin: float | None = None,
        fmax: float | None = None,
        grid_len: float | None = None,
        ppt: int | None = None,
        *,
        intervals: int | None = None,
        dx: float | None = None,
    ):
        _positive(grid_len, "grid_len")
        self.grid_len = float(grid_len)
        self.cmin, self.fmax, self.ppt = cmin, fmax, ppt
        count, self.requested_dx = _resolution(
            self.grid_len, cmin, fmax, ppt, intervals, dx
        )
        self.spatial_axis = np.linspace(0.0, self.grid_len, count + 1)
        self.dx = self.spatial_axis[1] - self.spatial_axis[0]
        self.total_grid_points = count + 1
        self.region_names = ()
        self.idx_dict = {}
        self.layer_starts = np.empty(0)
        self.pzt_thickness_cm = 0.0
        self.embedding = "effective_surface"

    @classmethod
    def from_medium(
        cls,
        medium: Medium,
        *,
        minimum_velocity: float | None = None,
        maximum_frequency: float | None = None,
        points_per_wavelength: int | None = None,
        intervals: int | None = None,
        dx: float | None = None,
        embedding: str = "effective_surface",
        pzt_thickness_cm: float = 0.0,
    ) -> Grid1D:
        """Choose a wavelength bound, interval count or upper bound on dx in cm."""
        names, thicknesses = _physical_regions(medium)
        _positive(pzt_thickness_cm, "pzt_thickness_cm", zero=True)
        if embedding not in ("legacy_stack", "effective_surface"):
            raise ValueError("Unknown embedding")
        if pzt_thickness_cm and (
            embedding == "effective_surface" or isinstance(medium, GougeLayer)
        ):
            raise ValueError("PZT layers require block bonding surfaces")
        length = medium.length_cm + 2 * pzt_thickness_cm
        grid = cls(
            minimum_velocity,
            maximum_frequency,
            length,
            points_per_wavelength,
            intervals=intervals,
            dx=dx,
        )
        grid._partition(names, thicknesses, embedding, pzt_thickness_cm)
        return grid

    @property
    def interval_count(self) -> int:
        return self.total_grid_points - 1

    @property
    def length_cm(self) -> float:
        return float(self.spatial_axis[-1] - self.spatial_axis[0])

    @property
    def transition_regions(self) -> tuple[str, ...]:
        return tuple(name for name in self.region_names if name.startswith("groove_"))

    def _partition(self, names, thicknesses, embedding, width):
        """Keep closed stack memberships and disjoint effective intervals."""
        self.embedding = embedding
        self.pzt_thickness_cm = width
        if width:
            names = ("pzt_1", *names, "pzt_2")
            thicknesses = (width, *thicknesses, width)
        self.region_names = tuple(names)
        self.layer_starts = np.cumsum((0.0, *thicknesses))
        self.idx_dict = {}
        x = self.spatial_axis
        for i, name in enumerate(names):
            left, right = self.layer_starts[i : i + 2]
            if left == right:
                indices = np.empty(0, dtype=int)
            elif i == len(names) - 1:
                indices = np.flatnonzero(x >= left)
            elif embedding == "legacy_stack":
                indices = np.flatnonzero((x >= left) & (x <= right))
            else:
                indices = np.flatnonzero((x >= left) & (x < right))
            self.idx_dict[name] = indices
        for name in ("pzt_1", "pzt_2"):
            self.idx_dict.setdefault(name, np.empty(0, dtype=int))

    def _check_geometry(self, medium):
        names, lengths = _physical_regions(medium)
        width = self.pzt_thickness_cm
        if width:
            names = ("pzt_1", *names, "pzt_2")
            lengths = (width, *lengths, width)
        if self.region_names != names or not np.array_equal(
            self.layer_starts, np.cumsum((0.0, *lengths))
        ):
            raise ValueError("Grid and physical regions differ")
        if (
            self.spatial_axis[0] != 0.0
            or self.length_cm != medium.length_cm + 2 * width
        ):
            raise ValueError("Grid and physical lengths differ")

    def region_indices(self, name: str) -> np.ndarray:
        """Return the node indices assigned to a material region."""
        return self.idx_dict[name].copy()

    def region_coordinates(self, name: str) -> np.ndarray:
        """Return propagation coordinates in cm."""
        return self.spatial_axis[self.idx_dict[name]]

    def normalized_position(self, name: str) -> np.ndarray:
        """Measure local positions relative to boundaries, not sample ranks."""
        i = self.region_names.index(name)
        left, right = self.layer_starts[i : i + 2]
        x = self.region_coordinates(name)
        if not x.size:
            return x
        if not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
            raise ValueError("Expected finite increasing propagation coordinates")
        if x[0] < left or x[-1] > right:
            raise ValueError("Nodes outside the region require explicit transfer")
        return (x - left) / (right - left)


class SimulationTime:
    """Observation-aligned clock for the explicit Kelvin–Voigt stencil."""

    def __init__(
        self,
        observed_time: np.ndarray,
        dx: float,
        max_velocity: float,
        maximum_nu: float = 0.0,
        cfl_factor: float = 0.4,
        *,
        dt: float | None = None,
    ):
        for value, name in (
            (dx, "dx"),
            (max_velocity, "max_velocity"),
            (cfl_factor, "cfl_factor"),
        ):
            _positive(value, name)
        if cfl_factor > 1:
            raise ValueError("cfl_factor cannot exceed unity")
        _positive(maximum_nu, "maximum_nu", zero=True)
        self.dx = dx
        self.max_velocity = max_velocity
        self.maximum_nu = maximum_nu
        self.cfl_factor = cfl_factor
        self.observed_time = np.asarray(observed_time, dtype=float).copy()
        self._prepare_clock(dt)

    @property
    def maximum_dt(self) -> float:
        """Positive root of c² dt² + 2 nu dt = (dx CFL)² in µs."""
        if not self.maximum_nu:
            return self.cfl_factor * self.dx / self.max_velocity
        a = self.max_velocity**2
        b = 2.0 * self.maximum_nu
        c = -((self.dx * self.cfl_factor) ** 2)
        root = np.sqrt(b * b - 4.0 * a * c)
        # Keep historical rounding except in the cancellation regime.
        if root - b <= 1e-8 * b:
            return -2 * c / (root + b)
        return (-b + root) / (2.0 * a)

    def _prepare_clock(self, dt):
        time = self.observed_time
        if time.ndim != 1 or time.size < 2 or not np.isfinite(time).all():
            raise ValueError("Expected at least two finite observation times")
        steps = np.diff(time)
        if np.any(steps <= 0):
            raise ValueError("Observation times must increase strictly")
        elapsed = time - time[0]
        if dt is None:
            dt = steps[0] / np.ceil(steps[0] / self.maximum_dt)
            ticks = self._aligned_ticks(elapsed, dt)
            if ticks is None:
                # Subtraction at a translated origin can bias the first interval.
                spacing = elapsed[-1] / steps.size
                stride = np.ceil(spacing / self.maximum_dt)
                dt = spacing / stride
                ticks = self._aligned_ticks(elapsed, dt)
                if ticks is not None and np.any(np.diff(ticks) != stride):
                    raise ValueError("Full-span estimate requires uniform alignment")
        else:
            _positive(dt, "dt")
            if dt > self.maximum_dt:
                raise ValueError("Prescribed dt exceeds the stability bound")
            ticks = self._aligned_ticks(elapsed, dt)
        if ticks is None:
            raise ValueError("Simulation ticks must align all observation samples")
        self.dt = dt
        self.simulation_time = np.arange(int(ticks[-1]) + 1, dtype=float) * dt
        self.num_t = len(self.simulation_time)

    @staticmethod
    def _aligned_ticks(elapsed, dt):
        """Return distinct simulation ticks only for an aligned observation axis."""
        samples = elapsed / dt
        ticks = np.rint(samples)
        if np.any(np.diff(ticks) < 1) or not np.allclose(
            samples, ticks, rtol=0.0, atol=1e-8
        ):
            return None
        return ticks
