"""Numerical axes in cm and µs, independent of material parameter sampling."""

from __future__ import annotations

from copy import copy, deepcopy
from hashlib import blake2b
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
        self._medium = None
        self._origin = None
        self._generation = object()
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
        grid._medium = medium
        grid._initial_starts = grid.layer_starts.copy()
        grid._offsets = np.zeros_like(grid.layer_starts, dtype=int)
        grid._prepared = grid._signature()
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
        """Check exact physical spans separately from the prepared lattice."""
        if self.medium is None or _physical_regions(self.medium) != _physical_regions(
            medium
        ):
            raise ValueError("Grid and physical regions differ")
        if self._signature() != self._prepared:
            raise ValueError("Modified numerical partition or adaptation provenance")

    def _for_medium(self, medium):
        """Bind a replacement prescription without modifying the accepted grid."""
        self._check_geometry(medium)
        if medium is self.medium:
            return self
        grid = deepcopy(self)
        grid._medium = medium
        grid._prepared = grid._signature()
        return grid

    @property
    def medium(self) -> Medium | None:
        """Physical input for this generation, independent of lattice rounding."""
        return self._medium

    def region_thickness_cm(self, name: str) -> float:
        """Return the realized numerical span, independent of endpoint ownership."""
        i = self.region_names.index(name)
        return float(self.layer_starts[i + 1] - self.layer_starts[i])

    def _gap_change(self, name, thickness):
        """Keep the original subcell phase when adding or removing intervals."""
        span = self.region_thickness_cm(name)
        tolerance = 4 * np.spacing(self.length_cm) / self.dx
        difference = (thickness - span) / self.dx
        if abs(difference) <= 0.51 + tolerance:
            return 0
        # Round the target interval count, keeping any initial subcell offset.
        intervals = max(1, int(np.floor(span / self.dx + 0.5 + tolerance)))
        phase = span / self.dx - intervals
        if abs(phase) <= tolerance:
            phase = 0.0
        target = int(np.rint(thickness / self.dx - phase))
        minimum = max(1 - self.idx_dict[name].size, 1 - intervals)
        return max(minimum, target - intervals)

    def _signature(self):
        """Identify one prepared partition, including its mutable legacy arrays."""
        return (
            self._generation,
            self._origin,
            self.medium,
            self.grid_len,
            blake2b(self._initial_starts).digest(),
            blake2b(self._offsets).digest(),
            self.total_grid_points,
            self.embedding,
            self.pzt_thickness_cm,
            self.dx,
            self.region_names,
            blake2b(self.layer_starts).digest(),
            blake2b(self.spatial_axis).digest(),
            tuple((k, blake2b(v).digest()) for k, v in self.idx_dict.items()),
        )

    def _require_origin(self, grid):
        if (
            grid is None
            or self._origin is not grid._generation
            or grid._signature() != grid._prepared
            or self._signature() != self._prepared
        ):
            raise ValueError("Incompatible originating grid")

    def _bind_runtime_partition(
        self, medium: DDS, seed_grid: Grid1D | None = None
    ) -> None:
        """Rebind an existing worker mesh after loading its exact public arrays."""
        self._check_prescriptions(medium)
        seed = self if seed_grid is None else seed_grid
        if seed.dx != self.dx or seed.region_names != self.region_names:
            raise ValueError("Saved partition does not match the seed grid")
        initial = seed._initial_starts
        shift = np.rint((self.layer_starts - initial) / self.dx).astype(int)
        expected = initial + shift * self.dx
        if not np.allclose(
            expected, self.layer_starts, rtol=0, atol=8 * np.spacing(self.length_cm)
        ):
            raise ValueError("Saved partition does not match the seed grid phase")
        if any(
            np.diff(shift)[i]
            for i, key in enumerate(self.region_names)
            if not key.startswith("gouge_")
        ):
            raise ValueError("Saved rigid regions changed")
        self._initial_starts = initial.copy()
        self._offsets = shift
        self._medium = medium
        self._generation = object()
        self._origin = object()
        self._prepared = self._signature()

    def _check_prescriptions(self, next_medium):
        """Compare physical inputs only. Accepted nodal estimates may differ."""
        for role in ("gouge1", "gouge2"):
            old, new = getattr(self.medium, role), getattr(next_medium, role)
            for name in ("rho", "c_s", "c_p", "nu", "normalized_position"):
                if not np.array_equal(getattr(old, name), getattr(new, name)):
                    raise ValueError(
                        f"Changed {role}.{name} requires MaterialModel1D.from_medium"
                    )

    def adapt(
        self, next_medium: DDS, *, hysteresis_grid: Grid1D | None = None
    ) -> Grid1D:
        """Return a fixed-dx DDS partition with independent layer hysteresis."""
        if not isinstance(self.medium, DDS) or not isinstance(next_medium, DDS):
            raise ValueError("Adaptation requires a physical DDS grid")
        if any(
            getattr(self.medium, k) != getattr(next_medium, k)
            for k in ("side1", "central", "side2")
        ):
            raise ValueError("Adaptation requires unchanged rigid blocks")
        if self._signature() != self._prepared:
            raise ValueError("Modified grid requires reconstruction")
        self._check_prescriptions(next_medium)
        current = self if hysteresis_grid is None else hysteresis_grid
        if current is not self:
            current._require_origin(self)
        changes = {}
        for name, layer in (
            ("gouge_1", next_medium.gouge1),
            ("gouge_2", next_medium.gouge2),
        ):
            # Apply hysteresis at the last published partition. Translate the
            # resulting count back to a delta from the original profile donor.
            delta = current._gap_change(name, layer.length_cm)
            changes[name] = (
                current.idx_dict[name].size + delta - self.idx_dict[name].size
            )
        grid = copy(self)
        grid._medium = next_medium
        grid._origin = self._generation
        grid._generation = object()
        grid.idx_dict = {}
        grid.layer_starts = self.layer_starts.copy()
        grid._offsets = self._offsets.copy()
        shift = 0
        for i, name in enumerate(self.region_names):
            nodes = self.idx_dict[name]
            delta = changes.get(name, 0)
            if delta:
                if not nodes.size:
                    raise ValueError("Cannot adapt an unresolved gouge")
                nodes = nodes[0] + np.arange(nodes.size + delta)
            grid.idx_dict[name] = nodes + shift
            shift += delta
            grid._offsets[i + 1] += shift
            grid.layer_starts[i + 1] = (
                self._initial_starts[i + 1] + grid._offsets[i + 1] * self.dx
            )
        grid.idx_dict.setdefault("pzt_1", np.empty(0, dtype=int))
        grid.idx_dict.setdefault("pzt_2", np.empty(0, dtype=int))
        grid.total_grid_points += shift
        grid.spatial_axis = np.arange(grid.total_grid_points) * self.dx
        if not shift:
            grid.spatial_axis = self.spatial_axis.copy()
        grid.grid_len = grid.length_cm
        grid._prepared = grid._signature()
        return grid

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
        tolerance = 8 * np.spacing(self.length_cm) if self._origin else 0
        if x[0] < left - tolerance or x[-1] > right + tolerance:
            raise ValueError("Nodes outside the region require explicit transfer")
        return np.clip((x - left) / (right - left), 0.0, 1.0)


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
