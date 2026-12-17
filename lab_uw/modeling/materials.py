"""Sample physical constituents on a fixed grid in cm, µs and g."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .dds import DDS
from .grid import Grid1D
from .medium import GougeLayer, HomogeneousMedium, Medium


def require_elastic_solid(nu: float | None) -> None:
    """Distinguish unknown viscosity from measured zero without modeling solid loss."""
    if nu not in (None, 0):
        raise ValueError("The FD elastic blocks require zero or unknown nu")


def _solid(block, wave, density):
    require_elastic_solid(block.nu)
    return block.velocity(wave), block.rho if density else 1.0


def _sample(values, xi, nodes):
    if values is None:
        raise ValueError("Missing physical gouge property")
    if np.isscalar(values):
        return values
    if not nodes.size or nodes[0] < xi[0] or nodes[-1] > xi[-1]:
        raise ValueError("Profile does not cover propagation nodes")
    return np.interp(nodes, xi, values)


def _layer(layer, grid, name, wave, density):
    nodes = grid.normalized_position(name)
    xi = layer.normalized_position
    return (
        _sample(layer.velocity(wave), xi, nodes),
        _sample(layer.rho, xi, nodes) if density else 1.0,
        _sample(layer.nu, xi, nodes),
    )


def _transducer_properties(transducers, grid, wave, density):
    if not grid.pzt_thickness_cm:
        return None
    if not transducers or set(transducers) != {"tx", "rx"}:
        raise ValueError("Explicit stack requires tx and rx")
    pair = []
    for sensor in transducers.values():
        if (
            sensor["wave_type"] != wave
            or sensor["thickness_cm"] != grid.pzt_thickness_cm
        ):
            raise ValueError("Incompatible PZT wave or thickness")
        props = sensor["physical_constants"]
        require_elastic_solid(props.get("nu"))
        speed = props.get("c_" + wave.lower())
        rho = props.get("rho") if density else 1.0
        if speed is None or rho is None:
            raise ValueError("Missing PZT rho or speed")
        pair.append((speed, rho))
    if pair[0] != pair[1]:
        raise ValueError("Explicit stack requires matching PZT properties")
    return pair[0]


def _edge(value, index):
    return value[index] if isinstance(value, np.ndarray) else float(value)


def _ramp(size, solid, gap, toward_gap):
    """Use the facing gouge sample and retain the starting density at size one."""
    c, rho = solid
    speed, density, nu = gap
    edge = 0 if toward_gap else -1
    right = (_edge(speed, edge), _edge(density, edge), _edge(nu, edge))
    left = (float(c), float(rho), 0.0)
    if not toward_gap:
        left, right = right, left
    if size == 1:
        return _edge(speed, edge), left[1], _edge(nu, edge)
    f = np.linspace(0.0, 1.0, size)
    c2 = (1.0 - f) * (left[0] * left[0]) + f * (right[0] * right[0])
    return (
        np.sqrt(c2),
        np.linspace(left[1], right[1], size),
        (1.0 - f) * left[2] + f * right[2],
    )


def _checked(values, grid, name):
    values = np.asarray(values, dtype=float)
    if values.shape != grid.spatial_axis.shape or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite vector on the propagation grid")
    if values.min() < 0 or (name != "nu" and values.min() == 0):
        raise ValueError(f"Invalid {name} field")
    return values.copy()


class MaterialModel1D:
    """Nodal material fields. Effective transition values may evolve independently."""

    def __init__(
        self, grid: Grid1D, *, velocity: np.ndarray, density: np.ndarray, nu: np.ndarray
    ):
        self.grid = grid
        self.velocity_array = _checked(velocity, grid, "velocity")
        self.density_array = _checked(density, grid, "density")
        self.damping_array = _checked(nu, grid, "nu")
        self.diagnostic_partition_only = False

    @property
    def x(self) -> np.ndarray:
        """Coordinates shared with the grid during inversion and restoration."""
        return self.grid.spatial_axis

    @x.setter
    def x(self, values: np.ndarray) -> None:
        self.grid.spatial_axis = values

    @property
    def idx_dict(self) -> dict[str, np.ndarray]:
        """Region memberships used by existing inversion and restart paths."""
        return self.grid.idx_dict

    @idx_dict.setter
    def idx_dict(self, values: dict[str, np.ndarray]) -> None:
        self.grid.idx_dict = values

    @classmethod
    def from_medium(
        cls,
        medium: Medium,
        grid: Grid1D,
        *,
        wave_type: str,
        transition: str = "ramp",
        density_model_enabled: bool = True,
        transducers: Mapping[str, dict] | None = None,
    ) -> MaterialModel1D:
        """Sample material profiles at physical node positions, without transport."""
        if transition != "ramp":
            raise ValueError("Only ramp transitions define FD fields")
        grid = grid._for_medium(medium)
        density = density_model_enabled
        pzt = _transducer_properties(transducers, grid, wave_type, density)
        if isinstance(medium, HomogeneousMedium):
            return cls._block(grid, _solid(medium, wave_type, density), pzt)
        if isinstance(medium, GougeLayer):
            fields = _layer(medium, grid, "gouge", wave_type, density)
            shape = grid.spatial_axis.shape
            c, rho, nu = (np.broadcast_to(v, shape) for v in fields)
            return cls(grid, velocity=c, density=rho, nu=nu)
        if not isinstance(medium, DDS):
            raise ValueError("Unsupported medium")
        solids = tuple(
            _solid(b, wave_type, density)
            for b in (medium.side1, medium.central, medium.side2)
        )
        gaps = tuple(
            _layer(g, grid, f"gouge_{i}", wave_type, density)
            for i, g in enumerate((medium.gouge1, medium.gouge2), 1)
        )
        return cls._dds(grid, solids, gaps, pzt)

    @classmethod
    def _block(cls, grid, solid, pzt):
        c, rho = (np.full_like(grid.spatial_axis, v, dtype=float) for v in solid)
        if pzt is not None:
            # At exact bonds the region on the right owns the material.
            for name, values in (("pzt_1", pzt), ("block", solid), ("pzt_2", pzt)):
                nodes = grid.idx_dict[name]
                c[nodes], rho[nodes] = values
        return cls(grid, velocity=c, density=rho, nu=np.zeros_like(c))

    @classmethod
    def _dds(cls, grid, solids, gaps, pzt):
        """Apply the historical field-specific priority at shared stack nodes."""
        c, rho, nu = (np.zeros_like(grid.spatial_axis, dtype=float) for _ in range(3))
        idx = grid.idx_dict
        if pzt is not None:
            c[idx["pzt_1"]], rho[idx["pzt_1"]] = pzt
        for name, solid in zip(
            ("side_block_1", "central_block", "side_block_2"), solids, strict=True
        ):
            c[idx[name]], rho[idx[name]] = solid
        for i, (before, after) in enumerate(
            (("groove_sb1", "groove_cb1"), ("groove_cb2", "groove_sb2"))
        ):
            left, right = idx[before], idx[after]
            nodes = idx[f"gouge_{i + 1}"]
            gap = gaps[i]
            if any(np.ndim(v) and np.shape(v) != nodes.shape for v in gap):
                raise ValueError(f"Gouge {i + 1} profile must match its nodal indices")
            left_c, left_rho, left_nu = _ramp(left.size, solids[i], gap, True)
            right_c, right_rho, right_nu = _ramp(right.size, solids[i + 1], gap, False)
            # Closed stack intervals overlap at their common contact.
            c[left], c[right] = left_c, right_c
            rho[left] = left_rho
            # Gouge 1 owns damping at its entrance. At the second entrance
            # the central transition takes precedence, including one-node ramps.
            if i == 0:
                nu[left] = left_nu
            if nodes.size:
                c[nodes], rho[nodes], nu[nodes] = gap
            rho[right], nu[right] = right_rho, right_nu
            if i == 1:
                nu[left] = left_nu
        if pzt is not None:
            c[idx["pzt_2"]], rho[idx["pzt_2"]] = pzt
        return cls(grid, velocity=c, density=rho, nu=nu)

    def _transfer_field(self, grid, values, method, field):
        """Reproduce FD ownership at shared nodes without rebuilding ramps."""
        result = np.full(grid.total_grid_points, np.nan)
        for name in grid.region_names:
            old, new = self.idx_dict[name], grid.idx_dict[name]
            if not name.startswith("gouge_"):
                result[new] = values[old]
        for name in ("gouge_1", "gouge_2"):
            if not self.idx_dict[name].size:
                raise ValueError("No transferable gouge samples")
            nodes = grid.idx_dict[name]
            samples = self._gap_samples(grid, name, values, method)
            if grid.embedding == "legacy_stack":
                # Gap velocity wins at both ends. The outgoing groove owns
                # density and damping. At gap 2 it also owns entrance damping.
                owns = np.isnan(result[nodes])
                if field == "velocity":
                    owns[:] = True
                elif field != "nu" or name == "gouge_1":
                    owns[0] = True
                nodes, samples = nodes[owns], samples[owns]
            result[nodes] = samples
        return result

    def _gap_samples(self, grid, name, values, method):
        old = values[self.idx_dict[name]]
        count = grid.idx_dict[name].size
        if old.size == count:
            return old
        if method == "central_boundary":
            if count > old.size:
                raise ValueError("central_boundary does not support insertion")
            return old[:count] if name == "gouge_1" else old[-count:]
        return np.interp(
            grid.normalized_position(name), self.grid.normalized_position(name), old
        )

    def transfer_to(self, next_grid: Grid1D, method: str = "affine") -> MaterialModel1D:
        """Initialize independent c, rho and nu fields on an adapted grid."""
        next_grid._require_origin(self.grid)
        if self.diagnostic_partition_only or method not in (
            "affine",
            "central_boundary",
        ):
            raise ValueError(
                "Expected FD fields and affine or central_boundary transfer"
            )
        return MaterialModel1D(
            next_grid,
            velocity=self._transfer_field(
                next_grid, self.velocity_array, method, "velocity"
            ),
            density=self._transfer_field(
                next_grid, self.density_array, method, "density"
            ),
            nu=self._transfer_field(next_grid, self.damping_array, method, "nu"),
        )

    def with_properties(
        self,
        *,
        velocity: np.ndarray | None = None,
        density: np.ndarray | None = None,
        nu: np.ndarray | None = None,
    ) -> MaterialModel1D:
        """Copy an independent trial on the same grid, retaining unspecified fields."""
        trial = MaterialModel1D(
            self.grid,
            velocity=self.velocity_array if velocity is None else velocity,
            density=self.density_array if density is None else density,
            nu=self.damping_array if nu is None else nu,
        )
        trial.diagnostic_partition_only = self.diagnostic_partition_only
        return trial
