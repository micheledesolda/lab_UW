"""Geometry updates for the one-dimensional model grid."""

from abc import ABC, abstractmethod
from copy import deepcopy
from pathlib import Path
from typing import (
    Any,
    Dict,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np


class VelocityModel1DBase(ABC):
    """Build material fields on a grid in cm.

    The region indices select nodes of x. At each node, velocity is in
    cm/µs, Kelvin–Voigt damping in cm²/µs and density in g/cm³ when
    supplied in physical units.
    """

    def __init__(
        self,
        x: np.ndarray,
        sample_dimensions: Tuple[float, ...],
        pzt_layer_width: float,
        pla_layer_width: float,
        pzt_velocity: float,
        pla_velocity: float,
        outfile_path: Optional[Path] = None,
    ):
        self.x = x
        self.sample_dimensions = sample_dimensions

        self.pzt_layer_width = float(pzt_layer_width)
        self.pla_layer_width = float(pla_layer_width)

        self.pzt_velocity = float(pzt_velocity)
        self.pla_velocity = float(pla_velocity)

        self.outfile_path = outfile_path

        self.layer_starts: Optional[np.ndarray] = None
        self.idx_dict: Dict[str, np.ndarray] = {}
        self.velocity_array: Optional[np.ndarray] = None
        self.damping_array: Optional[np.ndarray] = None
        self.density_array: Optional[np.ndarray] = None

    @abstractmethod
    def build_velocity_model(self):
        pass

    @abstractmethod
    def compute_layer_positions(self):
        pass

    @abstractmethod
    def define_region_indices(self):
        pass

    @abstractmethod
    def initialize_velocity_array(self):
        pass

    @abstractmethod
    def assign_velocities(self):
        pass

    @abstractmethod
    def apply_smoothing_between(self):
        pass

    def assign_constant_velocity(self, region_name: str, velocity: float):
        """
        Assign a uniform velocity to 'region_name' if it exists in
        self.idx_dict.
        """
        indices = self.idx_dict.get(region_name, [])
        if indices.size:
            self.velocity_array[indices] = velocity

    def _smooth_velocity_interface(
        self,
        region_from,
        region_to,
        n_smooth,
        vel_from,
        vel_to,
    ):
        if region_from not in self.idx_dict or region_to not in self.idx_dict:
            return
        idx_from = np.sort(self.idx_dict[region_from])
        idx_to = np.sort(self.idx_dict[region_to])
        if idx_from.size == 0 or idx_to.size == 0:
            return
        tail_size = min(n_smooth, idx_from.size)
        head_size = min(n_smooth, idx_to.size)
        boundary = np.concatenate([idx_from[-tail_size:], idx_to[:head_size]])
        if boundary.size >= 2:
            self.velocity_array[boundary] = np.linspace(
                vel_from, vel_to, boundary.size
            )

    def plot(
        self,
        model,
        outfile_path: Optional[str] = None,
        quantity: str = "velocity",
    ):
        if outfile_path is None:
            outfile_path = self.outfile_path

        from lab_uw.visualization.models import ModelPlotter

        ModelPlotter().plot_velocity_model(
            x=self.x,
            c=model,
            idx_dict=self.idx_dict,
            dx=self.x[1] - self.x[0],
            pzt_layer_width=self.pzt_layer_width,
            pla_layer_width=self.pla_layer_width,
            outfile_path=outfile_path,
            quantity=quantity,
        )


class VelocityModel1D_SingleBlock(VelocityModel1DBase):
    """
    Single-block 1D velocity model:
      PLA -> PZT -> BLOCK -> PZT -> PLA
    with the 'apply_smoothing(region_from, region_to, n_smooth)'
    approach.
    """

    def __init__(
        self,
        x: np.ndarray,
        sample_dimensions: Tuple[float],
        x_transmitter: float,
        x_receiver: float,
        pzt_layer_width: float,
        pla_layer_width: float,
        block_velocity: float,
        pzt_velocity: float,
        pla_velocity: float,
        plotting: bool = False,
        outfile_path: Optional[Path] = None,
        block_density: float = 1.0,
        pzt_density: float = 1.0,
        pla_density: float = 1.0,
    ):

        super().__init__(
            x=x,
            sample_dimensions=sample_dimensions,
            pzt_layer_width=pzt_layer_width,
            pla_layer_width=pla_layer_width,
            pzt_velocity=pzt_velocity,
            pla_velocity=pla_velocity,
            outfile_path=outfile_path,
        )

        self.block_velocity = float(block_velocity)
        self.block_density = float(block_density)
        self.pzt_density = float(pzt_density)
        self.pla_density = float(pla_density)
        self.x_transmitter = x_transmitter
        self.x_receiver = x_receiver
        self.plotting = plotting
        self.velocity_array: np.ndarray = None
        self.damping_array: np.ndarray = None
        self.density_array: np.ndarray = None

        # Build the model
        self.build_velocity_model()

    def build_velocity_model(self):
        """
        Master method that calls all steps in order.
        """
        self.compute_layer_positions()
        self.define_region_indices()
        self.initialize_velocity_array()
        self.assign_velocities()

        # Patch final index if needed
        if len(self.x) > 1:
            self.velocity_array[-1] = self.velocity_array[-2]

        self.initialize_damping_array()
        self.initialize_density_array()
        self.assign_densities()

    def compute_layer_positions(self):
        """
        [PLA, PZT, BLOCK, PZT, PLA].
        Possibly adjust block length by x_transmitter/x_receiver if
        desired.
        """
        if len(self.sample_dimensions) != 1:
            raise ValueError(
                "Expected exactly 1 item in sample_dimensions for "
                "single-block model."
            )

        block_total_length = self.sample_dimensions[0]
        # block_length = block_total_length - (self.x_transmitter +
        # self.x_receiver)
        block_length = block_total_length

        self.layer_thicknesses = [
            self.pla_layer_width,
            self.pzt_layer_width,
            block_length,
            self.pzt_layer_width,
            self.pla_layer_width,
        ]
        self.layer_starts = np.concatenate(
            ([0.0], np.cumsum(self.layer_thicknesses))
        )

    def define_region_indices(self):
        x = self.x
        regions = ["pla_1", "pzt_1", "block", "pzt_2", "pla_2"]
        self.idx_dict.clear()
        for i, region in enumerate(regions):
            start = self.layer_starts[i]
            end = self.layer_starts[i + 1]
            idx = np.where((x >= start) & (x <= end))[0]
            self.idx_dict[region] = idx

    def initialize_velocity_array(self):
        self.velocity_array = self.block_velocity * np.ones_like(self.x)

    def initialize_damping_array(self):
        self.damping_array = np.zeros_like(self.x)

    def initialize_density_array(self):
        self.density_array = self.block_density * np.ones_like(self.x)

    def assign_densities(self):
        density_map = {
            "pla_1": self.pla_density,
            "pzt_1": self.pzt_density,
            "block": self.block_density,
            "pzt_2": self.pzt_density,
            "pla_2": self.pla_density,
        }
        for region, density in density_map.items():
            indices = self.idx_dict.get(region, np.array([], dtype=int))
            self.density_array[indices] = density
        if len(self.x) > 1:
            self.density_array[-1] = self.density_array[-2]

    def assign_velocities(self):
        self.assign_constant_velocity("pla_1", self.pla_velocity)
        self.assign_constant_velocity("pzt_1", self.pzt_velocity)
        self.assign_constant_velocity("block", self.block_velocity)
        self.assign_constant_velocity("pzt_2", self.pzt_velocity)
        self.assign_constant_velocity("pla_2", self.pla_velocity)

        # Patch final index if needed
        if len(self.x) > 1:
            self.velocity_array[-1] = self.velocity_array[-2]

    def apply_smoothing_between(
        self, region_from: str, region_to: str, n_smooth: int
    ):
        """Smooth the interface with the block's nominal velocities."""
        region_velocity_map = {
            "pla_1": self.pla_velocity,
            "pzt_1": self.pzt_velocity,
            "block": self.block_velocity,
            "pzt_2": self.pzt_velocity,
            "pla_2": self.pla_velocity,
        }

        vel_from = region_velocity_map.get(region_from)
        vel_to = region_velocity_map.get(region_to)
        if vel_from is None or vel_to is None:
            return
        self._smooth_velocity_interface(
            region_from, region_to, n_smooth, vel_from, vel_to
        )


class VelocityModel1D_DDS(VelocityModel1DBase):
    """
    A 1D velocity model for a double-direct-shear (DDS) test sample
    that includes grooves, gouge layers, side blocks, central block,
    etc.

    Legacy layer layout (from left to right):
        1.  pla_1
        2.  pzt_1
        3.  side_block_1
        4.  groove_sb1
        5.  gouge_1
        6.  groove_cb1
        7.  central_block
        8.  groove_cb2
        9.  gouge_2
        10. groove_sb2
        11. side_block_2
        12. pzt_2
        13. pla_2

    The lengths of each region come from `sample_dimensions` and the
    various
    groove/gouge offsets. At the end, we optionally apply smoothing
    between
    two specific boundaries, in the same style as the single-block
    approach.
    """

    def __init__(
        self,
        x: np.ndarray,
        sample_dimensions: Tuple[float, float, float, float, float],
        x_transmitter: float,
        x_receiver: float,
        pzt_layer_width: float,
        pla_layer_width: float,
        h_groove_side: float,
        h_groove_central: float,
        block_velocity: float,
        # Gouge velocity can be a tuple of floats or arrays:
        # (gouge_1_vel, gouge_2_vel)
        gouge_velocity: Union[
            Tuple[float, float], Tuple[np.ndarray, np.ndarray]
        ],
        gouge_damping: Union[
            Tuple[float, float], Tuple[np.ndarray, np.ndarray]
        ],
        pzt_velocity: float,
        pla_velocity: float,
        outfile_path: Optional[Path] = None,
        plotting: bool = False,
        include_transducer_layers: bool = True,
        block_density: Union[float, Dict[str, float]] = 1.0,
        gouge_density: Tuple[float, float] = (1.0, 1.0),
        pzt_density: float = 1.0,
        pla_density: float = 1.0,
        h_groove_side2: Optional[float] = None,
    ):
        super().__init__(
            x=x,
            sample_dimensions=sample_dimensions,
            pzt_layer_width=pzt_layer_width,
            pla_layer_width=pla_layer_width,
            pzt_velocity=pzt_velocity,
            pla_velocity=pla_velocity,
            outfile_path=outfile_path,
        )

        if isinstance(block_velocity, dict):
            self.block_velocity_side1 = float(block_velocity["side1"])
            self.block_velocity_central = float(block_velocity["central"])
            self.block_velocity_side2 = float(block_velocity["side2"])
        else:
            self.block_velocity_side1 = float(block_velocity)
            self.block_velocity_central = float(block_velocity)
            self.block_velocity_side2 = float(block_velocity)

        self.h_groove_side = h_groove_side
        self.h_groove_side2 = (
            h_groove_side if h_groove_side2 is None else h_groove_side2
        )
        self.h_groove_central = h_groove_central

        if isinstance(block_density, dict):
            self.block_density_side1 = float(block_density["side1"])
            self.block_density_central = float(block_density["central"])
            self.block_density_side2 = float(block_density["side2"])
        else:
            self.block_density_side1 = float(block_density)
            self.block_density_central = float(block_density)
            self.block_density_side2 = float(block_density)
        self.gouge_density = tuple(float(value) for value in gouge_density)
        self.pzt_density = float(pzt_density)
        self.pla_density = float(pla_density)
        density_values = (
            self.block_density_side1,
            self.block_density_central,
            self.block_density_side2,
            *self.gouge_density,
            self.pzt_density,
            self.pla_density,
        )
        if any(
            (not np.isfinite(value)) or value <= 0 for value in density_values
        ):
            raise ValueError(
                "all material densities must be finite and positive"
            )

        self.gouge_velocity = gouge_velocity  # (gouge_1, gouge_2)
        self.gouge_damping = gouge_damping
        self.pzt_velocity = pzt_velocity
        self.pla_velocity = pla_velocity

        self.outfile_path = outfile_path
        self.plotting = plotting
        self.include_transducer_layers = bool(include_transducer_layers)

        # Internals
        self.layer_thicknesses = []
        self.layer_starts: np.ndarray = None
        self.idx_dict = {}
        self.velocity_array: np.ndarray = None
        self.damping_array: np.ndarray = None
        self.density_array: np.ndarray = None

        self.build_velocity_model()

    def build_velocity_model(self):
        """
        Master method that calls all steps in order.
        """
        self.compute_layer_positions()
        self.define_region_indices()
        self.initialize_velocity_array()
        self.assign_velocities()

        # Patch final index if needed
        if len(self.x) > 1:
            self.velocity_array[-1] = self.velocity_array[-2]

        self.initialize_damping_array()
        self.assign_damping()
        self.initialize_density_array()
        self.assign_densities()

        if len(self.x) > 1:
            self.density_array[-1] = self.density_array[-2]

    def compute_layer_positions(self):
        """
        Calculate thicknesses for the 13 sub-layers:
          [pla_1, pzt_1, side_block_1, groove_sb1, gouge_1,
           groove_cb1, central_block, groove_cb2, gouge_2,
           groove_sb2, side_block_2, pzt_2, pla_2]
        Then compute their cumulative starts in `self.layer_starts`.
        """
        (
            side_block_1_total,
            gouge_1_length,
            central_block_total,
            gouge_2_length,
            side_block_2_total,
        ) = self.sample_dimensions

        # Subtract the groove heights from each block portion
        side_block_1 = side_block_1_total - self.h_groove_side
        side_block_2 = side_block_2_total - self.h_groove_side2
        central_block = central_block_total - 2.0 * self.h_groove_central

        mechanical_names = [
            "side_block_1",
            "groove_sb1",
            "gouge_1",
            "groove_cb1",
            "central_block",
            "groove_cb2",
            "gouge_2",
            "groove_sb2",
            "side_block_2",
        ]
        mechanical_thicknesses = [
            side_block_1,
            self.h_groove_side,
            gouge_1_length,
            self.h_groove_central,
            central_block,
            self.h_groove_central,
            gouge_2_length,
            self.h_groove_side2,
            side_block_2,
        ]

        if self.include_transducer_layers:
            self.layer_names = [
                "pla_1",
                "pzt_1",
                *mechanical_names,
                "pzt_2",
                "pla_2",
            ]
            self.layer_thicknesses = [
                self.pla_layer_width,
                self.pzt_layer_width,
                *mechanical_thicknesses,
                self.pzt_layer_width,
                self.pla_layer_width,
            ]
        else:
            # The effective STF already contains both transducers and
            # their
            # couplings.  The numerical domain therefore starts and ends
            # at
            # the external steel faces.
            self.layer_names = mechanical_names
            self.layer_thicknesses = mechanical_thicknesses

        # Now get cumulative starts
        self.layer_starts = np.concatenate(
            ([0.0], np.cumsum(self.layer_thicknesses))
        )

    def define_region_indices(self):
        """
        Fill self.idx_dict with each region's x-indices.
        The region names must match the order used in
        compute_layer_positions().
        """
        x = self.x
        region_names = self.layer_names
        self.idx_dict.clear()

        for i, region in enumerate(region_names):
            start = self.layer_starts[i]
            end = self.layer_starts[i + 1]
            if self.include_transducer_layers:
                # Preserve the historical interface ownership exactly.
                indices = np.where((x >= start) & (x <= end))[0]
            elif i == len(region_names) - 1:
                indices = np.where((x >= start) & (x <= end))[0]
            else:
                # Effective-surface regions are disjoint.  This is
                # required
                # for unambiguous gradients and thickness updates.
                indices = np.where((x >= start) & (x < end))[0]
            self.idx_dict[region] = indices

        # Keep a stable public schema for plotting and legacy callers.
        for region in ("pla_1", "pzt_1", "pzt_2", "pla_2"):
            self.idx_dict.setdefault(region, np.array([], dtype=int))

    def initialize_velocity_array(self):
        self.velocity_array = self.block_velocity_side1 * np.ones_like(self.x)

    def assign_velocities(self):
        if self.include_transducer_layers:
            self.assign_constant_velocity('pla_1', self.pla_velocity)
            self.assign_constant_velocity('pzt_1', self.pzt_velocity)

        # Explicit block assignments
        self.assign_constant_velocity(
            'side_block_1', self.block_velocity_side1
        )
        self.assign_constant_velocity(
            'central_block', self.block_velocity_central
        )
        self.assign_constant_velocity(
            'side_block_2', self.block_velocity_side2
        )

        # Grooves: ramp between the *correct* adjacent block and gouge
        self.assign_groove_velocity(
            'groove_sb1',
            self.gouge_velocity[0],
            is_start=True,
            block_velocity=self.block_velocity_side1,
        )

        self.assign_groove_velocity(
            'groove_cb1',
            self.gouge_velocity[0],
            is_start=False,
            block_velocity=self.block_velocity_central,
        )

        self.assign_groove_velocity(
            'groove_cb2',
            self.gouge_velocity[1],
            is_start=True,
            block_velocity=self.block_velocity_central,
        )

        self.assign_groove_velocity(
            'groove_sb2',
            self.gouge_velocity[1],
            is_start=False,
            block_velocity=self.block_velocity_side2,
        )

        self.assign_gouge_velocity('gouge_1', self.gouge_velocity[0])
        self.assign_gouge_velocity('gouge_2', self.gouge_velocity[1])

        if self.include_transducer_layers:
            self.assign_constant_velocity('pzt_2', self.pzt_velocity)
            self.assign_constant_velocity('pla_2', self.pla_velocity)

    def initialize_damping_array(self):
        '''
        Initialize the velocity model with default velocities.
        '''
        self.damping_array = np.zeros_like(self.x)

    def initialize_density_array(self):
        self.density_array = self.block_density_side1 * np.ones_like(self.x)

    def assign_densities(self):
        if self.include_transducer_layers:
            self.assign_constant_density("pla_1", self.pla_density)
            self.assign_constant_density("pzt_1", self.pzt_density)

        self.assign_constant_density("side_block_1", self.block_density_side1)
        self.assign_constant_density(
            "central_block", self.block_density_central
        )
        self.assign_constant_density("side_block_2", self.block_density_side2)
        self.assign_groove_density(
            "groove_sb1",
            self.gouge_density[0],
            is_start=True,
            block_density=self.block_density_side1,
        )
        self.assign_constant_density("gouge_1", self.gouge_density[0])
        self.assign_groove_density(
            "groove_cb1",
            self.gouge_density[0],
            is_start=False,
            block_density=self.block_density_central,
        )
        self.assign_groove_density(
            "groove_cb2",
            self.gouge_density[1],
            is_start=True,
            block_density=self.block_density_central,
        )
        self.assign_constant_density("gouge_2", self.gouge_density[1])
        self.assign_groove_density(
            "groove_sb2",
            self.gouge_density[1],
            is_start=False,
            block_density=self.block_density_side2,
        )

        if self.include_transducer_layers:
            self.assign_constant_density("pzt_2", self.pzt_density)
            self.assign_constant_density("pla_2", self.pla_density)

    def assign_damping(self):
        """Assign gouge damping and ramp through adjacent grooves."""

        self.assign_groove_damping(
            'groove_sb1', self.gouge_damping[0], is_start=True
        )

        self.assign_gouge_damping('gouge_1', self.gouge_damping[0])

        self.assign_groove_damping(
            'groove_cb1', self.gouge_damping[0], is_start=False
        )

        self.assign_gouge_damping('gouge_2', self.gouge_damping[1])

        self.assign_groove_damping(
            'groove_cb2', self.gouge_damping[1], is_start=True
        )

        self.assign_groove_damping(
            'groove_sb2', self.gouge_damping[1], is_start=False
        )

    def assign_constant_velocity(self, region_name: str, velocity: float):
        """Assign a constant velocity to a DDS region."""
        indices = self.idx_dict.get(region_name, [])
        self.velocity_array[indices] = velocity

    def assign_constant_density(self, region_name: str, density: float):
        indices = self.idx_dict.get(region_name, np.array([], dtype=int))
        self.density_array[indices] = float(density)

    def assign_groove_density(
        self,
        region_name: str,
        adjacent_density: float,
        is_start: bool,
        block_density: float,
    ):
        """Linearly mix density through the finite-width groove ramp."""
        indices = self.idx_dict.get(region_name, np.array([], dtype=int))
        if not indices.size:
            return
        start = float(block_density) if is_start else float(adjacent_density)
        end = float(adjacent_density) if is_start else float(block_density)
        self.density_array[indices] = np.linspace(start, end, indices.size)

    def assign_gouge_velocity(
        self, region_name: str, gouge_velocity: Union[float, np.ndarray]
    ):
        """Assign a scalar or nodal velocity profile to one gouge."""
        self._assign_gouge_profile(
            region_name, self.velocity_array, gouge_velocity, "velocity"
        )

    def assign_gouge_damping(
        self, region_name: str, gouge_damping: Union[float, np.ndarray]
    ):
        """Assign a scalar or nodal damping profile to one gouge."""
        self._assign_gouge_profile(
            region_name, self.damping_array, gouge_damping, "damping"
        )

    def _assign_gouge_profile(self, region_name, field, profile, quantity):
        indices = self.idx_dict.get(region_name, [])
        if not indices.size:
            return
        if isinstance(profile, np.ndarray) and len(profile) != len(indices):
            raise ValueError(
                f"Length of gouge_{quantity} does not match the size of "
                f"{region_name} region."
            )
        field[indices] = profile

    def assign_groove_velocity(
        self,
        region_name: str,
        adjacent_velocity: Union[float, np.ndarray],
        is_start: bool,
        block_velocity=None,
    ):
        """
        Same logic as your working version, but physically-motivated
        mapping:
        - build a linear fill fraction f across the groove
        - mix stiffness mu = v^2 linearly: mu = (1-f)*mu_start +
        f*mu_end
        - recover v = sqrt(mu)

        This is still a 1D effective model, but avoids the less-physical
        'linear v' ramp.
        """
        block_velocity = (
            float(self.block_velocity_side1)
            if block_velocity is None
            else float(block_velocity)
        )

        indices = self.idx_dict.get(region_name, [])
        if not indices.size:
            return

        groove_length = len(indices)
        if groove_length == 1:
            v_adj = (
                adjacent_velocity[0]
                if isinstance(adjacent_velocity, np.ndarray)
                else float(adjacent_velocity)
            )
            self.velocity_array[indices] = v_adj
            return

        v_adj_end = (
            float(adjacent_velocity[-1])
            if isinstance(adjacent_velocity, np.ndarray)
            else float(adjacent_velocity)
        )
        v_adj_start = (
            float(adjacent_velocity[0])
            if isinstance(adjacent_velocity, np.ndarray)
            else float(adjacent_velocity)
        )

        start_vel = block_velocity if is_start else v_adj_end
        end_vel = v_adj_start if is_start else block_velocity

        # ---- same orientation as np.linspace(start, end) ----
        f = np.linspace(0.0, 1.0, groove_length)

        # stiffness-like mixing (density-normalized): mu = v^2
        mu_start = start_vel * start_vel
        mu_end = end_vel * end_vel
        mu_eff = (1.0 - f) * mu_start + f * mu_end

        self.velocity_array[indices] = np.sqrt(mu_eff)

    def assign_groove_damping(
        self,
        region_name: str,
        adjacent_damping: Union[float, np.ndarray],
        is_start: bool,
    ):
        """
        Same logic as your working version, but consistent mixture model
        for Kelvin–Voigt nu.
        Assumes block damping baseline is 0 (your current convention).
        If you want nonzero block damping, set nu_block accordingly.
        """
        indices = self.idx_dict.get(region_name, [])
        if not indices.size:
            return

        groove_length = len(indices)
        if groove_length == 1:
            nu_adj = (
                adjacent_damping[0]
                if isinstance(adjacent_damping, np.ndarray)
                else float(adjacent_damping)
            )
            self.damping_array[indices] = nu_adj
            return

        start_damp = (
            0.0
            if is_start
            else float(
                adjacent_damping[-1]
                if isinstance(adjacent_damping, np.ndarray)
                else adjacent_damping
            )
        )
        end_damp = (
            float(
                adjacent_damping[0]
                if isinstance(adjacent_damping, np.ndarray)
                else adjacent_damping
            )
            if is_start
            else 0.0
        )

        f = np.linspace(0.0, 1.0, groove_length)

        # linear mixture for nu
        self.damping_array[indices] = (1.0 - f) * start_damp + f * end_damp

    def apply_smoothing_between(
        self, region_from: str, region_to: str, n_smooth: int
    ):
        """
        Smooth the boundary transition from `region_from` to
        `region_to`.
        This is exactly the single-block style:

         1) region_velocity_map: region -> float velocity
         2) tail indices from region_from, head indices from region_to
         3) linear ramp from velocity_from -> velocity_to
        """

        # 1) We define a map from each region to a single float velocity
        #    for boundary smoothing. If a region uses array velocities,
        #    we can put None or skip it.
        region_velocity_map = {
            "pla_1": self.pla_velocity,
            "pzt_1": self.pzt_velocity,
            "side_block_1": self.block_velocity_side1,
            "groove_sb1": self.block_velocity_side1,
            "groove_cb1": self.block_velocity_central,
            "central_block": self.block_velocity_central,
            "groove_cb2": self.block_velocity_central,
            "groove_sb2": self.block_velocity_side2,
            "side_block_2": self.block_velocity_side2,
            "pzt_2": self.pzt_velocity,
            "pla_2": self.pla_velocity,
        }

        vel_from = region_velocity_map.get(region_from)
        vel_to = region_velocity_map.get(region_to)
        if not all(isinstance(v, (int, float)) for v in (vel_from, vel_to)):
            return
        self._smooth_velocity_interface(
            region_from, region_to, n_smooth, vel_from, vel_to
        )


class _MaterialModel(NamedTuple):
    """Pair a mutable material handler with its gouge metadata."""

    handler: VelocityModel1D_DDS | VelocityModel1D_SingleBlock
    gouge_velocity: tuple[float, float]
    gouge_damping: tuple[float, float]


def block_density_from_metadata(metadata, region):
    """Read the required physical density of a DDS block in g/cm³."""
    density = metadata.get("density_g_cm3")
    if (
        isinstance(density, (bool, np.bool_))
        or not isinstance(density, (int, float, np.integer, np.floating))
        or not np.isfinite(density)
        or density <= 0.0
    ):
        raise ValueError(f"{region}: block metadata requires positive density_g_cm3")
    return float(density)


def build_material_model(
    *,
    geometry_type: str,
    embedding_mode: str,
    assembly_dict: Dict[str, Any],
    wave_type: str,
    spatial_axis: np.ndarray,
    sample_dimensions: Sequence[float],
    transmitter_position: float,
    receiver_position: float,
    pzt_layer_width: float,
    pla_layer_width: float,
    side2_params: Optional[Dict[str, Any]],
) -> _MaterialModel:
    """Build a material handler and return its gouge metadata.

    For DDS, use the side-2 parameters acquired during grid preparation.
    Read side 1 and the central block from the assembly at material
    construction.
    A single block reports zero gouge velocity and damping metadata.
    """
    if geometry_type.lower() == "dds":
        try:
            gouge_velocity_1 = assembly_dict["gouge_velocity_1"]
            gouge_velocity_2 = assembly_dict["gouge_velocity_2"]
            gouge_damping_1 = assembly_dict["gouge_damping_1"]
            gouge_damping_2 = assembly_dict["gouge_damping_2"]
        except KeyError:
            raise ValueError(
                "`gouge_velocity_1` and `gouge_velocity_2` are required "
                "for DDS geometry."
            )

        central_params = assembly_dict["central_params"]
        side1_params = assembly_dict["side1_params"]
        h_groove_central = central_params["h_grooves"]
        h_groove_side = side1_params["h_grooves"]

        block_velocity = {
            "side1": side1_params["velocity" + wave_type],
            "central": central_params["velocity" + wave_type],
            "side2": side2_params["velocity" + wave_type],
        }
        density_enabled = bool(assembly_dict.get(
            "density_model_enabled", False))
        if density_enabled:
            block_density = {
                "side1": block_density_from_metadata(side1_params, "side1"),
                "central": block_density_from_metadata(central_params, "central"),
                "side2": block_density_from_metadata(side2_params, "side2"),
            }
            gouge_density = (
                float(assembly_dict["gouge_density_1"]),
                float(assembly_dict["gouge_density_2"]),
            )
        else:
            # rho=1 reproduces the former density-normalised operator.
            block_density = {"side1": 1.0, "central": 1.0, "side2": 1.0}
            gouge_density = (1.0, 1.0)

        if embedding_mode == "effective_surface":
            # These values are constructor placeholders only; the
            # corresponding regions do not exist in the effective
            # domain.
            pzt_velocity = block_velocity["side1"]
            pla_velocity = block_velocity["side1"]
        else:
            pzt_velocity = side1_params["pzt_velocity" + wave_type]
            pla_velocity = side1_params["pla_velocity" + wave_type]

        velocity_model_handler = VelocityModel1D_DDS(
            x=spatial_axis,
            sample_dimensions=sample_dimensions,
            x_transmitter=transmitter_position,
            x_receiver=receiver_position,
            pzt_layer_width=pzt_layer_width,
            pla_layer_width=pla_layer_width,
            h_groove_side=h_groove_side,
            h_groove_side2=side2_params["h_grooves"],
            h_groove_central=h_groove_central,
            block_velocity=block_velocity,
            gouge_velocity=(gouge_velocity_1, gouge_velocity_2),
            gouge_damping=(gouge_damping_1, gouge_damping_2),
            pzt_velocity=pzt_velocity,
            pla_velocity=pla_velocity,
            include_transducer_layers=(embedding_mode == "legacy_stack"),
            block_density=block_density,
            gouge_density=gouge_density,
            pzt_density=float(assembly_dict.get("pzt_density", 1.0)),
            pla_density=float(assembly_dict.get("pla_density", 1.0)),
        )

    elif geometry_type.lower() == "block":
        steel_velocity = assembly_dict["velocity" + wave_type]
        pzt_velocity = assembly_dict["pzt_velocity" + wave_type]
        pla_velocity = assembly_dict["pla_velocity" + wave_type]
        gouge_velocity_1 = 0.
        gouge_velocity_2 = 0.
        gouge_damping_1 = 0.
        gouge_damping_2 = 0.

        velocity_model_handler = VelocityModel1D_SingleBlock(
            x=spatial_axis,
            sample_dimensions=sample_dimensions,
            x_transmitter=transmitter_position,
            x_receiver=receiver_position,
            pzt_layer_width=pzt_layer_width,
            pla_layer_width=pla_layer_width,
            block_velocity=steel_velocity,
            pzt_velocity=pzt_velocity,
            pla_velocity=pla_velocity,
            block_density=float(assembly_dict.get("density", 1.0)),
            pzt_density=float(assembly_dict.get("pzt_density", 1.0)),
            pla_density=float(assembly_dict.get("pla_density", 1.0)),
        )
    else:
        raise ValueError(f"Unknown geometry_type: {geometry_type}.")

    return _MaterialModel(
        velocity_model_handler,
        (gouge_velocity_1, gouge_velocity_2),
        (gouge_damping_1, gouge_damping_2),
    )


def shrink_grid_if_gouge_shrinks(
    *,
    assembly_dict: Dict[str, Any],
    idx_dict: Dict[str, np.ndarray],
    spatial_axis: np.ndarray,
    dx: float,
    velocity_model: np.ndarray,
    damping_model: Optional[np.ndarray],
    source_spatial_function: np.ndarray,
    receiver_spatial_function: np.ndarray,
    snap_thickness_to_grid: bool = True,
) -> Tuple[
    # updated assembly_dict (sample_dimensions may be snapped)
    Dict[str, Any],
    Dict[str, np.ndarray],       # updated idx_dict
    np.ndarray,                  # new spatial_axis
    np.ndarray,                  # new velocity_model
    Optional[np.ndarray],        # new damping_model
    np.ndarray,                  # new source_spatial_function
    np.ndarray,                  # new receiver_spatial_function
    np.ndarray,                  # removed_indices (old-grid indices removed)
]:
    """
    Shrink the 1D grid ONLY if gouge thickness decreased, keeping dx
    constant.

    Mechanism:
      - new N_gouge_i = round(thickness_i / dx)
      - if new < old:
          * remove (old-new) points from gouge_1 at its RIGHT end
            (adjacent to central block)
          * remove (old-new) points from gouge_2 at its LEFT end
            (adjacent to central block)

    Then delete those indices from all arrays and update idx_dict
    accordingly.

    IMPORTANT:
      - This preserves dx and dt assumptions; you must ensure your time
        axis uses fixed dt elsewhere.
      - After shrinking, you should run ONE forward solve to refresh
        wavefield/synthetic before the inversion loop.
    """

    # --------------------------- guards ---------------------------
    if "gouge_1" not in idx_dict or "gouge_2" not in idx_dict:
        raise ValueError("idx_dict must contain 'gouge_1' and 'gouge_2' keys.")

    n_old = spatial_axis.size
    if velocity_model.size != n_old:
        raise ValueError(
            "velocity_model length must match spatial_axis length.")
    if damping_model is not None and damping_model.size != n_old:
        raise ValueError(
            "damping_model length must match spatial_axis length.")
    if source_spatial_function.size != n_old:
        raise ValueError(
            "source_spatial_function length must match spatial_axis length.")
    if receiver_spatial_function.size != n_old:
        raise ValueError(
            "receiver_spatial_function length must match spatial_axis length.")

    # [side1, gouge1, central, gouge2, side2]
    sd = list(assembly_dict["sample_dimensions"])
    h1 = float(sd[1])
    h2 = float(sd[3])

    requested_length = float(np.sum(sd))
    if assembly_dict.get("embedding_mode", "legacy_stack") == "legacy_stack":
        side = assembly_dict["side1_params"]
        requested_length += 2.0 * float(side["pzt_layer_width"])
        requested_length += 2.0 * float(side["pla_layer_width"])
    current_length = float(spatial_axis[-1] - spatial_axis[0])
    if np.isclose(requested_length, current_length, rtol=0.0, atol=0.51 * dx):
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            np.array([], dtype=int)
        )

    g1 = np.asarray(idx_dict["gouge_1"], dtype=int)
    g2 = np.asarray(idx_dict["gouge_2"], dtype=int)

    n1_old = g1.size
    n2_old = g2.size

    n1_new = max(1, int(np.rint(h1 / dx)))
    n2_new = max(1, int(np.rint(h2 / dx)))

    # Only act on shrink (your requirement)
    if n1_new >= n1_old and n2_new >= n2_old:
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            np.array([], dtype=int)
        )

    # Optionally snap thickness to exact grid multiple (recommended for
    # consistency)
    if snap_thickness_to_grid:
        sd[1] = n1_new * dx
        sd[3] = n2_new * dx
        assembly_dict["sample_dimensions"] = sd

    # Choose the indices to remove.
    remove_idx = []

    # gouge_1: remove at RIGHT end (near central block boundary)
    r1 = max(0, n1_old - n1_new)
    if r1 > 0:
        remove_idx.append(g1[-r1:])

    # gouge_2: remove at LEFT end (near central block boundary)
    r2 = max(0, n2_old - n2_new)
    if r2 > 0:
        remove_idx.append(g2[:r2])

    removed = np.unique(np.concatenate(remove_idx)).astype(int)
    removed.sort()

    if removed.size == 0:
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            removed
        )

    # Delete those indices from the arrays.
    n_new = n_old - removed.size
    x0 = spatial_axis[0]
    spatial_axis_new = x0 + np.arange(n_new) * dx

    velocity_new = np.delete(velocity_model, removed)
    damping_new = None if damping_model is None else np.delete(
        damping_model, removed)
    src_sp_new = np.delete(source_spatial_function, removed)
    rcv_sp_new = np.delete(receiver_spatial_function, removed)

    # Map the remaining indices to the shortened grid.
    # Create a mapping old_index -> new_index using a mask
    keep_mask = np.ones(n_old, dtype=bool)
    keep_mask[removed] = False
    old_to_new = -np.ones(n_old, dtype=int)
    old_to_new[keep_mask] = np.arange(keep_mask.sum(), dtype=int)

    idx_new: Dict[str, np.ndarray] = {}
    for k, arr in idx_dict.items():
        a = np.asarray(arr, dtype=int)
        # keep only indices not removed
        a = a[keep_mask[a]]
        # remap
        a = old_to_new[a]
        # clean
        a = a[a >= 0]
        idx_new[k] = a

    print("shrinking")
    return (
        assembly_dict,
        idx_new,
        spatial_axis_new,
        velocity_new,
        damping_new,
        src_sp_new,
        rcv_sp_new,
        removed
    )


def positive_geometry_value(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _stiffness_ramp_time(thickness, block_velocity, gouge_velocity):
    return 2.0 * thickness / (block_velocity + gouge_velocity)


def stiffness_ramp_travel_time(
    thickness_cm: float,
    block_velocity_cm_us: float,
    gouge_velocity_cm_us: float,
) -> float:
    """Return one-way time through a groove with a linear ``c**2`` ramp.
    """

    thickness = float(thickness_cm)
    if not np.isfinite(thickness) or thickness < 0.0:
        raise ValueError("groove thickness must be finite and non-negative")
    block_velocity = positive_geometry_value(
        block_velocity_cm_us, "block_velocity_cm_us"
    )
    gouge_velocity = positive_geometry_value(
        gouge_velocity_cm_us, "gouge_velocity_cm_us"
    )
    return _stiffness_ramp_time(thickness, block_velocity, gouge_velocity)


def _dds_groove_times(side1, central, side2, steel, gouge, ramp_time):
    """Return the four interface contributions in traversal order."""
    vs1, vc, vs2 = steel
    c1, c2 = gouge
    return (
        ramp_time(side1["h_grooves"], vs1, c1),
        ramp_time(central["h_grooves"], vc, c1),
        ramp_time(central["h_grooves"], vc, c2),
        ramp_time(side2["h_grooves"], vs2, c2),
    )


def dds_gouge_groove_travel_time(
    assembly_dict: Mapping[str, Any],
    gouge_velocity_1: float,
    gouge_velocity_2: float,
    *,
    wave_type: str | None = None,
) -> float:
    """One-way time through both gouges and all four groove ramps.

    Steel-only propagation is deliberately excluded: it is unchanged
    during
    the contrast search and therefore cancels from the constant-time
    constraint.
    """

    c1 = positive_geometry_value(gouge_velocity_1, "gouge_velocity_1")
    c2 = positive_geometry_value(gouge_velocity_2, "gouge_velocity_2")
    h1 = positive_geometry_value(
        assembly_dict["gouge_thickness_1"], "gouge_thickness_1"
    )
    h2 = positive_geometry_value(
        assembly_dict["gouge_thickness_2"], "gouge_thickness_2"
    )

    wt = wave_type or assembly_dict["wave_type"]
    side1 = assembly_dict["side1_params"]
    side2 = assembly_dict["side2_params"]
    central = assembly_dict["central_params"]

    vs1 = positive_geometry_value(side1["velocity" + wt], "side1 velocity")
    vs2 = positive_geometry_value(side2["velocity" + wt], "side2 velocity")
    vc = positive_geometry_value(central["velocity" + wt], "central velocity")

    left, inner_left, inner_right, right = _dds_groove_times(
        side1, central, side2, (vs1, vc, vs2), (c1, c2),
        stiffness_ramp_travel_time,
    )
    return h1 / c1 + h2 / c2 + left + inner_left + inner_right + right


def compute_dds_travel_time(
    assembly_dict, v_gouge_1=None, v_gouge_2=None, wave_type=None,
):
    side1 = assembly_dict["side1_params"]
    side2 = assembly_dict["side2_params"]
    cent = assembly_dict["central_params"]
    wave_type = wave_type or assembly_dict["wave_type"]

    v_s1 = side1["velocity" + wave_type]
    v_s2 = side2["velocity" + wave_type]
    v_sc = cent["velocity" + wave_type]

    # The steel-only distances exclude groove thickness.
    t_steel = (
        (side1["z_pzt2grove"] - side1["h_grooves"]) / v_s1 +
        (side2["z_pzt2grove"] - side2["h_grooves"]) / v_s2 +
        (cent["z"] - 2 * cent["h_grooves"]) / v_sc
    )

    if v_gouge_1 is None or v_gouge_2 is None:
        return t_steel

    h1 = assembly_dict["gouge_thickness_1"]
    h2 = assembly_dict["gouge_thickness_2"]

    t_gouge = h1 / v_gouge_1 + h2 / v_gouge_2
    left, inner_left, inner_right, right = _dds_groove_times(
        side1, cent, side2, (v_s1, v_sc, v_s2), (v_gouge_1, v_gouge_2),
        _stiffness_ramp_time,
    )
    t_grooves = left + inner_left + inner_right + right
    return t_steel + t_gouge + t_grooves + 0


def _dds_assembly_velocities(assembly_dict):
    wt = assembly_dict["wave_type"]
    velocities = [
        assembly_dict["gouge_velocity_1"],
        assembly_dict["gouge_velocity_2"],
        assembly_dict["side1_params"]["velocity" + wt],
        assembly_dict["side2_params"]["velocity" + wt],
        assembly_dict["central_params"]["velocity" + wt],
    ]
    if assembly_dict.get("embedding_mode", "legacy_stack") == "legacy_stack":
        velocities.extend([
            assembly_dict["side1_params"]["pzt_velocity" + wt],
            assembly_dict["side1_params"]["pla_velocity" + wt],
        ])
    return velocities


def extended_dds_velocity_limits(
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
) -> tuple[float, float]:
    """Return grid-design limits that contain the actual model."""

    velocities = _dds_assembly_velocities(assembly_dict)
    model_minimum, model_maximum = min(velocities), max(velocities)
    configured_minimum = params.get("min_velocity2simulate")
    configured_maximum = params.get("max_velocity2simulate")

    minimum = model_minimum
    if configured_minimum is not None and float(configured_minimum) > 0.0:
        minimum = min(float(configured_minimum), model_minimum)

    maximum = model_maximum
    if configured_maximum is not None and float(configured_maximum) > 0.0:
        maximum = max(float(configured_maximum), model_maximum)
    return minimum, maximum


def legacy_dds_velocity_limits(
    assembly, configured_minimum, configured_maximum, *, cast_configured=True,
):
    """Prefer configured limits, using model extrema for falsey values.

    The homogeneous worker passes configured values through.
    Its winning rerun converts the configured limits to float.
    """
    velocities = (
        _dds_assembly_velocities(assembly)
        if not configured_minimum or not configured_maximum else ()
    )
    minimum = configured_minimum or min(velocities)
    maximum = configured_maximum or max(velocities)
    if cast_configured and configured_minimum:
        minimum = float(minimum)
    if cast_configured and configured_maximum:
        maximum = float(maximum)
    return minimum, maximum


def predict_event_windows(assembly_dict, v_gouge_list, wave_type="_p"):
    """Predict DDS arrivals (µs) for the supplied velocities (cm/µs)."""
    vg = np.asarray(v_gouge_list, dtype=float)
    vg = vg[np.isfinite(vg) & (vg > 0)]
    if vg.size == 0:
        raise ValueError(
            "v_gouge_list must contain positive finite velocities (cm/us)."
        )

    vg_min, vg_max = float(vg.min()), float(vg.max())

    h1 = float(assembly_dict["gouge_thickness_1"])
    h2 = float(assembly_dict["gouge_thickness_2"])

    # direct arrival bounds (using corrected travel time)
    t_direct_min = compute_dds_travel_time(
        assembly_dict, vg_max, vg_max, wave_type,
    )
    t_direct_max = compute_dds_travel_time(
        assembly_dict, vg_min, vg_min, wave_type,
    )

    # First gouge internal multiple: direct + (h1 + h2) / vg.
    # earliest multiple occurs with fastest vg; latest with slowest vg
    t_rt_min = t_direct_min + (h1 + h2) / vg_max
    t_rt_max = t_direct_max + (h1 + h2) / vg_min

    # side-block round trip scale (additive relative to direct):
    # Round trip to the first groove interface on one side.
    side1 = assembly_dict["side1_params"]
    z = float(side1["z_pzt2grove"])
    v_side = float(side1["velocity" + wave_type])
    t_side_rt = t_direct_min + 2.0 * z / v_side

    windows = {
        "direct": (t_direct_min, t_direct_max),
        "gouge_RT1": (t_rt_min, t_rt_max),
        "side_block_RT": (t_side_rt, t_side_rt),
    }
    return windows


def with_dds_gouge_thicknesses(
    assembly_dict: Dict[str, Any],
    gouge_thickness_1_cm: float,
    gouge_thickness_2_cm: float,
) -> Dict[str, Any]:
    """Copy an assembly and keep its DDS geometry fields consistent."""

    h1 = float(gouge_thickness_1_cm)
    h2 = float(gouge_thickness_2_cm)
    if not np.isfinite(h1) or not np.isfinite(h2) or h1 <= 0.0 or h2 <= 0.0:
        raise ValueError("gouge thicknesses must be positive and finite")

    assembly_dict_guessed = assembly_dict.copy()
    sample_dimensions = list(assembly_dict["sample_dimensions"])
    if len(sample_dimensions) != 5:
        raise ValueError("DDS sample_dimensions must contain five entries")

    assembly_dict_guessed["gouge_thickness_1"] = h1
    assembly_dict_guessed["gouge_thickness_2"] = h2
    sample_dimensions[1] = h1
    sample_dimensions[3] = h2
    assembly_dict_guessed["sample_dimensions"] = sample_dimensions
    return assembly_dict_guessed


def with_common_gouge_density(
    assembly_dict: Dict[str, Any],
    params: Dict[str, Any],
    gouge_density: float,
) -> Dict[str, Any]:
    """Return a copy with a physical density profile enabled.

    The supplied configuration uses g/cm³. The displacement equation
    depends on impedance ratios, so a common density unit is sufficient.
    """
    rho_g = float(gouge_density)
    if not np.isfinite(rho_g) or rho_g <= 0.0:
        raise ValueError("gouge density must be finite and positive")
    for region in ("side1", "central", "side2"):
        block_density_from_metadata(assembly_dict.get(f"{region}_params", {}), region)
    candidate = deepcopy(assembly_dict)
    candidate.update(
        {
            # Grid design resolves this convention before the forward.
            "embedding_mode": params.get(
                "embedding_mode",
                candidate.get("embedding_mode", "legacy_stack"),
            ),
            "density_model_enabled": True,
            "gouge_density_1": rho_g,
            "gouge_density_2": rho_g,
        }
    )
    return candidate
