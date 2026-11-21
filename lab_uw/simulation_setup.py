# lab_uw/simulation_setup.py
import numpy as np
import sys
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Union, Dict, Literal

class Grid1D:
    def __init__(self, cmin: float, fmax: float, grid_len: float, ppt: int):
        '''
        Initialize a 1D grid.

        Args:
            cmin (float): Minimum velocity.
            fmax (float): Maximum frequency.
            grid_len (float): Length of the grid.
            ppt (int): Points per the shortest wavelength.
        '''
        if cmin <= 0 or fmax <= 0 or grid_len <= 0:
            raise ValueError("cmin, fmax and grid_len must be positive")
        if int(ppt) < 2:
            raise ValueError("ppt must be at least 2")

        self.cmin = float(cmin)
        self.fmax = float(fmax)
        self.grid_len = float(grid_len)
        self.ppt = int(ppt)
        self.spatial_axis = self.make_grid()
        self.dx = self.spatial_axis[1] - self.spatial_axis[0]
        self.total_grid_points = len(self.spatial_axis)

    def make_grid(self) -> np.ndarray:
        '''
        Create a 1D grid.

        Returns:
            np.ndarray: 1D grid.
        '''
        lambda_min = self.cmin / self.fmax
        target_dx = lambda_min / self.ppt

        # Use an integer number of intervals so that the last node is exactly
        # the physical end of the assembly.  The realised dx is never larger
        # than the requested points-per-wavelength spacing.
        n_intervals = max(2, int(np.ceil(self.grid_len / target_dx)))
        return np.linspace(0.0, self.grid_len, n_intervals + 1)

    def plot(self):
        '''
        Plot the grid (if necessary).
        '''
        # Implement plotting if needed
        pass

class SimulationTime:
    def __init__(self, observed_time: np.ndarray, dx: float, max_velocity: float, max_alpha: float = 0, cfl_factor: float = 0.4):
        '''
        Initialize simulation time variables.

        Args:
            observed_time (np.ndarray): Time array from the observed data.
            dx (float): Spatial step size.
            max_velocity (float): Maximum velocity in the medium.
            cfl_factor (float): CFL condition factor.
        '''
        self.observed_time = observed_time
        self.dx = dx
        self.max_velocity = max_velocity
        self.max_alpha = max_alpha
        self.cfl_factor = cfl_factor
        self.simulation_time = None

        self.prepare_time_variables()

    def prepare_time_variables(self):
        '''
        Prepare the time variables for the simulation based on the spatial grid and maximum velocity.
        '''
        observed_time = np.asarray(self.observed_time, dtype=float).reshape(-1)
        if observed_time.size < 2:
            raise ValueError("observed_time must contain at least two samples")
        if np.any(np.diff(observed_time) <= 0):
            raise ValueError("observed_time must be strictly increasing")

        # Extract the data sampling interval from observed_time.
        dt_obs = observed_time[1] - observed_time[0]

        # Calculate the raw time step based on CFL condition
        if self.max_alpha:
            # Kelvin--Voigt stability condition.  Solve the positive root of
            # A*dt^2 + B*dt + C = 0 directly; no project utility dependency is
            # needed at this low numerical layer.
            A = self.max_velocity**2
            # Von Neumann condition for the explicit Kelvin--Voigt stencil:
            # c^2 dt^2 / dx^2 + 2 nu dt / dx^2 <= CFL^2.
            B = 2.0 * self.max_alpha
            C = -(self.dx * self.cfl_factor) ** 2
            discriminant = B * B - 4.0 * A * C
            dt_raw = (-B + np.sqrt(discriminant)) / (2.0 * A)
        else:
            dt_raw = (self.cfl_factor * self.dx) / self.max_velocity

        # Find the largest submultiple of dt_obs smaller than dt_raw
        self.dt = dt_obs / np.ceil(dt_obs / dt_raw)

        # Include the last observed sample so interpolation never extrapolates
        # the final datum as a constant value.
        tmax = float(observed_time[-1] - observed_time[0])
        self.simulation_time = np.arange(0.0, tmax + 0.5 * self.dt, self.dt)

        self.num_t = len(self.simulation_time)

class VelocityModel1DBase(ABC):
    """
    A base class for building 1D velocity models. 
    Subclasses must implement the standard method sequence:
      - build_velocity_model()
         * compute_layer_positions()
         * define_region_indices()
         * initialize_velocity_array()
         * assign_velocities()
         * apply_smoothing()
      - plot()

    Shared attributes:
    ------------------
    x : np.ndarray
        The spatial grid (1D).
    sample_dimensions : Tuple[float, ...]
        Dimensional parameters controlling the geometry.
    pzt_layer_width : float
        Thickness of the PZT layer(s).
    pla_layer_width : float
        Thickness of the PLA layer(s).
    block_velocity : float
        Velocity used for block regions.
    pzt_velocity : float
        Velocity used for PZT regions.
    pla_velocity : float
        Velocity used for PLA regions.
    outfile_path : Optional[Path]
        If plotting is desired, an output file path can be used.

    Internal:
    ---------
    layer_starts : np.ndarray
        Cumulative boundaries for each layer/region.
    idx_dict : Dict[str, np.ndarray]
        Mapping from region name to the array of x-indices in that region.
    velocity_array : np.ndarray
        Final velocity array for the entire domain.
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
        Assign a uniform velocity to 'region_name' if it exists in self.idx_dict.
        """
        indices = self.idx_dict.get(region_name, [])
        if indices.size:
            self.velocity_array[indices] = velocity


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
            dx=self.x[1]-self.x[0],
            pzt_layer_width=self.pzt_layer_width,
            pla_layer_width=self.pla_layer_width,
            outfile_path=outfile_path,
            quantity=quantity,
        )
class VelocityModel1D_SingleBlock(VelocityModel1DBase):
    """
    Single-block 1D velocity model:
      PLA -> PZT -> BLOCK -> PZT -> PLA
    with the 'apply_smoothing(region_from, region_to, n_smooth)' approach.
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
        self.x_receiver    = x_receiver
        self.plotting      = plotting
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
        Possibly adjust block length by x_transmitter/x_receiver if desired.
        """
        if len(self.sample_dimensions) != 1:
            raise ValueError("Expected exactly 1 item in sample_dimensions for single-block model.")

        block_total_length = self.sample_dimensions[0]
        # block_length = block_total_length - (self.x_transmitter + self.x_receiver)
        block_length = block_total_length

        self.layer_thicknesses = [
            self.pla_layer_width,
            self.pzt_layer_width,
            block_length,
            self.pzt_layer_width,
            self.pla_layer_width
        ]
        self.layer_starts = np.concatenate(([0.0], np.cumsum(self.layer_thicknesses)))

    def define_region_indices(self):
        x = self.x
        regions = ["pla_1", "pzt_1", "block", "pzt_2", "pla_2"]
        self.idx_dict.clear()
        for i, region in enumerate(regions):
            start = self.layer_starts[i]
            end   = self.layer_starts[i+1]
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
        self.assign_constant_velocity("pla_1",       self.pla_velocity)
        self.assign_constant_velocity("pzt_1",       self.pzt_velocity)
        self.assign_constant_velocity("block",       self.block_velocity)
        self.assign_constant_velocity("pzt_2",       self.pzt_velocity)
        self.assign_constant_velocity("pla_2",       self.pla_velocity)

        # Patch final index if needed
        if len(self.x) > 1:
            self.velocity_array[-1] = self.velocity_array[-2]

    def apply_smoothing_between(self, region_from: str, region_to: str, n_smooth: int):
        """
        Direct copy of your original single-block 'apply_smoothing':
        """
        region_velocity_map = {
            "pla_1":       self.pla_velocity,
            "pzt_1":       self.pzt_velocity,
            "block":       self.block_velocity,
            "pzt_2":       self.pzt_velocity,
            "pla_2":       self.pla_velocity
        }

        if region_from not in self.idx_dict or region_to not in self.idx_dict:
            return

        idx_from = np.sort(self.idx_dict[region_from])
        idx_to   = np.sort(self.idx_dict[region_to])
        if idx_from.size == 0 or idx_to.size == 0:
            return

        vel_from = region_velocity_map.get(region_from, None)
        vel_to   = region_velocity_map.get(region_to, None)
        if vel_from is None or vel_to is None:
            return

        # Tail = last n_smooth of region_from
        n_tail = min(n_smooth, idx_from.size)
        tail   = idx_from[-n_tail:]

        # Head = first n_smooth of region_to
        n_head = min(n_smooth, idx_to.size)
        head   = idx_to[:n_head]

        boundary_indices = np.concatenate([tail, head])
        if boundary_indices.size < 2:
            return

        # Linear ramp from vel_from to vel_to
        ramp = np.linspace(vel_from, vel_to, boundary_indices.size)
        self.velocity_array[boundary_indices] = ramp

class VelocityModel1D_DDS(VelocityModel1DBase):
    """
    A 1D velocity model for a double-direct-shear (DDS) test sample 
    that includes grooves, gouge layers, side blocks, central block, etc.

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

    The lengths of each region come from `sample_dimensions` and the various
    groove/gouge offsets. At the end, we optionally apply smoothing between 
    two specific boundaries, in the same style as the single-block approach.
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
        # Gouge velocity can be a tuple of floats or arrays: (gouge_1_vel, gouge_2_vel)
        gouge_velocity: Union[Tuple[float, float], Tuple[np.ndarray, np.ndarray]],
        gouge_damping : Union[Tuple[float, float], Tuple[np.ndarray, np.ndarray]],        
        pzt_velocity: float,
        pla_velocity: float,
        outfile_path: Optional[Path] = None,
        plotting: bool = False,
        include_transducer_layers: bool = True,
        block_density: Union[float, Dict[str, float]] = 1.0,
        gouge_density: Tuple[float, float] = (1.0, 1.0),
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

        if isinstance(block_velocity, dict):
            self.block_velocity_side1 = float(block_velocity["side1"])
            self.block_velocity_central = float(block_velocity["central"])
            self.block_velocity_side2 = float(block_velocity["side2"])
            self.h_groove_side    = h_groove_side
            self.h_groove_central = h_groove_central
        else:
            self.block_velocity_side1 = float(block_velocity)
            self.block_velocity_central = float(block_velocity)
            self.block_velocity_side2 = float(block_velocity)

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
        if any((not np.isfinite(value)) or value <= 0 for value in density_values):
            raise ValueError("all material densities must be finite and positive")

        self.gouge_velocity = gouge_velocity  # (gouge_1, gouge_2)
        self.gouge_damping  = gouge_damping  
        self.pzt_velocity   = pzt_velocity
        self.pla_velocity   = pla_velocity

        self.outfile_path = outfile_path
        self.plotting     = plotting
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
        (side_block_1_total, gouge_1_length,
         central_block_total, gouge_2_length, side_block_2_total) = self.sample_dimensions

        # Subtract the groove heights from each block portion
        side_block_1  = side_block_1_total - self.h_groove_side
        side_block_2  = side_block_2_total - self.h_groove_side
        central_block = central_block_total - 2.0 * self.h_groove_central

        mechanical_names = [
            "side_block_1", "groove_sb1", "gouge_1", "groove_cb1",
            "central_block", "groove_cb2", "gouge_2", "groove_sb2",
            "side_block_2",
        ]
        mechanical_thicknesses = [
            side_block_1, self.h_groove_side, gouge_1_length,
            self.h_groove_central, central_block, self.h_groove_central,
            gouge_2_length, self.h_groove_side, side_block_2,
        ]

        if self.include_transducer_layers:
            self.layer_names = ["pla_1", "pzt_1", *mechanical_names, "pzt_2", "pla_2"]
            self.layer_thicknesses = [
                self.pla_layer_width,
                self.pzt_layer_width,
                *mechanical_thicknesses,
                self.pzt_layer_width,
                self.pla_layer_width,
            ]
        else:
            # The effective STF already contains both transducers and their
            # couplings.  The numerical domain therefore starts and ends at
            # the external steel faces.
            self.layer_names = mechanical_names
            self.layer_thicknesses = mechanical_thicknesses

        # Now get cumulative starts
        self.layer_starts = np.concatenate(([0.0], np.cumsum(self.layer_thicknesses)))

    def define_region_indices(self):
        """
        Fill self.idx_dict with each region's x-indices.
        The region names must match the order used in compute_layer_positions().
        """
        x = self.x
        region_names = self.layer_names
        self.idx_dict.clear()

        for i, region in enumerate(region_names):
            start = self.layer_starts[i]
            end   = self.layer_starts[i + 1]
            if self.include_transducer_layers:
                # Preserve the historical interface ownership exactly.
                indices = np.where((x >= start) & (x <= end))[0]
            elif i == len(region_names) - 1:
                indices = np.where((x >= start) & (x <= end))[0]
            else:
                # Effective-surface regions are disjoint.  This is required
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
        self.assign_constant_velocity('side_block_1', self.block_velocity_side1)
        self.assign_constant_velocity('central_block', self.block_velocity_central)
        self.assign_constant_velocity('side_block_2', self.block_velocity_side2)

        # Grooves: ramp between the *correct* adjacent block and gouge
        self.assign_groove_velocity('groove_sb1', self.gouge_velocity[0], is_start=True,  block_velocity=self.block_velocity_side1)
        # self.assign_constant_velocity('groove_sb1', self.block_velocity_side1)

        self.assign_groove_velocity('groove_cb1', self.gouge_velocity[0], is_start=False, block_velocity=self.block_velocity_central)
        # self.assign_constant_velocity('groove_cb1', self.block_velocity_central)

        self.assign_groove_velocity('groove_cb2', self.gouge_velocity[1], is_start=True,  block_velocity=self.block_velocity_central)
        # self.assign_constant_velocity('groove_cb2', self.block_velocity_central)

        self.assign_groove_velocity('groove_sb2', self.gouge_velocity[1], is_start=False, block_velocity=self.block_velocity_side2)
        # self.assign_constant_velocity('groove_sb2', self.block_velocity_side2)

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
        self.assign_constant_density("central_block", self.block_density_central)
        self.assign_constant_density("side_block_2", self.block_density_side2)
        self.assign_groove_density(
            "groove_sb1", self.gouge_density[0], is_start=True,
            block_density=self.block_density_side1,
        )
        self.assign_constant_density("gouge_1", self.gouge_density[0])
        self.assign_groove_density(
            "groove_cb1", self.gouge_density[0], is_start=False,
            block_density=self.block_density_central,
        )
        self.assign_groove_density(
            "groove_cb2", self.gouge_density[1], is_start=True,
            block_density=self.block_density_central,
        )
        self.assign_constant_density("gouge_2", self.gouge_density[1])
        self.assign_groove_density(
            "groove_sb2", self.gouge_density[1], is_start=False,
            block_density=self.block_density_side2,
        )

        if self.include_transducer_layers:
            self.assign_constant_density("pzt_2", self.pzt_density)
            self.assign_constant_density("pla_2", self.pla_density)

    def assign_damping(self):
        '''
        Assign damping to the guge region and the ramp to the grooves ones.
        '''

        self.assign_groove_damping('groove_sb1', self.gouge_damping[0], is_start=True)
        # self.assign_gouge_damping('groove_sb1', self.gouge_damping[0])

        self.assign_gouge_damping('gouge_1', self.gouge_damping[0])

        self.assign_groove_damping('groove_cb1', self.gouge_damping[0], is_start=False)
        # self.assign_gouge_damping('groove_cb1', self.gouge_damping[0])

        self.assign_gouge_damping('gouge_2', self.gouge_damping[1])

        self.assign_groove_damping('groove_cb2', self.gouge_damping[1], is_start=True)
        # self.assign_gouge_damping('groove_cb2', self.gouge_damping[1])

        self.assign_groove_damping('groove_sb2', self.gouge_damping[1], is_start=False)
        # self.assign_gouge_damping('groove_sb2', self.gouge_damping[1])

    def assign_constant_velocity(self, region_name: str, velocity: float):
        '''
        Assign a constant velocity to a region.
        '''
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

    def assign_gouge_velocity(self, region_name: str, gouge_velocity: Union[float, np.ndarray]):
        '''
        Assign velocity to gouge regions.
        '''
        indices = self.idx_dict.get(region_name, [])
        if not indices.size:
            return
        if isinstance(gouge_velocity, np.ndarray):
            if len(gouge_velocity) != len(indices):
                raise ValueError(f"Length of gouge_velocity does not match the size of {region_name} region.")
            self.velocity_array[indices] = gouge_velocity
        else:
            self.velocity_array[indices] = gouge_velocity

    def assign_gouge_damping(self, region_name: str, gouge_damping: Union[float, np.ndarray]):
        '''
        Assign damping to gouge regions.
        '''
        indices = self.idx_dict.get(region_name, [])
        if not indices.size:
            return
        if isinstance(gouge_damping, np.ndarray):
            if len(gouge_damping) != len(indices):
                raise ValueError(f"Length of gouge_damping does not match the size of {region_name} region.")
            self.damping_array[indices] = gouge_damping
        else:
            self.damping_array[indices] = gouge_damping

    def assign_groove_velocity(self,
                            region_name: str,
                            adjacent_velocity: Union[float, np.ndarray],
                            is_start: bool,
                            block_velocity=None):
        """
        Same logic as your working version, but physically-motivated mapping:
        - build a linear fill fraction f across the groove
        - mix stiffness mu = v^2 linearly: mu = (1-f)*mu_start + f*mu_end
        - recover v = sqrt(mu)

        This is still a 1D effective model, but avoids the less-physical 'linear v' ramp.
        """
        block_velocity = float(self.block_velocity_side1) if block_velocity is None else float(block_velocity)

        indices = self.idx_dict.get(region_name, [])
        if not indices.size:
            return

        groove_length = len(indices)
        if groove_length == 1:
            v_adj = adjacent_velocity[0] if isinstance(adjacent_velocity, np.ndarray) else float(adjacent_velocity)
            self.velocity_array[indices] = v_adj
            return

        # ---- keep your exact end-member selection logic ----
        # ---- end-member selection using the passed block_velocity ----
        v_adj_end = float(adjacent_velocity[-1]) if isinstance(adjacent_velocity, np.ndarray) else float(adjacent_velocity)
        v_adj_start = float(adjacent_velocity[0]) if isinstance(adjacent_velocity, np.ndarray) else float(adjacent_velocity)

        start_vel = block_velocity if is_start else v_adj_end
        end_vel   = v_adj_start if is_start else block_velocity

        # ---- same orientation as np.linspace(start, end) ----
        f = np.linspace(0.0, 1.0, groove_length)

        # stiffness-like mixing (density-normalized): mu = v^2
        mu_start = start_vel * start_vel
        mu_end   = end_vel   * end_vel
        mu_eff   = (1.0 - f) * mu_start + f * mu_end

        self.velocity_array[indices] = np.sqrt(mu_eff)


    def assign_groove_damping(self,
                            region_name: str,
                            adjacent_damping: Union[float, np.ndarray],
                            is_start: bool):
        """
        Same logic as your working version, but consistent mixture model for Kelvin–Voigt nu.
        Assumes block damping baseline is 0 (your current convention).
        If you want nonzero block damping, set nu_block accordingly.
        """
        indices = self.idx_dict.get(region_name, [])
        if not indices.size:
            return

        groove_length = len(indices)
        if groove_length == 1:
            nu_adj = adjacent_damping[0] if isinstance(adjacent_damping, np.ndarray) else float(adjacent_damping)
            self.damping_array[indices] = nu_adj
            return

        # ---- keep your exact end-member selection logic ----
        start_damp = 0.0 if is_start else float(
            adjacent_damping[-1] if isinstance(adjacent_damping, np.ndarray) else adjacent_damping
        )
        end_damp = float(
            adjacent_damping[0] if isinstance(adjacent_damping, np.ndarray) else adjacent_damping
        ) if is_start else 0.0

        f = np.linspace(0.0, 1.0, groove_length)

        # linear mixture for nu
        self.damping_array[indices] = (1.0 - f) * start_damp + f * end_damp


    def apply_smoothing_between(self, region_from: str, region_to: str, n_smooth: int):
        """
        Smooth the boundary transition from `region_from` to `region_to`.
        This is exactly the single-block style:

         1) region_velocity_map: region -> float velocity
         2) tail indices from region_from, head indices from region_to
         3) linear ramp from velocity_from -> velocity_to
        """

        # 1) We define a map from each region to a single float velocity
        #    for boundary smoothing. If a region uses array velocities,
        #    we can put None or skip it. 
        region_velocity_map = {
            "pla_1":         self.pla_velocity,
            "pzt_1":         self.pzt_velocity,
            "side_block_1":  self.block_velocity_side1,
            "groove_sb1":    self.block_velocity_side1,
            "groove_cb1":    self.block_velocity_central,
            "central_block": self.block_velocity_central,
            "groove_cb2":    self.block_velocity_central,
            "groove_sb2":    self.block_velocity_side2,
            "side_block_2":  self.block_velocity_side2,
            "pzt_2":         self.pzt_velocity,
            "pla_2":         self.pla_velocity
        }

        # 2) Basic checks
        if region_from not in self.idx_dict or region_to not in self.idx_dict:
            return
        idx_from = self.idx_dict[region_from]
        idx_to   = self.idx_dict[region_to]
        if idx_from.size == 0 or idx_to.size == 0:
            return

        vel_from = region_velocity_map.get(region_from, None)
        vel_to   = region_velocity_map.get(region_to, None)
        # If either is None, skip
        if not isinstance(vel_from, (int, float)) or not isinstance(vel_to, (int, float)):
            return

        # 3) Sort the region indices in ascending x-position
        idx_from_sorted = np.sort(idx_from)
        idx_to_sorted   = np.sort(idx_to)

        # 4) Tail = last n_smooth of 'region_from'
        tail_size = min(n_smooth, idx_from_sorted.size)
        tail      = idx_from_sorted[-tail_size:]

        # 5) Head = first n_smooth of 'region_to'
        head_size = min(n_smooth, idx_to_sorted.size)
        head      = idx_to_sorted[:head_size]

        boundary_indices = np.concatenate([tail, head])
        if len(boundary_indices) < 2:
            return

        # 6) Build a linear ramp
        ramp = np.linspace(vel_from, vel_to, len(boundary_indices))

        # 7) Write the ramp into self.velocity_array
        self.velocity_array[boundary_indices] = ramp

SpatialNormalization = Literal["legacy_peak", "sum", "l1", "l2", "integral"]
SpatialBoundaryMode = Literal["legacy_odd", "truncate"]


class Source1D:
    def __init__(self, stf_time: np.ndarray, 
                 stf_waveform: np.ndarray,
                 position: float, 
                 pzt_layer_width: float,
                 radius: int, 
                 extension: float = None,
                 normalization: SpatialNormalization = "legacy_peak",
                 boundary_mode: SpatialBoundaryMode = "legacy_odd",

):
        '''
        Initialize the 1D source.

        Args:
            stf_time (np.ndarray): Time array of the source time function.
            stf_waveform (np.ndarray): Source time function waveform.
            position (float): Position of the source on the spatial grid.
            radius (int): Radius for the spatial function (number of grid points).
        '''
        self.stf_time = stf_time
        self.stf_waveform = stf_waveform
        self.position = position
        self.radius = radius
        self.extension = extension
        self.pzt_layer_width = pzt_layer_width
        self.normalization = normalization
        self.boundary_mode = boundary_mode
        self.time_function = None  # Will be set after interpolation
        self.spatial_function = None  # Will be set after being created on the grid

    def interpolate_time_function(self, dt: float, simulation_time: np.ndarray):
        '''
        Interpolate the source time function to match the simulation time discretization.

        Args:
            dt (float): Time step size of the simulation.
            simulation_time (np.ndarray): Simulation time array.
        '''
        stf_time = np.asarray(self.stf_time, dtype=float).reshape(-1)
        stf_waveform = np.asarray(self.stf_waveform, dtype=float).reshape(-1)
        simulation_time = np.asarray(simulation_time, dtype=float).reshape(-1)

        if stf_time.size != stf_waveform.size:
            raise ValueError("STF time and waveform must have the same length")
        if stf_time.size < 2 or np.any(np.diff(stf_time) <= 0):
            raise ValueError("STF time axis must be strictly increasing")

        # The HDF5 wavelet keeps the absolute experimental arrival time for
        # provenance.  Numerically it is an effective source and must start at
        # simulation time zero.
        relative_stf_time = stf_time - stf_time[0]
        self.time_function = np.interp(
            simulation_time,
            relative_stf_time,
            stf_waveform,
            left=0.0,
            right=0.0,
        )

    def create_spatial_function(self, spatial_axis: np.ndarray, dx: float):

        self.spatial_function = arbitrary_source_and_receiver_positioning(
            spatial_axis=spatial_axis,
            dx=dx,
            position=self.position,
            pzt_layer_width=self.pzt_layer_width,
            extension=self.extension,
            radius=self.radius,
            normalization=self.normalization,
            boundary_mode=self.boundary_mode,
        )

    def plot_spatial_function(self, x: np.ndarray, spatial_function: np.ndarray, outfile_path: Optional[str] = None):
        '''
        Plot the synthetic spatial function.

        Args:
            x (np.ndarray): Spatial axis.
            spatial_function (np.ndarray): Spatial function values.
            outfile_path (str, optional): Path to save the plot.
        '''
        from lab_uw.visualization.models import ModelPlotter

        ModelPlotter().plot_synthetic_spatial_function(
            x=x,
            spatial_function=spatial_function,
            outfile_path=outfile_path
        )

class Receiver1D:
    def __init__(self, 
                 position: float, 
                 pzt_layer_width: float,
                 radius: int, 
                 extension: float = None,
                 normalization: SpatialNormalization = "legacy_peak",
                 boundary_mode: SpatialBoundaryMode = "legacy_odd",
                ):        
        '''
        Initialize the 1D receiver.

        Args:
            position (float): Position of the receiver on the spatial grid.
            radius (int): Radius for the spatial function (number of grid points).
        '''
        self.position = position
        self.radius = radius
        self.extension = extension
        self.pzt_layer_width = pzt_layer_width
        self.normalization = normalization
        self.boundary_mode = boundary_mode
        self.spatial_function = None  # Will be set after being created on the grid

    def create_spatial_function(self, spatial_axis: np.ndarray, dx: float):

        self.spatial_function = arbitrary_source_and_receiver_positioning(
            spatial_axis=spatial_axis,
            dx=dx,
            position=self.position,
            pzt_layer_width=self.pzt_layer_width,
            extension=self.extension,
            radius=self.radius,
            normalization=self.normalization,
            boundary_mode=self.boundary_mode,
        )

def arbitrary_source_and_receiver_positioning(
    spatial_axis        : np.ndarray,
    dx                  : float,
    position            : float,
    pzt_layer_width     : float,
    extension           : float = None,
    beta                : float = 6.31,
    radius              : int = None,
    free_surface_left   : float = None,
    free_surface_right  : float = None,
    normalization      : SpatialNormalization = "legacy_peak",
    boundary_mode      : SpatialBoundaryMode = "legacy_odd",
) -> np.ndarray:
    """
    Implementation in python of the method reported in Hicks 2002:
    Arbitrary source and receiver positioning in finite-difference
    schemes using Kaiser windowed sinc functions
    """
    from numpy import sinc, kaiser
    if free_surface_left is None:
        free_surface_left  = spatial_axis[0]
    if free_surface_right is None:
        free_surface_right = spatial_axis[-1]

    free_surface_left_idx  = np.searchsorted(spatial_axis, free_surface_left)
    free_surface_right_idx = np.searchsorted(spatial_axis, free_surface_right)

    if radius is None:
        radius = int(round(pzt_layer_width / (2*dx)))
    radius = max(1, int(radius))
    if extension is None:
        extension = pzt_layer_width/2
    extension = max(0.0, float(extension))

    window_len = 2*radius+1
    filter_window = kaiser(window_len,beta)
    filter_window = filter_window - filter_window[0]
    filter = np.zeros(spatial_axis.shape)

    if position >= spatial_axis[0] and position <= spatial_axis[-1]:
        pzt_start = max(position - extension /2, spatial_axis[0])
        pzt_end = min(position + extension/2,spatial_axis[-1])
    else:
        raise ValueError("Position ouside the spatial axis simulated")

    if extension <= dx or pzt_end <= pzt_start:
        pzt_positions = np.array([position], dtype=float)
    else:
        pzt_positions = np.arange(pzt_start, pzt_end + 0.5 * dx, dx)
    if boundary_mode not in {"legacy_odd", "truncate"}:
        raise ValueError(f"Unknown boundary_mode: {boundary_mode!r}")

    finite_spatial_function = np.zeros(spatial_axis.shape)
    for delta_position in pzt_positions:
        if boundary_mode == "truncate":
            # A clipped Hicks kernel is appropriate for an effective operator
            # located on a free boundary.  The historical odd folding below
            # enforces a zero at that boundary and therefore annihilates an
            # exactly nodal source/receiver at x=0 or x=L.
            center_idx = int(np.rint((delta_position - spatial_axis[0]) / dx))
            full_start = center_idx - radius
            full_end = center_idx + radius + 1
            clipped_start = max(free_surface_left_idx, full_start)
            clipped_end = min(free_surface_right_idx + 1, full_end)
            if clipped_end <= clipped_start:
                continue
            local_start = clipped_start - full_start
            local_end = local_start + (clipped_end - clipped_start)
            local_x = spatial_axis[clipped_start:clipped_end]
            finite_spatial_function[clipped_start:clipped_end] += (
                np.sinc((local_x - delta_position) / dx)
                * filter_window[local_start:local_end]
            )
            continue

        filter.fill(0.0)                     # start with a clean window each time
        # np.sinc expects a dimensionless argument.  Hicks' interpolator is
        # expressed in grid-coordinate offsets, not in centimetres.
        raw_delta_approx = sinc((spatial_axis-delta_position) / dx)
        delta_position_idx = np.searchsorted(spatial_axis, delta_position)
        start_idx = delta_position_idx - radius
        end_idx   = delta_position_idx - radius + window_len

        if start_idx >= free_surface_left_idx and end_idx <= free_surface_right_idx:
            filter[start_idx:end_idx] = filter_window

        elif start_idx < free_surface_left_idx:

            folding_len = free_surface_left_idx -start_idx
            folding_window = np.zeros(window_len-folding_len)
            folding_window[:folding_len+1] = (
                filter_window[folding_len:2*folding_len+1] 
                - np.flip(filter_window[:folding_len+1])
                )
            folding_window[folding_len:] = filter_window[2*folding_len:]
            filter[free_surface_left_idx:end_idx] = folding_window

            # plt.plot(spatial_axis,filter)
            # plt.show()
        elif end_idx > free_surface_right_idx:

            folding_len = end_idx - free_surface_right_idx
            folding_window = np.zeros(window_len-folding_len)

            try:
                folding_window[:folding_len+1] = (
                    filter_window[folding_len:2*folding_len+1] 
                    - np.flip(filter_window[:folding_len+1])
                    )
            except ValueError:
                continue
            folding_window[folding_len:] = filter_window[2*folding_len:]
            filter[start_idx:free_surface_right_idx] = np.flip(folding_window)

        optimal_delta_approx = raw_delta_approx*filter  
        finite_spatial_function += optimal_delta_approx 
    max_abs = np.max(np.abs(finite_spatial_function))
    if max_abs == 0:                         # nothing was written – probably a set‑up error
        print(f"radius= {radius}, extension= {extension}")
        raise ValueError("Spatial function is identically zero; check radius/extension.")

    if normalization == "legacy_peak":
        finite_spatial_function /= max_abs
    elif normalization == "sum":
        denom = np.sum(finite_spatial_function)
        if abs(denom) < 1e-15:
            raise ValueError("Cannot sum-normalize a zero-sum spatial function")
        finite_spatial_function /= denom
    elif normalization == "l1":
        finite_spatial_function /= np.sum(np.abs(finite_spatial_function))
    elif normalization == "l2":
        finite_spatial_function /= np.linalg.norm(finite_spatial_function)
    elif normalization == "integral":
        denom = np.sum(finite_spatial_function) * dx
        if abs(denom) < 1e-15:
            raise ValueError("Cannot integral-normalize a zero-integral spatial function")
        finite_spatial_function /= denom
    else:
        raise ValueError(f"Unknown spatial normalization: {normalization!r}")

    return finite_spatial_function

##################################
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    dx = 0.01
    assembly_start = -1
    assembly_end = 11 
    position = -0.98
    pzt_layer_width = 0.5
    spatial_axis = np.arange(assembly_start,assembly_end, dx) 
    if spatial_axis[-1] < assembly_end:
        spatial_axis = np.arange(assembly_start,assembly_end+dx, dx) 

    finite_spatial_function = arbitrary_source_and_receiver_positioning(spatial_axis=spatial_axis,
                                                                        dx=dx,
                                                                        position=position,
                                                                        pzt_layer_width=pzt_layer_width,
                                                                        )
    
    plt.plot(spatial_axis,finite_spatial_function)
    plt.show()
