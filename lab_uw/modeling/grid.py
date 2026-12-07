"""Spatial and temporal discretization of the 1D model."""

import numpy as np


def model_grid_length(sample_dimensions, embedding_mode, pla_width, pzt_width) -> float:
    """Return the physical span in cm of the FD grid."""
    total_length = float(np.sum(sample_dimensions))
    if embedding_mode == "legacy_stack":
        total_length += 2 * pla_width + 2 * pzt_width
    return total_length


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

        # Use an integer number of intervals so that the last node is
        # exactly
        # the physical end of the assembly.  The realised dx is never
        # larger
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
    def __init__(
        self,
        observed_time: np.ndarray,
        dx: float,
        max_velocity: float,
        max_alpha: float = 0,
        cfl_factor: float = 0.4,
    ):
        '''
        Initialize simulation time variables.

        Args:
            observed_time (np.ndarray): Time array from the observed
            data.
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
        Prepare the time variables for the simulation based on the
        spatial grid and maximum velocity.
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
            # Kelvin--Voigt stability condition.  Solve the positive
            # root of
            # A*dt^2 + B*dt + C = 0 directly; no project utility
            # dependency is
            # needed at this low numerical layer.
            A = self.max_velocity**2
            # Von Neumann condition for the explicit Kelvin--Voigt
            # stencil:
            # c^2 dt^2 / dx^2 + 2 nu dt / dx^2 <= CFL^2.
            B = 2.0 * self.max_alpha
            C = -((self.dx * self.cfl_factor) ** 2)
            discriminant = B * B - 4.0 * A * C
            dt_raw = (-B + np.sqrt(discriminant)) / (2.0 * A)
        else:
            dt_raw = (self.cfl_factor * self.dx) / self.max_velocity

        # Find the largest submultiple of dt_obs smaller than dt_raw
        self.dt = dt_obs / np.ceil(dt_obs / dt_raw)

        # Include the last observed sample so interpolation never
        # extrapolates
        # the final datum as a constant value.
        tmax = float(observed_time[-1] - observed_time[0])
        self.simulation_time = np.arange(0.0, tmax + 0.5 * self.dt, self.dt)

        self.num_t = len(self.simulation_time)
