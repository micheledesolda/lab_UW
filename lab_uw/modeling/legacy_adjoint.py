"""Historical discrete adjoint and gradients for the fixed-end operator.
"""

import numpy as np


def compute_halfgrid_coefficients(
    velocity_model: np.ndarray,
    damping_model: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the exact half-grid coefficients used by the forward stencil.
    """
    mu = velocity_model ** 2
    nu = damping_model
    mu_half = 0.5 * (mu[1:] + mu[:-1])
    nu_half = 0.5 * (nu[1:] + nu[:-1])
    return mu_half, nu_half


def apply_halfgrid_operator(
    z: np.ndarray,
    coeff_half: np.ndarray,
    dx: float,
) -> np.ndarray:
    """
    Apply A(z) = D( coeff_half * G z ), where G is the forward
    difference to half-grid and D is the divergence back to the nodal
    grid, consistent with the forward solver.
    """
    gz = (z[1:] - z[:-1]) / dx
    q = coeff_half * gz

    out = np.zeros_like(z)
    out[0] = q[0] / dx
    out[1:-1] = (q[1:] - q[:-1]) / dx
    out[-1] = -q[-1] / dx
    return out


def residual_to_simulation_time(
    observed_time: np.ndarray,
    simulation_time: np.ndarray,
    observed_residual: np.ndarray,
) -> np.ndarray:
    """
    Map residual from observed-time grid to simulation-time grid.
    For now this uses standard linear interpolation.
    """
    return np.interp(simulation_time, observed_time, observed_residual)


def build_adjoint_data_gradient(
    residual_sim: np.ndarray,
    receiver_spatial_function: np.ndarray,
) -> np.ndarray:
    """
    Build dJ/du from trace residual and fixed receiver spatial
    weighting.

    If y(t_n) = sum_i u(n,i) * r(i), then dJ/du(n,i) = residual(n) *
    r(i).
    """
    return residual_sim[:, None] * receiver_spatial_function[None, :]


def discrete_adjoint_1D_kelvin_voigt(
    dJdu: np.ndarray,
    velocity_model: np.ndarray,
    damping_model: np.ndarray,
    delta_x: float,
    delta_t: float,
) -> np.ndarray:
    """
    Discrete adjoint matched to the implemented forward recurrence:

        u^{n+1} = 2u^n - u^{n-1} + dt^2 A_mu u^n + dt A_nu(u^n-u^{n-1})
        + source^n

    where A_mu(z) = D(mu_half * Gz) and A_nu(z) = D(nu_half * Gz).

    Boundary treatment mirrors the current forward implementation by
    zeroing the outer nodes when not using absorbing boundaries.
    """
    nt, nx = dJdu.shape
    lam = np.zeros((nt, nx), dtype=np.float64)

    mu_half, nu_half = compute_halfgrid_coefficients(
        velocity_model=velocity_model,
        damping_model=damping_model,
    )

    dt = float(delta_t)

    # Terminal conditions lam[nt-1] = 0 and lam[nt-2] is filled by
    # recurrence if needed.
    for n in range(nt - 2, 0, -1):
        A_mu_lam_n = apply_halfgrid_operator(lam[n], mu_half, delta_x)
        A_nu_lam_n = apply_halfgrid_operator(lam[n], nu_half, delta_x)
        A_nu_lam_np1 = apply_halfgrid_operator(lam[n + 1], nu_half, delta_x)

        lam[n - 1] = (
            2.0 * lam[n]
            - lam[n + 1]
            + (dt ** 2) * A_mu_lam_n
            + dt * A_nu_lam_n
            - dt * A_nu_lam_np1
            + dJdu[n]
        )

        # Mirror current non-absorbing endpoint behavior
        lam[n - 1, 0] = 0.0
        lam[n - 1, -1] = 0.0

    return lam


def compute_forward_halfgrid_terms(
    wavefield_forward: np.ndarray,
    delta_x: float,
    delta_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the exact half-grid forward quantities used in the forward
    stencil:
      ux_half  = (u[i+1]-u[i])/dx
      uxt_half = ((u^n[i+1]-u^n[i]) - (u^{n-1}[i+1]-u^{n-1}[i])) /
      (dx*dt)
    """
    du = wavefield_forward[:, 1:] - wavefield_forward[:, :-1]   # (nt, nx-1)
    ux_half = du / delta_x

    uxt_half = np.zeros_like(ux_half)
    uxt_half[1:, :] = (du[1:, :] - du[:-1, :]) / (delta_x * delta_t)

    return ux_half, uxt_half


def compute_adjoint_halfgrid_terms(
    adjoint_wavefield: np.ndarray,
    delta_x: float,
) -> np.ndarray:
    """
    Compute D^T lambda on the half-grid:
        (lambda_i - lambda_{i+1}) / dx
    """
    return (adjoint_wavefield[:, :-1] - adjoint_wavefield[:, 1:]) / delta_x


def halfgrid_to_nodal_gradient(grad_half: np.ndarray) -> np.ndarray:
    """
    Map a half-grid gradient back to nodal values using the
    arithmetic-average relation implied by coeff_half = 0.5*(coeff[i] +
    coeff[i+1]).
    """
    nx = grad_half.size + 1
    grad_node = np.zeros(nx, dtype=grad_half.dtype)
    grad_node[0] = 0.5 * grad_half[0]
    grad_node[1:-1] = 0.5 * (grad_half[:-1] + grad_half[1:])
    grad_node[-1] = 0.5 * grad_half[-1]
    return grad_node


def compute_discrete_gradients_velocity_damping(
    wavefield_forward: np.ndarray,
    adjoint_wavefield: np.ndarray,
    velocity_model: np.ndarray,
    delta_x: float,
    delta_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Discrete gradients consistent with the implemented stencil.

    Returns
    -------
    gradient_vel : nodal gradient with respect to velocity v
    gradient_damp: nodal gradient with respect to damping nu
    """
    ux_half, uxt_half = compute_forward_halfgrid_terms(
        wavefield_forward=wavefield_forward,
        delta_x=delta_x,
        delta_t=delta_t,
    )

    adj_half = compute_adjoint_halfgrid_terms(
        adjoint_wavefield=adjoint_wavefield,
        delta_x=delta_x,
    )

    grad_mu_half = -(delta_t ** 2) * np.sum(adj_half * ux_half, axis=0)
    grad_nu_half = -(delta_t ** 2) * np.sum(adj_half * uxt_half, axis=0)

    grad_mu_node = halfgrid_to_nodal_gradient(grad_mu_half)
    grad_nu_node = halfgrid_to_nodal_gradient(grad_nu_half)

    # mu = v^2  =>  dJ/dv = 2 v dJ/dmu
    grad_v_node = 2.0 * velocity_model * grad_mu_node

    return grad_v_node, grad_nu_node
