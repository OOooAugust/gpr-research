"""
Log-likelihood, profile log-likelihood, gradient, and Hessian utilities.

All core functions use the (rho, theta) parameterisation:
    Sigma = theta * (I + rho * K)

(gamma, theta) convenience wrappers convert via gamma = rho * theta.
"""

import numpy as np


# ===================================================================
# Eigendecomposition helper
# ===================================================================

def prep_eigs(K, y):
    """
    Eigendecompose K and project y.

    Returns
    -------
    lam : (n,) eigenvalues of K (clamped >= 0)
    z2  : (n,) squared projections (Q^T y)^2
    n   : number of observations
    """
    K = np.asarray(K, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    lam, Q = np.linalg.eigh((K + K.T) / 2.0)
    lam = np.maximum(lam, 0.0)
    z2 = (Q.T @ y) ** 2
    return lam, z2, y.size


# ===================================================================
# Core: (rho, theta) parameterisation
# ===================================================================

def loglik_rho_theta(rho, theta, lam, z2, n):
    """
    Log-likelihood for y ~ N(0, theta * (I + rho * K)).

    Uses eigendecomposition — no matrix inverse needed.
    """
    if rho <= 0 or theta <= 0:
        return np.nan
    d = 1.0 + rho * lam
    if np.any(d <= 0):
        return np.nan
    quad = np.sum(z2 / d) / theta
    logdet = n * np.log(theta) + np.sum(np.log(d))
    return -0.5 * (n * np.log(2 * np.pi) + logdet + quad)


def grad_rho_theta(rho, theta, lam, z2, n):
    """
    Gradient (d_ell/d_rho, d_ell/d_theta) of the log-likelihood.
    """
    d = 1.0 + rho * lam
    invd = 1.0 / d
    invd2 = invd ** 2
    d_rho = -0.5 * np.sum(lam * invd) + (0.5 / theta) * np.sum(z2 * lam * invd2)
    d_theta = -(n / (2 * theta)) + (0.5 / theta ** 2) * np.sum(z2 * invd)
    return d_rho, d_theta


def hess_rho_theta(rho, theta, lam, z2, n):
    """
    Hessian entries (H11, H12, H22) of the log-likelihood.

    H11 = d^2 ell / d rho^2
    H12 = d^2 ell / d rho d theta
    H22 = d^2 ell / d theta^2
    """
    d = 1.0 + rho * lam
    invd = 1.0 / d
    invd2 = invd ** 2
    invd3 = invd ** 3

    t1 = np.sum(lam ** 2 * invd2)
    s0 = np.sum(z2 * invd)
    s1 = np.sum(z2 * lam * invd2)
    s2 = np.sum(z2 * lam ** 2 * invd3)

    H11 = 0.5 * t1 - (1.0 / theta) * s2
    H22 = (n / (2.0 * theta ** 2)) - (1.0 / theta ** 3) * s0
    H12 = -0.5 * (1.0 / theta ** 2) * s1
    return H11, H12, H22


def compute_negdef_grid_log10(K, y,
                               log_rho_bounds, log_theta_bounds,
                               n_rho=200, n_theta=200,
                               compute_ll=True):
    """
    Evaluate Hessian negative-definiteness on a log10(rho) x log10(theta) grid.

    Returns dict with keys:
        log_rho_grid, log_theta_grid, negdef_mask, det_grid, loglik
    """
    lam, z2, n = prep_eigs(K, y)

    log_rho = np.linspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
    log_theta = np.linspace(log_theta_bounds[0], log_theta_bounds[1], n_theta)
    rho = 10.0 ** log_rho
    theta = 10.0 ** log_theta

    R, T = np.meshgrid(rho, theta, indexing="xy")
    negdef = np.zeros_like(R, dtype=bool)
    det_grid = np.full_like(R, np.nan, dtype=float)
    L = np.full_like(R, np.nan, dtype=float) if compute_ll else None

    for i in range(n_theta):
        th = T[i, 0]
        for j in range(n_rho):
            rh = R[i, j]
            if th <= 0 or np.any(1.0 + rh * lam <= 0):
                continue
            H11, H12, H22 = hess_rho_theta(rh, th, lam, z2, n)
            det_val = H11 * H22 - H12 ** 2
            det_grid[i, j] = det_val
            negdef[i, j] = det_val >= 0.0
            if compute_ll:
                L[i, j] = loglik_rho_theta(rh, th, lam, z2, n)

    return {
        "log_rho_grid": log_rho,
        "log_theta_grid": log_theta,
        "negdef_mask": negdef,
        "det_grid": det_grid,
        "loglik": L,
    }


# ===================================================================
# Profile likelihood (functions of rho only)
# ===================================================================

def compute_profile_theta(rho, lam, z2, n):
    """Profile noise variance: theta(rho) = (1/n) y^T H_n^{-1} y."""
    d = 1.0 + rho * lam
    if np.any(d <= 0) or rho <= 0:
        return np.nan
    return np.sum(z2 / d) / n


def compute_profile_loglik(rho, lam, z2, n):
    """
    Profile log-likelihood: ell(rho) = ell(rho, theta(rho)).

    At theta = theta(rho), the quadratic term collapses to n/2.
    """
    if rho <= 0:
        return np.nan
    d = 1.0 + rho * lam
    if np.any(d <= 0):
        return np.nan
    theta_rho = np.sum(z2 / d) / n
    if not np.isfinite(theta_rho) or theta_rho <= 0:
        return np.nan
    return (
        -(n / 2) * np.log(2 * np.pi)
        - (n / 2) * np.log(theta_rho)
        - 0.5 * np.sum(np.log(d))
        - n / 2
    )


def compute_profile_loglik_derivative(rho, lam, z2, n):
    """
    Derivative of profile log-likelihood d ell / d rho.

    d/d_rho ell(rho) = (n/2) * (y^T H^{-1} K H^{-1} y) / (y^T H^{-1} y)
                       - (1/2) tr(H^{-1} K)
    """
    d = 1.0 + rho * lam
    yHinvy = np.sum(z2 / d)
    yHinvKHinvy = np.sum(z2 * lam / (d ** 2))
    trHinvK = np.sum(lam / d)
    if yHinvy <= 0:
        return np.nan
    return (n / 2) * (yHinvKHinvy / yHinvy) - 0.5 * trHinvK


def compute_profile_loglik_second_derivative(rho, lam, z2, n):
    """
    Second derivative of profile log-likelihood d^2 ell / d rho^2.

    Using S0 = sum z_i^2 / d_i,  S1 = sum z_i^2 lam_i / d_i^2,
          S2 = sum z_i^2 lam_i^2 / d_i^3,  T2 = sum lam_i^2 / d_i^2:

    d^2/d_rho^2 ell(rho) = (n/2) * (S1^2 - 2 S0 S2) / S0^2  +  (1/2) T2
    """
    d = 1.0 + rho * lam
    S0 = np.sum(z2 / d)
    S1 = np.sum(z2 * lam / (d ** 2))
    S2 = np.sum(z2 * lam ** 2 / (d ** 3))
    T2 = np.sum(lam ** 2 / (d ** 2))
    if S0 <= 0:
        return np.nan
    return (n / 2) * (S1 ** 2 - 2 * S0 * S2) / (S0 ** 2) + 0.5 * T2


# ===================================================================
# (gamma, theta) convenience wrappers
# ===================================================================

def loglik_gamma_theta(gamma, theta, lam, z2, n):
    """
    Log-likelihood in (gamma, theta) parameterisation.

    Converts to (rho, theta) via rho = gamma / theta, then delegates.
    """
    if theta <= 0 or gamma <= 0:
        return np.nan
    return loglik_rho_theta(gamma / theta, theta, lam, z2, n)


def loglik_from_matrices(y, K, gamma, theta, jitter=1e-10):
    """
    Cholesky-based log-likelihood (no eigendecomposition needed).

    Directly forms H = gamma * K + theta * I and solves via Cholesky.
    Useful when you don't already have the eigendecomposition.
    """
    if gamma <= 0.0 or theta <= 0.0:
        raise ValueError("gamma and theta must be positive")
    y = np.asarray(y).reshape(-1)
    n = y.size
    H = gamma * K + theta * np.eye(n)
    current_jitter = float(jitter)
    while True:
        try:
            L = np.linalg.cholesky(H + current_jitter * np.eye(n))
            break
        except np.linalg.LinAlgError:
            if current_jitter >= 1e-3:
                return np.nan
            current_jitter *= 10.0
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    log_det = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (y @ alpha + log_det + n * np.log(2.0 * np.pi))
