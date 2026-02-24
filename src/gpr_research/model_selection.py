"""
Model selection criteria: GCV, ISE, and comparison utilities.

All functions work in the (rho, theta) parameterisation.
"""

import numpy as np

from .likelihood import prep_eigs, compute_profile_loglik
from .phi_roots import find_all_phi_roots
from .data import build_covariance_matrix, fbm_cross_covariance


# ===================================================================
# GCV
# ===================================================================

def compute_gcv(rho, lam, z2, n):
    """
    Generalised Cross-Validation criterion.

    GCV(rho) = (y^T H_n^{-2} y) * n^2 / tr(H_n^{-1})^2

    where H_n = I + rho * K.
    """
    d = 1.0 + rho * lam
    yHinv2y = np.sum(z2 / (d ** 2))
    trHinv = np.sum(1.0 / d)
    if trHinv <= 0:
        return np.nan
    return yHinv2y * n ** 2 / (trHinv ** 2)


# ===================================================================
# ISE (Integrated Squared Error)
# ===================================================================

def posterior_mean_test(rho, K_train, y_train, K_cross, jitter=1e-10):
    """
    GP posterior mean at test locations.

    f_hat(x*) = rho * K(x*, X) * (rho * K + I)^{-1} y
    """
    n = len(y_train)
    H_n = rho * K_train + np.eye(n)
    L = np.linalg.cholesky(H_n + jitter * np.eye(n))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train))
    return rho * K_cross @ alpha


def ise_at_rho(rho, K_train, y_train, K_cross, f_test, jitter=1e-10):
    """
    ISE(rho) = (1 / n_test) * sum_i [f(x*_i) - f_hat(x*_i)]^2.
    """
    try:
        f_hat = posterior_mean_test(rho, K_train, y_train, K_cross, jitter)
    except np.linalg.LinAlgError:
        return np.nan
    return float(np.mean((f_test - f_hat) ** 2))


def compute_ise(rho, X_train, y_train, X_test, f_test, K_train,
                kernel_type="fbm", kernel_params=None):
    """
    ISE with automatic cross-covariance computation.

    Supports 'fbm' and 'rbf' kernel types.
    """
    kernel_params = kernel_params or {}

    if kernel_type.lower() in ("fbm", "fractional_brownian", "fractional_brownian_motion"):
        hurst = kernel_params.get("hurst", 0.5)
        variance = kernel_params.get("variance", 1.0)
        k_star = fbm_cross_covariance(X_test, X_train, hurst=hurst, variance=variance)
    elif kernel_type.lower() in ("rbf", "radial_basis_function"):
        length_scale = kernel_params.get("length_scale", 1.0)
        variance = kernel_params.get("variance", 1.0)
        d2 = np.sum(
            (np.atleast_2d(X_test)[:, None, :] - np.atleast_2d(X_train)[None, :, :]) ** 2,
            axis=-1,
        )
        k_star = variance * np.exp(-0.5 * d2 / (length_scale ** 2))
    else:
        raise ValueError(f"Unsupported kernel_type '{kernel_type}'")

    return ise_at_rho(rho, K_train, y_train, k_star, f_test)


# ===================================================================
# Joint optimiser comparison
# ===================================================================

def compute_optimal_rhos_and_ise(
    X_train, y_train, K_train, X_test, f_test,
    kernel_type="fbm", kernel_params=None,
    log_rho_bounds=(-6, 6), n_rho=300,
):
    """
    Find optimal rho for ISE, GCV, and profile log-likelihood on a grid.

    Returns
    -------
    rho_ise, rho_gcv, rho_ll : float — optimal rho for each criterion
    ise_at_rho_ise, ise_at_rho_gcv, ise_at_rho_ll : float — ISE evaluated there
    """
    kernel_params = kernel_params or {}
    lam, Q = np.linalg.eigh(K_train)
    z = Q.T @ y_train
    z2 = z ** 2
    n = len(y_train)

    log_rho = np.linspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
    rho = 10.0 ** log_rho

    ise_vals = np.array([
        compute_ise(r, X_train, y_train, X_test, f_test, K_train,
                    kernel_type, kernel_params)
        for r in rho
    ])
    gcv_vals = np.array([compute_gcv(r, lam, z2, n) for r in rho])
    loglik_vals = np.array([compute_profile_loglik(r, lam, z2, n) for r in rho])

    valid_ise = np.isfinite(ise_vals)
    valid_gcv = np.isfinite(gcv_vals)
    valid_ll = np.isfinite(loglik_vals)

    if not (valid_ise.any() and valid_gcv.any() and valid_ll.any()):
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    idx_ise = np.argmin(ise_vals[valid_ise])
    idx_gcv = np.argmin(gcv_vals[valid_gcv])
    idx_ll = np.argmax(loglik_vals[valid_ll])

    rho_ise = rho[valid_ise][idx_ise]
    rho_gcv = rho[valid_gcv][idx_gcv]
    rho_ll = rho[valid_ll][idx_ll]

    ise_at_rho_ise = ise_vals[valid_ise][idx_ise]
    ise_at_rho_gcv = compute_ise(
        rho_gcv, X_train, y_train, X_test, f_test, K_train,
        kernel_type, kernel_params,
    )
    ise_at_rho_ll = compute_ise(
        rho_ll, X_train, y_train, X_test, f_test, K_train,
        kernel_type, kernel_params,
    )
    return rho_ise, rho_gcv, rho_ll, ise_at_rho_ise, ise_at_rho_gcv, ise_at_rho_ll
