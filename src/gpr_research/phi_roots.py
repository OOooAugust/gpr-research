"""
Phi(rho) root finding for stationary points of the profile log-likelihood.

The profile log-likelihood ell(rho) has stationary points where
    Phi(rho) = theta_1(rho) - theta_2(rho) = 0.
This module finds all such roots via grid scanning + bisection.
"""

import numpy as np

from .likelihood import (
    prep_eigs,
    loglik_rho_theta,
    compute_profile_theta,
    compute_profile_loglik,
)


# ===================================================================
# Helpers
# ===================================================================

def _theta_components_from_rho(rho, eigvals, z):
    """
    Compute theta_1 and theta_2 from the Phi-root condition.

    Parameters
    ----------
    rho : float
    eigvals : (n,) eigenvalues of K
    z : (n,) projections Q^T y  (NOT squared)

    Returns
    -------
    theta_1, theta_2, a_vals
    """
    denom = 1.0 + rho * eigvals
    a_vals = 1.0 / denom
    w_vals = (z ** 2) / (denom ** 2)
    theta_1 = np.sum(eigvals * w_vals) / np.sum(eigvals * a_vals)
    theta_2 = np.sum(w_vals) / np.sum(a_vals)
    return theta_1, theta_2, a_vals


def phi_rho(rho, lam, z2):
    """
    Phi(rho) = theta_1(rho) - theta_2(rho).

    Parameters
    ----------
    rho : float  (must be > 0)
    lam : (n,)   eigenvalues of K
    z2  : (n,)   squared projections (Q^T y)^2
    """
    if rho <= 0:
        return np.nan
    d = 1.0 + rho * lam
    if np.any(d <= 0):
        return np.nan

    a = 1.0 / d
    w = z2 / (d ** 2)

    denom1 = np.sum(lam * a)
    denom2 = np.sum(a)
    if denom1 <= 0 or denom2 <= 0:
        return np.nan

    theta1 = np.sum(lam * w) / denom1
    theta2 = np.sum(w) / denom2
    return theta1 - theta2


def posterior_mean_from_rho(eigvals, eigvecs, z, rho):
    """
    Posterior mean at training locations for a given rho.

    mu(rho) = Q * diag(rho * lam / (1 + rho * lam)) * z
    """
    gains = (rho * eigvals) / (1.0 + rho * eigvals)
    return eigvecs @ (gains * z)


# ===================================================================
# Bisection
# ===================================================================

def _bisection_in_log_space(lam, z2, low, high, tol=1e-12, max_iter=80):
    """Bisect Phi(rho) = 0 in log(rho) space."""
    log_low = np.log(low)
    log_high = np.log(high)
    flo = phi_rho(np.exp(log_low), lam, z2)
    for _ in range(max_iter):
        log_mid = 0.5 * (log_low + log_high)
        mid = np.exp(log_mid)
        fmid = phi_rho(mid, lam, z2)
        if not np.isfinite(fmid):
            break
        if abs(fmid) < tol:
            return mid
        if flo * fmid <= 0:
            log_high = log_mid
        else:
            log_low = log_mid
            flo = fmid
    return np.exp(0.5 * (log_low + log_high))


# ===================================================================
# Root finders
# ===================================================================

def compute_phi_curve(K, y, rho_grid=None, log_rho_bounds=(-6, 6), n_rho=400):
    """
    Evaluate Phi(rho) along a rho grid.

    Returns
    -------
    rho_grid : (n_rho,)
    phi_values : (n_rho,)
    eigvals : (n,)
    eigvecs : (n, n)
    z : (n,)  — projections Q^T y (NOT squared)
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    eigvals, eigvecs = np.linalg.eigh(K)
    z = eigvecs.T @ y

    if rho_grid is None:
        rho_grid = np.logspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
    else:
        rho_grid = np.asarray(rho_grid, dtype=float)

    z2 = z ** 2
    phi_values = np.array([phi_rho(r, eigvals, z2) for r in rho_grid], dtype=float)
    return rho_grid, phi_values, eigvals, eigvecs, z


def find_all_phi_roots(K, y, rho_grid=None,
                       log_rho_bounds=(-8, 12), n_rho=2000, tol=1e-12):
    """
    Find all sign-change roots of Phi on a rho grid, refined by bisection.

    Returns
    -------
    lam : (n,)  eigenvalues
    z2  : (n,)  squared projections
    roots : list of dicts with keys 'rho', 'theta', 'log_likelihood'
    """
    lam, z2, n = prep_eigs(K, y)

    if rho_grid is None:
        log_rho = np.linspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
        rho_grid = 10.0 ** log_rho
    else:
        rho_grid = np.asarray(rho_grid, dtype=float)

    phi_vals = np.array([phi_rho(r, lam, z2) for r in rho_grid], dtype=float)

    roots = []
    for i in range(len(rho_grid) - 1):
        a_r, b_r = rho_grid[i], rho_grid[i + 1]
        fa, fb = phi_vals[i], phi_vals[i + 1]
        if not np.isfinite(fa) or not np.isfinite(fb):
            continue
        if fa == 0.0:
            r_star = a_r
        elif fa * fb > 0:
            continue
        else:
            r_star = _bisection_in_log_space(lam, z2, a_r, b_r, tol=tol)

        th_star = compute_profile_theta(r_star, lam, z2, n)
        ll_star = loglik_rho_theta(r_star, th_star, lam, z2, n)
        roots.append({
            "rho": float(r_star),
            "theta": float(th_star),
            "log_likelihood": float(ll_star),
        })

    # Deduplicate near-identical roots
    roots_sorted = sorted(roots, key=lambda d: d["rho"])
    dedup = []
    for r in roots_sorted:
        if not dedup or abs(np.log(r["rho"]) - np.log(dedup[-1]["rho"])) > 1e-6:
            dedup.append(r)

    return lam, z2, dedup


def solve_ridge_ratio(K, y, eigvals=None, eigvecs=None,
                      rho_grid=None, tol=1e-8):
    """
    Find the single best Phi-root (highest log-likelihood).

    Returns dict with keys: rho, theta, gamma, log_likelihood, mean.
    """
    if eigvals is None or eigvecs is None:
        eigvals, eigvecs = np.linalg.eigh(K)
    z = eigvecs.T @ y
    z2 = z ** 2
    n = y.size

    if rho_grid is None:
        rho_grid = np.logspace(-6, 6, 200)

    phi_values = [phi_rho(r, eigvals, z2) for r in rho_grid]

    # Find first sign change
    bracket = None
    prev_val, prev_rho = phi_values[0], rho_grid[0]
    for val, rho in zip(phi_values[1:], rho_grid[1:]):
        if not np.isfinite(prev_val) or not np.isfinite(val):
            prev_val, prev_rho = val, rho
            continue
        if prev_val * val < 0:
            bracket = (prev_rho, rho)
            break
        prev_val, prev_rho = val, rho

    if bracket is None:
        idx = int(np.argmin(np.abs(phi_values)))
        rho_star = rho_grid[idx]
    else:
        rho_star = _bisection_in_log_space(eigvals, z2, bracket[0], bracket[1], tol=tol)

    theta_star = compute_profile_theta(rho_star, eigvals, z2, n)
    gamma_star = rho_star * theta_star
    mu_star = posterior_mean_from_rho(eigvals, eigvecs, z, rho_star)

    from .likelihood import loglik_from_matrices
    log_like = loglik_from_matrices(y, K, gamma_star, theta_star)

    return {
        "rho": rho_star,
        "theta": theta_star,
        "gamma": gamma_star,
        "log_likelihood": log_like,
        "mean": mu_star,
    }
