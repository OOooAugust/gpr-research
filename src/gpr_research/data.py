"""
Data generation utilities for GPR simulation experiments.

Provides functions to sample latent GP values and noisy observations on grids,
supporting RBF, fBM, and white-noise kernels.
"""

import numpy as np


# ===================================================================
# Kernel builders (standalone, no sklearn dependency)
# ===================================================================

def _pairwise_sq_dists(X):
    """Squared pairwise Euclidean distances."""
    X = np.atleast_2d(X)
    d2 = (X[:, None, :] - X[None, :, :]) ** 2
    return d2.sum(axis=-1)


def rbf_covariance(X, length_scale=1.0, variance=1.0):
    """RBF kernel: k(x, x') = variance * exp(-0.5 ||x-x'||^2 / l^2)."""
    d2 = _pairwise_sq_dists(X)
    return variance * np.exp(-0.5 * d2 / (length_scale ** 2))


def fbm_covariance(X, hurst=0.5, variance=1.0):
    """
    Fractional Brownian motion covariance.

    Cov(B_H(t), B_H(s)) = (variance / 2) * (|t|^{2H} + |s|^{2H} - |t-s|^{2H})
    """
    x = np.atleast_2d(X).astype(float).ravel()
    t = np.abs(x)
    T = np.abs(x[:, None] - x[None, :])
    C = 0.5 * variance * (
        np.power(t[:, None], 2 * hurst)
        + np.power(t[None, :], 2 * hurst)
        - np.power(T, 2 * hurst)
    )
    return C


def fbm_cross_covariance(x_test, x_train, hurst=0.5, variance=1.0):
    """
    Cross-covariance k(x_test, x_train) for the fBM kernel.

    Parameters
    ----------
    x_test : (n_test,) or (n_test, 1)
    x_train : (n_train,) or (n_train, 1)
    hurst : float
    variance : float

    Returns
    -------
    K_cross : (n_test, n_train)
    """
    s = np.abs(np.asarray(x_test, dtype=float).ravel())
    t = np.abs(np.asarray(x_train, dtype=float).ravel())
    diff = np.abs(s[:, None] - t[None, :])
    return 0.5 * variance * (
        s[:, None] ** (2 * hurst)
        + t[None, :] ** (2 * hurst)
        - diff ** (2 * hurst)
    )


def build_covariance_matrix(X, kernel_type="rbf", variance=1.0,
                             length_scale=1.0, hurst=0.5):
    """
    Return a covariance matrix on *X* for the requested kernel type.

    Parameters
    ----------
    X : (n, d) array
    kernel_type : {'rbf', 'fbm', 'white'}
    variance, length_scale, hurst : kernel hyperparameters
    """
    kt = str(kernel_type).lower()
    if kt in ("rbf", "radial_basis_function"):
        return rbf_covariance(X, length_scale=length_scale, variance=variance)
    if kt in ("white", "white_noise", "whitekernel"):
        if variance <= 0.0:
            raise ValueError("variance must be positive for a white kernel")
        n = np.atleast_2d(X).shape[0]
        return variance * np.eye(n)
    if kt in ("fbm", "fractional_brownian", "fractional_brownian_motion"):
        return fbm_covariance(X, hurst=hurst, variance=variance)
    raise ValueError(f"Unsupported kernel_type '{kernel_type}'")


# ===================================================================
# Data generation
# ===================================================================

def generate_data(
    num_points=100,
    grid_min=-10.0,
    grid_max=10.0,
    length_scale=1.0,
    variance=1.0,
    noise_variance=0.1,
    rng=None,
    kernel_type="rbf",
    kernel_params=None,
    jitter=1e-10,
):
    """
    Sample latent GP values and noisy observations on a fixed grid.

    Parameters
    ----------
    num_points : int
    grid_min, grid_max : float
    length_scale, variance, noise_variance : float
    rng : numpy Generator (or None for default)
    kernel_type : {'rbf', 'fbm', 'white'}
    kernel_params : dict, optional  — extra kernel arguments (e.g. hurst)
    jitter : float, small diagonal addition for Cholesky stability

    Returns
    -------
    X : (num_points, 1)
    latent : (num_points,)
    observations : (num_points,)
    K : (num_points, num_points)
    """
    if num_points <= 1:
        raise ValueError("num_points must be greater than 1")
    if variance <= 0.0 or noise_variance <= 0.0:
        raise ValueError("variance and noise_variance must be positive")

    rng = np.random.default_rng() if rng is None else rng
    X = np.linspace(grid_min, grid_max, num_points)[:, None]

    base_params = {"variance": variance, "length_scale": length_scale, "hurst": 0.5}
    if kernel_params is not None:
        base_params.update(kernel_params)
    K = build_covariance_matrix(X, kernel_type=kernel_type, **base_params)

    chol = np.linalg.cholesky(K + jitter * np.eye(num_points))
    latent = chol @ rng.standard_normal(num_points)
    noise = rng.normal(scale=np.sqrt(noise_variance), size=num_points)
    observations = latent + noise
    return X, latent, observations, K


def generate_train_test_data(
    n_train=15,
    n_test=200,
    grid_min=-10.0,
    grid_max=10.0,
    variance=1.0,
    noise_variance=1.0,
    kernel_type="fbm",
    kernel_params=None,
    rng=None,
    jitter=1e-10,
):
    """
    Generate training and test data from **one** joint GP draw.

    Training observations include noise; test values are the true latent.

    Returns
    -------
    X_train : (n_train, 1)
    y_train : (n_train,)
    f_train : (n_train,)  — latent (noise-free) at train locations
    K_train : (n_train, n_train)
    X_test  : (n_test, 1)
    f_test  : (n_test,)   — latent at test locations
    """
    kernel_params = kernel_params or {}
    rng = np.random.default_rng() if rng is None else rng

    X_train = np.linspace(grid_min, grid_max, n_train)[:, None]
    X_test = np.linspace(grid_min, grid_max, n_test)[:, None]
    X_all = np.vstack([X_train, X_test])

    base_params = {"variance": variance, "length_scale": 1.0, "hurst": 0.5}
    base_params.update(kernel_params)
    K_all = build_covariance_matrix(X_all, kernel_type=kernel_type, **base_params)

    chol = np.linalg.cholesky(K_all + jitter * np.eye(len(X_all)))
    f_all = chol @ rng.standard_normal(len(X_all))

    f_train = f_all[:n_train]
    f_test = f_all[n_train:]
    y_train = f_train + rng.normal(scale=np.sqrt(noise_variance), size=n_train)

    K_train = build_covariance_matrix(X_train, kernel_type=kernel_type, **base_params)
    return X_train, y_train, f_train, K_train, X_test, f_test


def generate_gp_data(
    n=200,
    hurst=0.7,
    seed=0,
    rho_true=10.0,
    sigma2=1.0,
    x_min=0.0,
    x_max=1.0,
    jitter=1e-10,
):
    """
    Simple fBM-specific convenience: generate x, K, y in one call.

    Model: f ~ N(0, rho_true * K),  y = f + eps,  eps ~ N(0, sigma2 * I).

    Returns
    -------
    x : (n,)
    K : (n, n) — fBM covariance (variance=1)
    y : (n,)
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(x_min, x_max, n)

    # Build fBM kernel with abs-value inputs
    X = x.reshape(-1, 1)
    absdiff = np.abs(X - X.T)
    K = 0.5 * (
        np.abs(X) ** (2 * hurst)
        + np.abs(X.T) ** (2 * hurst)
        - absdiff ** (2 * hurst)
    )
    K = (K + K.T) / 2.0 + jitter * np.eye(n)

    L = np.linalg.cholesky(K)
    f = np.sqrt(rho_true) * (L @ rng.standard_normal(n))
    eps = np.sqrt(sigma2) * rng.standard_normal(n)
    y = f + eps
    return x, K, y