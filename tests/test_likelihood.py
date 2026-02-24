"""Tests for likelihood.py — log-likelihood, gradient, Hessian, profile."""

import numpy as np
import pytest
from gpr_research.data import generate_gp_data
from gpr_research.likelihood import (
    prep_eigs,
    loglik_rho_theta,
    grad_rho_theta,
    hess_rho_theta,
    compute_profile_theta,
    compute_profile_loglik,
    compute_profile_loglik_derivative,
    compute_profile_loglik_second_derivative,
    loglik_gamma_theta,
    loglik_from_matrices,
)


@pytest.fixture
def problem():
    x, K, y = generate_gp_data(n=30, hurst=0.5, seed=7, rho_true=5.0, sigma2=1.0)
    lam, z2, n = prep_eigs(K, y)
    return K, y, lam, z2, n


class TestPrepEigs:
    def test_shapes(self, problem):
        K, y, lam, z2, n = problem
        assert lam.shape == (n,)
        assert z2.shape == (n,)

    def test_nonneg_eigenvalues(self, problem):
        _, _, lam, _, _ = problem
        assert np.all(lam >= 0)


class TestLoglikRhoTheta:
    def test_finite(self, problem):
        _, _, lam, z2, n = problem
        ll = loglik_rho_theta(1.0, 0.5, lam, z2, n)
        assert np.isfinite(ll)

    def test_invalid_params(self, problem):
        _, _, lam, z2, n = problem
        assert np.isnan(loglik_rho_theta(-1, 0.5, lam, z2, n))
        assert np.isnan(loglik_rho_theta(1.0, -1, lam, z2, n))

    def test_agrees_with_cholesky(self, problem):
        K, y, lam, z2, n = problem
        rho, theta = 3.0, 0.5
        ll_eig = loglik_rho_theta(rho, theta, lam, z2, n)
        ll_chol = loglik_from_matrices(y, K, rho * theta, theta)
        np.testing.assert_allclose(ll_eig, ll_chol, atol=1e-6)


class TestGradient:
    def test_finite(self, problem):
        _, _, lam, z2, n = problem
        dr, dt = grad_rho_theta(1.0, 0.5, lam, z2, n)
        assert np.isfinite(dr) and np.isfinite(dt)

    def test_numerical_gradient(self, problem):
        _, _, lam, z2, n = problem
        rho, theta = 2.0, 0.3
        eps = 1e-6
        dr, dt = grad_rho_theta(rho, theta, lam, z2, n)
        dr_num = (loglik_rho_theta(rho + eps, theta, lam, z2, n)
                  - loglik_rho_theta(rho - eps, theta, lam, z2, n)) / (2 * eps)
        dt_num = (loglik_rho_theta(rho, theta + eps, lam, z2, n)
                  - loglik_rho_theta(rho, theta - eps, lam, z2, n)) / (2 * eps)
        np.testing.assert_allclose(dr, dr_num, rtol=1e-4)
        np.testing.assert_allclose(dt, dt_num, rtol=1e-4)


class TestHessian:
    def test_numerical_hessian(self, problem):
        _, _, lam, z2, n = problem
        rho, theta = 2.0, 0.3
        eps = 1e-5
        H11, H12, H22 = hess_rho_theta(rho, theta, lam, z2, n)
        # Numerical H11
        _, dt_p = grad_rho_theta(rho + eps, theta, lam, z2, n)
        _, dt_m = grad_rho_theta(rho - eps, theta, lam, z2, n)
        dr_p, _ = grad_rho_theta(rho + eps, theta, lam, z2, n)
        dr_m, _ = grad_rho_theta(rho - eps, theta, lam, z2, n)
        H11_num = (dr_p - dr_m) / (2 * eps)
        np.testing.assert_allclose(H11, H11_num, rtol=1e-3)


class TestProfileLikelihood:
    def test_profile_theta_positive(self, problem):
        _, _, lam, z2, n = problem
        th = compute_profile_theta(1.0, lam, z2, n)
        assert th > 0

    def test_profile_loglik_finite(self, problem):
        _, _, lam, z2, n = problem
        ll = compute_profile_loglik(1.0, lam, z2, n)
        assert np.isfinite(ll)

    def test_derivative_zero_at_maximum(self, problem):
        """Profile LL derivative should be near zero at profile MLE."""
        _, _, lam, z2, n = problem
        rho_grid = np.logspace(-3, 5, 1000)
        lls = [compute_profile_loglik(r, lam, z2, n) for r in rho_grid]
        rho_best = rho_grid[np.nanargmax(lls)]
        dll = compute_profile_loglik_derivative(rho_best, lam, z2, n)
        assert abs(dll) < 0.1  # coarse grid, so tolerance is loose


class TestGammaThetaWrapper:
    def test_consistent(self, problem):
        _, _, lam, z2, n = problem
        rho, theta = 3.0, 0.5
        gamma = rho * theta
        ll_rt = loglik_rho_theta(rho, theta, lam, z2, n)
        ll_gt = loglik_gamma_theta(gamma, theta, lam, z2, n)
        np.testing.assert_allclose(ll_rt, ll_gt, atol=1e-12)
