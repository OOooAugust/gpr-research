"""Tests for phi_roots.py — root finding, Phi(rho)=0 at roots."""

import numpy as np
import pytest
from gpr_research.data import generate_gp_data
from gpr_research.likelihood import prep_eigs
from gpr_research.phi_roots import (
    phi_rho,
    find_all_phi_roots,
    posterior_mean_from_rho,
    compute_phi_curve,
    solve_ridge_ratio,
)


@pytest.fixture
def simple_problem():
    """Small fBM problem with known root."""
    x, K, y = generate_gp_data(n=20, hurst=0.5, seed=42, rho_true=10.0, sigma2=1.0)
    return K, y


class TestPhiRho:
    def test_positive_rho_only(self):
        lam = np.array([0.5, 1.0, 2.0])
        z2 = np.array([1.0, 2.0, 0.5])
        assert np.isnan(phi_rho(0.0, lam, z2))
        assert np.isnan(phi_rho(-1.0, lam, z2))

    def test_finite_output(self):
        lam = np.array([0.5, 1.0, 2.0])
        z2 = np.array([1.0, 2.0, 0.5])
        val = phi_rho(1.0, lam, z2)
        assert np.isfinite(val)


class TestFindAllPhiRoots:
    def test_returns_correct_keys(self, simple_problem):
        K, y = simple_problem
        lam, z2, roots = find_all_phi_roots(K, y)
        assert isinstance(roots, list)
        if roots:
            assert "rho" in roots[0]
            assert "theta" in roots[0]
            assert "log_likelihood" in roots[0]

    def test_phi_near_zero_at_roots(self, simple_problem):
        K, y = simple_problem
        lam, z2, roots = find_all_phi_roots(K, y)
        for r in roots:
            val = phi_rho(r["rho"], lam, z2)
            assert abs(val) < 1e-6, f"Phi(rho)={val} at root rho={r['rho']}"

    def test_positive_theta_at_roots(self, simple_problem):
        K, y = simple_problem
        _, _, roots = find_all_phi_roots(K, y)
        for r in roots:
            assert r["theta"] > 0

    def test_custom_rho_grid(self, simple_problem):
        K, y = simple_problem
        rho_grid = np.logspace(-2, 4, 500)
        _, _, roots = find_all_phi_roots(K, y, rho_grid=rho_grid)
        assert isinstance(roots, list)


class TestPosteriorMean:
    def test_shape(self, simple_problem):
        K, y = simple_problem
        eigvals, eigvecs = np.linalg.eigh(K)
        z = eigvecs.T @ y
        mu = posterior_mean_from_rho(eigvals, eigvecs, z, 1.0)
        assert mu.shape == y.shape


class TestComputePhiCurve:
    def test_returns_arrays(self, simple_problem):
        K, y = simple_problem
        rho_grid, phi_vals, eigvals, eigvecs, z = compute_phi_curve(K, y)
        assert len(rho_grid) == len(phi_vals)
        assert len(eigvals) == len(y)


class TestSolveRidgeRatio:
    def test_returns_dict(self, simple_problem):
        K, y = simple_problem
        result = solve_ridge_ratio(K, y)
        assert "rho" in result
        assert "theta" in result
        assert "gamma" in result
        assert "mean" in result
        assert result["rho"] > 0
        assert result["theta"] > 0