"""Tests for kernels.py — shape, symmetry, PSD, sklearn API."""

import numpy as np
import pytest
from gpr_research.kernels import FBMKernel


@pytest.fixture
def X():
    return np.linspace(0.1, 1.0, 20).reshape(-1, 1)


class TestFBMKernel:
    def test_shape_square(self, X):
        k = FBMKernel(hurst=0.5)
        K = k(X)
        assert K.shape == (X.shape[0], X.shape[0])

    def test_shape_rectangular(self, X):
        Y = np.linspace(0.2, 0.8, 10).reshape(-1, 1)
        k = FBMKernel(hurst=0.7)
        K = k(X, Y)
        assert K.shape == (X.shape[0], Y.shape[0])

    def test_symmetry(self, X):
        k = FBMKernel(hurst=0.5)
        K = k(X)
        np.testing.assert_allclose(K, K.T, atol=1e-12)

    def test_psd(self, X):
        k = FBMKernel(hurst=0.7)
        K = k(X)
        eigvals = np.linalg.eigvalsh(K)
        assert np.all(eigvals >= -1e-10), f"Smallest eigenvalue: {eigvals.min()}"

    def test_diag(self, X):
        k = FBMKernel(hurst=0.6)
        K = k(X)
        d = k.diag(X)
        np.testing.assert_allclose(d, np.diag(K), atol=1e-12)

    def test_is_stationary(self):
        k = FBMKernel()
        assert k.is_stationary() is False

    def test_brownian_motion_case(self, X):
        """H=0.5 should recover standard BM: k(s,t) = 0.5*(|s|+|t|-|s-t|) = min(|s|,|t|)."""
        k = FBMKernel(hurst=0.5, variance=1.0)
        K = k(X)
        x = np.abs(X.ravel())
        K_expected = np.minimum(x[:, None], x[None, :])
        np.testing.assert_allclose(K, K_expected, atol=1e-12)

    def test_clone(self):
        """sklearn clone should work."""
        from sklearn.base import clone
        k = FBMKernel(hurst=0.8, variance=2.0)
        k2 = clone(k)
        assert k2.hurst == 0.8
        assert k2.variance == 2.0