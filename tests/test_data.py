"""Tests for data.py — generation, shapes, determinism."""

import numpy as np
import pytest
from gpr_research.data import (
    generate_data,
    generate_train_test_data,
    generate_gp_data,
    build_covariance_matrix,
    fbm_cross_covariance,
)


class TestBuildCovarianceMatrix:
    def test_fbm_shape(self):
        X = np.linspace(0, 1, 20).reshape(-1, 1)
        K = build_covariance_matrix(X, kernel_type="fbm", hurst=0.5)
        assert K.shape == (20, 20)

    def test_rbf_shape(self):
        X = np.linspace(-5, 5, 30).reshape(-1, 1)
        K = build_covariance_matrix(X, kernel_type="rbf", length_scale=1.0)
        assert K.shape == (30, 30)

    def test_symmetry(self):
        X = np.linspace(0.1, 2.0, 15).reshape(-1, 1)
        K = build_covariance_matrix(X, kernel_type="fbm", hurst=0.7)
        np.testing.assert_allclose(K, K.T, atol=1e-12)

    def test_unknown_kernel(self):
        X = np.linspace(0, 1, 5).reshape(-1, 1)
        with pytest.raises(ValueError):
            build_covariance_matrix(X, kernel_type="unknown")


class TestFBMCrossCovariance:
    def test_shape(self):
        x_test = np.linspace(0.1, 1.0, 50)
        x_train = np.linspace(0.1, 1.0, 10)
        K_cross = fbm_cross_covariance(x_test, x_train, hurst=0.5)
        assert K_cross.shape == (50, 10)


class TestGenerateData:
    def test_shapes(self):
        X, latent, obs, K = generate_data(num_points=50, rng=np.random.default_rng(0))
        assert X.shape == (50, 1)
        assert latent.shape == (50,)
        assert obs.shape == (50,)
        assert K.shape == (50, 50)

    def test_deterministic(self):
        a = generate_data(num_points=20, rng=np.random.default_rng(42))
        b = generate_data(num_points=20, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(a[2], b[2])

    def test_invalid_num_points(self):
        with pytest.raises(ValueError):
            generate_data(num_points=1)


class TestGenerateTrainTestData:
    def test_shapes(self):
        X_tr, y_tr, f_tr, K_tr, X_te, f_te = generate_train_test_data(
            n_train=10, n_test=50, rng=np.random.default_rng(0),
        )
        assert X_tr.shape == (10, 1)
        assert y_tr.shape == (10,)
        assert K_tr.shape == (10, 10)
        assert X_te.shape == (50, 1)
        assert f_te.shape == (50,)


class TestGenerateGPData:
    def test_shapes(self):
        x, K, y = generate_gp_data(n=30, seed=0)
        assert x.shape == (30,)
        assert K.shape == (30, 30)
        assert y.shape == (30,)

    def test_deterministic(self):
        _, _, y1 = generate_gp_data(n=20, seed=99)
        _, _, y2 = generate_gp_data(n=20, seed=99)
        np.testing.assert_array_equal(y1, y2)
