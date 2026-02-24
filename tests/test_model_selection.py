"""Tests for model_selection.py — GCV, ISE."""

import numpy as np
import pytest
from gpr_research.data import generate_gp_data, generate_train_test_data
from gpr_research.likelihood import prep_eigs
from gpr_research.model_selection import compute_gcv, ise_at_rho, posterior_mean_test
from gpr_research.data import fbm_cross_covariance


@pytest.fixture
def train_test():
    X_tr, y_tr, f_tr, K_tr, X_te, f_te = generate_train_test_data(
        n_train=15, n_test=50, kernel_type="fbm",
        kernel_params={"hurst": 0.5}, rng=np.random.default_rng(0),
    )
    return X_tr, y_tr, K_tr, X_te, f_te


class TestGCV:
    def test_positive(self):
        x, K, y = generate_gp_data(n=20, seed=0)
        lam, z2, n = prep_eigs(K, y)
        gcv = compute_gcv(1.0, lam, z2, n)
        assert np.isfinite(gcv) and gcv > 0


class TestISE:
    def test_nonneg(self, train_test):
        X_tr, y_tr, K_tr, X_te, f_te = train_test
        K_cross = fbm_cross_covariance(X_te, X_tr, hurst=0.5)
        ise = ise_at_rho(1.0, K_tr, y_tr, K_cross, f_te)
        assert np.isfinite(ise) and ise >= 0


class TestPosteriorMean:
    def test_shape(self, train_test):
        X_tr, y_tr, K_tr, X_te, _ = train_test
        K_cross = fbm_cross_covariance(X_te, X_tr, hurst=0.5)
        f_hat = posterior_mean_test(1.0, K_tr, y_tr, K_cross)
        assert f_hat.shape == (X_te.shape[0],)
