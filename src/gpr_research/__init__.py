"""
gpr_research — Gaussian Process Regression research toolkit.

Submodules
----------
kernels          sklearn-compatible fBM kernel
data             data generation (grid, train/test split, fBM convenience)
likelihood       log-likelihood, gradient, Hessian, profile LL
phi_roots        Phi(rho) root finding for stationary points
model_selection  GCV, ISE, comparison utilities
plotting         matplotlib + Plotly visualisation helpers
"""

from . import kernels, data, likelihood, phi_roots, model_selection, plotting

__all__ = [
    "kernels",
    "data",
    "likelihood",
    "phi_roots",
    "model_selection",
    "plotting",
]