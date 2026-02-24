"""
Visualisation helpers (matplotlib + Plotly).

All plot functions return (fig, ax) or (fig, axes) and an optional
diagnostic dict.  None of them call plt.show() — the caller decides.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:
    import plotly.graph_objects as go
except ImportError:  # plotly is optional
    go = None

from .likelihood import (
    prep_eigs,
    loglik_rho_theta,
    hess_rho_theta,
    compute_profile_theta,
    compute_profile_loglik,
    compute_profile_loglik_derivative,
)
from .phi_roots import find_all_phi_roots
from .model_selection import compute_gcv, compute_ise


# ===================================================================
# Phi(rho) root plot
# ===================================================================

def plot_phi_root(K, y, rho_grid=None, ylim=None):
    """
    Plot Phi(rho) curve with roots marked.

    Returns
    -------
    fig, ax, roots
    """
    from .phi_roots import phi_rho

    lam, z2, roots_dedup = find_all_phi_roots(K, y, rho_grid=rho_grid)
    n = len(np.asarray(y).ravel())

    if rho_grid is None:
        rho_grid = np.logspace(-6, 6, 400)
    phi_vals = np.array([phi_rho(r, lam, z2) for r in rho_grid])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.log10(rho_grid), phi_vals, label="Phi(rho)")
    ax.axhline(0.0, color="k", linestyle="--", linewidth=1.0)
    for r in roots_dedup:
        ax.axvline(np.log10(r["rho"]), color="red", linestyle=":", linewidth=1.0)
        ax.scatter(np.log10(r["rho"]), 0.0, color="red", marker="x", s=60, label="Phi root")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("log10 rho")
    ax.set_ylabel("Phi(rho)")
    ax.set_title("Phi(rho) with roots")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys())
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig, ax, roots_dedup


# ===================================================================
# Hessian negative-definite regions (log10 axes)
# ===================================================================

def plot_hessian_negdef_region(
    K, y,
    rho_min=0.0, rho_max=None, n_rho=250,
    theta_min=None, theta_max=None, n_theta=250,
    show_loglik=True, cmap="GnBu",
    xlim=None, ylim=None,
):
    """Hessian neg-def region on *linear* (rho, theta) axes."""
    lam, z2, n = prep_eigs(K, y)
    lam_max = lam.max()
    if rho_max is None:
        rho_max = 3.0 / lam_max if lam_max > 0 else 3.0
    y_var = float(np.var(y))
    if theta_min is None:
        theta_min = max(1e-8, y_var * 1e-3)
    if theta_max is None:
        theta_max = (10.0 * y_var) if y_var > 0 else 10.0

    rho = np.linspace(rho_min, rho_max, n_rho)
    theta = np.linspace(theta_min, theta_max, n_theta)
    R, T = np.meshgrid(rho, theta, indexing="xy")

    negdef = np.zeros_like(R, dtype=bool)
    L = np.full_like(R, np.nan, dtype=float) if show_loglik else None

    for i in range(n_theta):
        th = T[i, 0]
        for j in range(n_rho):
            rh = R[i, j]
            if th <= 0 or np.any(1.0 + rh * lam <= 0):
                continue
            H11, H12, H22 = hess_rho_theta(rh, th, lam, z2, n)
            det = H11 * H22 - H12 ** 2
            negdef[i, j] = (H11 < 0) and (det > 0)
            if show_loglik:
                L[i, j] = loglik_rho_theta(rh, th, lam, z2, n)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title("Region where Hessian is negative definite")
    if show_loglik and np.isfinite(L).any():
        cs = ax.contour(R, T, L, levels=12, colors="gray", linewidths=0.8, alpha=0.7)
        ax.clabel(cs, inline=True, fontsize=8, fmt="ℓ=%.1f")
    ax.contourf(R, T, negdef.astype(float), levels=[0.5, 1.5], alpha=0.35, cmap=cmap)
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"$\theta$")
    ax.grid(True, alpha=0.3)
    if xlim is None:
        xlim = (rho_min, rho_max)
    if ylim is None:
        ylim = (theta_min, theta_max)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    plt.tight_layout()
    return fig, ax


def plot_hessian_conditions_loglog(
    K, y,
    log_rho_min=-3.0, log_rho_max=1.0, n_rho=220,
    log_theta_min=-6.0, log_theta_max=-2.0, n_theta=220,
    show_loglik=True,
    alpha_H11=0.25, alpha_det=0.25, alpha_overlap=0.5,
):
    """
    Plot H11 <= 0 / det(H) >= 0 / overlap regions in log10 space.

    Returns fig, ax, diagnostic dict.
    """
    lam, z2, n = prep_eigs(K, y)

    log_rho_vals = np.linspace(log_rho_min, log_rho_max, n_rho)
    log_theta_vals = np.linspace(log_theta_min, log_theta_max, n_theta)
    U, V = np.meshgrid(log_rho_vals, log_theta_vals, indexing="xy")
    R = 10.0 ** U
    T = 10.0 ** V

    H11_grid = np.full_like(R, np.nan, dtype=float)
    detH = np.full_like(R, np.nan, dtype=float)
    L = np.full_like(R, np.nan, dtype=float) if show_loglik else None

    for i in range(n_theta):
        for j in range(n_rho):
            rho, theta = R[i, j], T[i, j]
            if theta <= 0 or np.any(1.0 + rho * lam <= 0):
                continue
            H11_ij, H12_ij, H22_ij = hess_rho_theta(rho, theta, lam, z2, n)
            H11_grid[i, j] = H11_ij
            detH[i, j] = H11_ij * H22_ij - H12_ij ** 2
            if show_loglik:
                L[i, j] = loglik_rho_theta(rho, theta, lam, z2, n)

    cond_H11 = H11_grid <= 0.0
    cond_det = detH >= 0.0
    cond_overlap = cond_H11 & cond_det
    cond_H11_only = cond_H11 & ~cond_det
    cond_det_only = cond_det & ~cond_H11

    fig, ax = plt.subplots(figsize=(8, 6))
    if show_loglik and L is not None and np.isfinite(L).any():
        cs = ax.contour(U, V, L, levels=10, colors="lightgray", linewidths=0.8)
        ax.clabel(cs, inline=True, fontsize=7, fmt="ℓ=%.1f")

    handles = []
    if np.any(cond_H11_only):
        ax.contourf(U, V, cond_H11_only.astype(float), levels=[0.5, 1.5],
                    colors=["tab:blue"], alpha=alpha_H11, antialiased=True)
        handles.append(Patch(facecolor="tab:blue", alpha=alpha_H11, edgecolor="none",
                             label="Region A: H11 ≤ 0 (only)"))
    if np.any(cond_det_only):
        ax.contourf(U, V, cond_det_only.astype(float), levels=[0.5, 1.5],
                    colors=["tab:green"], alpha=alpha_det, antialiased=True)
        handles.append(Patch(facecolor="tab:green", alpha=alpha_det, edgecolor="none",
                             label="Region B: det(H) ≥ 0 (only)"))
    if np.any(cond_overlap):
        ax.contourf(U, V, cond_overlap.astype(float), levels=[0.5, 1.5],
                    colors=["violet"], alpha=alpha_overlap, antialiased=True)
        handles.append(Patch(facecolor="violet", alpha=alpha_overlap, edgecolor="none",
                             label="Overlap: H11 ≤ 0 & det(H) ≥ 0"))

    ax.set_xlabel("log10 rho")
    ax.set_ylabel("log10 theta")
    ax.set_title("Hessian conditions in (log10 rho, log10 theta) space")
    if handles:
        ax.legend(handles, [h.get_label() for h in handles],
                  loc="upper right", frameon=True, fancybox=True, shadow=True, fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    diagnostic = {
        "log_rho": U, "log_theta": V, "H11": H11_grid, "detH": detH,
        "cond_H11": cond_H11, "cond_det": cond_det, "cond_overlap": cond_overlap,
        "loglik": L,
    }
    return fig, ax, diagnostic


def plot_det_nonnegative_region_loglog(
    K, y,
    log_rho_min=-3.0, log_rho_max=1.0, n_rho=220,
    log_theta_min=-6.0, log_theta_max=-2.0, n_theta=220,
    show_loglik=True, alpha_region=0.4,
):
    """Plot only the det(H) >= 0 region in log10 space."""
    lam, z2, n = prep_eigs(K, y)

    log_rho_vals = np.linspace(log_rho_min, log_rho_max, n_rho)
    log_theta_vals = np.linspace(log_theta_min, log_theta_max, n_theta)
    U, V = np.meshgrid(log_rho_vals, log_theta_vals, indexing="xy")
    R = 10.0 ** U
    T = 10.0 ** V

    detH = np.full_like(R, np.nan, dtype=float)
    L = np.full_like(R, np.nan, dtype=float) if show_loglik else None

    for i in range(n_theta):
        for j in range(n_rho):
            rho, theta = R[i, j], T[i, j]
            if theta <= 0 or np.any(1.0 + rho * lam <= 0):
                continue
            H11_ij, H12_ij, H22_ij = hess_rho_theta(rho, theta, lam, z2, n)
            detH[i, j] = H11_ij * H22_ij - H12_ij ** 2
            if show_loglik:
                L[i, j] = loglik_rho_theta(rho, theta, lam, z2, n)

    cond_det = detH >= 0.0
    fig, ax = plt.subplots(figsize=(8, 6))
    if show_loglik and L is not None and np.isfinite(L).any():
        cs = ax.contour(U, V, L, levels=10, colors="lightgray", linewidths=0.8)
        ax.clabel(cs, inline=True, fontsize=7, fmt="ℓ=%.1f")
    if np.any(cond_det):
        ax.contourf(U, V, cond_det.astype(float), levels=[0.5, 1.5],
                    colors=["tab:orange"], alpha=alpha_region, antialiased=True)
    ax.set_xlabel("log10 rho")
    ax.set_ylabel("log10 theta")
    ax.set_title("Region where det(H) ≥ 0")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    diagnostic = {"log_rho": U, "log_theta": V, "detH": detH, "cond_det": cond_det, "loglik": L}
    return fig, ax, diagnostic


# ===================================================================
# Negdef grid overlays with Phi roots
# ===================================================================

def plot_negdef_with_roots(grid_info, roots,
                           title="Region where det(H) ≥ 0 (log10 space)"):
    """Overlay det(H) >= 0 region with Phi-root markers."""
    log_rho = grid_info["log_rho_grid"]
    log_theta = grid_info["log_theta_grid"]
    mask = grid_info["negdef_mask"]
    L = grid_info.get("loglik")
    R_log, T_log = np.meshgrid(log_rho, log_theta, indexing="xy")

    fig, ax = plt.subplots(figsize=(8, 6))
    if L is not None and np.isfinite(L).any():
        cs = ax.contour(R_log, T_log, L, levels=15, colors="gray", linewidths=0.8, alpha=0.7)
        ax.clabel(cs, inline=True, fontsize=8, fmt="ll=%.2f")
    ax.contourf(R_log, T_log, mask.astype(float), levels=[0.5, 1.5], alpha=0.35, cmap="Reds")
    for root in roots:
        ax.scatter(np.log10(root["rho"]), np.log10(root["theta"]),
                   color="tab:blue", marker="x", s=80, label="Phi root")
    if roots:
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys())
    ax.set_xlabel("log10 rho")
    ax.set_ylabel("log10 theta")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig, ax


def plot_negdef_zoom(grid_info, roots, log_rho_window=(-2.5, 0.0), title=None):
    """Zoomed version of plot_negdef_with_roots."""
    title = title or f"det(H) ≥ 0 region (log10 rho in [{log_rho_window[0]}, {log_rho_window[1]}])"
    fig, ax = plot_negdef_with_roots(grid_info, roots, title=title)
    ax.set_xlim(log_rho_window)

    log_rho = grid_info["log_rho_grid"]
    log_theta = grid_info["log_theta_grid"]
    mask = grid_info["negdef_mask"]
    sel = (log_rho >= log_rho_window[0]) & (log_rho <= log_rho_window[1])
    if sel.any():
        theta_rows = np.any(mask[:, sel], axis=1)
        if theta_rows.any():
            ax.set_ylim(log_theta[theta_rows].min(), log_theta[theta_rows].max())
    return fig, ax


# ===================================================================
# 3D Plotly surface plots
# ===================================================================

def plot_loglik_surface_plotly(K, y,
                               rho_min=0.0, rho_max=None, n_rho=120,
                               theta_min=None, theta_max=None, n_theta=120,
                               center="max", yaxis_log=True,
                               colorscale="Viridis"):
    """3D Plotly surface of ell(rho, theta) on linear axes."""
    if go is None:
        raise ImportError("plotly is required for 3D surface plots")

    lam, z2, n = prep_eigs(K, y)
    lam_max = lam.max()
    if rho_max is None:
        rho_max = 3.0 / lam_max if lam_max > 0 else 3.0
    y_var = float(np.var(y))
    if theta_min is None:
        theta_min = max(1e-8, y_var * 1e-3)
    if theta_max is None:
        theta_max = (10.0 * y_var) if y_var > 0 else 10.0

    rho = np.linspace(rho_min, rho_max, n_rho)
    theta = np.linspace(theta_min, theta_max, n_theta)
    R, T = np.meshgrid(rho, theta, indexing="xy")
    L = np.full_like(R, np.nan, dtype=float)
    for i in range(n_theta):
        th = T[i, 0]
        if th <= 0:
            continue
        for j in range(n_rho):
            rh = R[i, j]
            d = 1.0 + rh * lam
            if np.any(d <= 0):
                continue
            L[i, j] = loglik_rho_theta(rh, th, lam, z2, n)

    Lplot = L.copy()
    finite = np.isfinite(Lplot)
    if center is not None and finite.any():
        if center == "max":
            Lplot[finite] -= np.nanmax(Lplot)
        elif center == "median":
            Lplot[finite] -= np.nanmedian(Lplot)
        elif isinstance(center, (int, float)):
            Lplot[finite] -= float(center)

    fig = go.Figure(data=[
        go.Surface(x=R, y=T, z=Lplot, colorscale=colorscale,
                   colorbar=dict(title="ℓ (shifted)" if center else "ℓ"),
                   showscale=True)
    ])
    scene = dict(
        xaxis=dict(title="rho"),
        yaxis=dict(title="theta", type="log" if yaxis_log else "linear"),
        zaxis=dict(title="log-likelihood" + (" (shifted)" if center else "")),
        camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
    )
    fig.update_layout(title="Log-likelihood surface ℓ(ρ, θ)", scene=scene,
                      width=850, height=650, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def plot_loglik_surface_plotly_with_roots(
    K, y, log_rho_bounds, log_theta_bounds,
    n_rho=140, n_theta=140, center="max", roots=None, ll_floor=None,
):
    """3D surface with Phi-root markers in log10 space."""
    if go is None:
        raise ImportError("plotly is required for 3D surface plots")

    lam, z2, n = prep_eigs(K, y)
    log_rho = np.linspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
    log_theta = np.linspace(log_theta_bounds[0], log_theta_bounds[1], n_theta)
    rho = 10.0 ** log_rho
    theta = 10.0 ** log_theta

    R, T = np.meshgrid(rho, theta, indexing="xy")
    L = np.full_like(R, np.nan, dtype=float)
    for i in range(n_theta):
        th = T[i, 0]
        for j in range(n_rho):
            L[i, j] = loglik_rho_theta(R[i, j], th, lam, z2, n)
    if ll_floor is not None:
        L = np.where(np.isfinite(L) & (L >= ll_floor), L, ll_floor)
    offset = np.nanmax(L) if center == "max" else np.nanmin(L)
    Z = L - offset

    fig = go.Figure(data=[
        go.Surface(x=log_rho, y=log_theta, z=Z, colorscale="Viridis", showscale=True)
    ])
    if roots:
        for root in roots:
            z_val = loglik_rho_theta(root["rho"], root["theta"], lam, z2, n)
            if ll_floor is not None:
                z_val = max(z_val, ll_floor)
            z_val -= offset
            fig.add_trace(go.Scatter3d(
                x=[np.log10(root["rho"])], y=[np.log10(root["theta"])], z=[z_val],
                mode="markers", marker=dict(size=6, color="red"), name="Phi root",
            ))
    fig.update_layout(
        scene=dict(xaxis_title="log10 rho", yaxis_title="log10 theta",
                   zaxis_title="log-likelihood (offset)"),
        title="Log-likelihood surface with roots",
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def plot_loglik_rho_theta_surface(
    K, y, log_rho_bounds, log_theta_bounds,
    n_rho=150, n_theta=150, ll_floor=None,
):
    """
    3D surface of ell(rho, theta) with profile curve and Phi roots overlaid.

    Returns (fig, profile_theta, profile_ll).
    """
    if go is None:
        raise ImportError("plotly is required for 3D surface plots")

    lam, z2, n = prep_eigs(K, y)
    log_rho = np.linspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
    log_theta = np.linspace(log_theta_bounds[0], log_theta_bounds[1], n_theta)
    rho = 10.0 ** log_rho
    theta = 10.0 ** log_theta

    L = np.full((n_theta, n_rho), np.nan, dtype=float)
    for i, th in enumerate(theta):
        for j, rh in enumerate(rho):
            L[i, j] = loglik_rho_theta(rh, th, lam, z2, n)
    if ll_floor is not None:
        L = np.where(np.isfinite(L) & (L >= ll_floor), L, ll_floor)
    offset = np.nanmax(L)
    Z = L - offset

    profile_theta = np.array([compute_profile_theta(r, lam, z2, n) for r in rho])
    profile_ll = np.array([
        loglik_rho_theta(r, compute_profile_theta(r, lam, z2, n), lam, z2, n)
        for r in rho
    ]) - offset

    fig = go.Figure()
    fig.add_trace(go.Surface(x=log_rho, y=log_theta, z=Z, colorscale="Viridis",
                             showscale=True, opacity=0.9, name="Log-likelihood"))
    valid = np.isfinite(profile_ll) & np.isfinite(profile_theta) & (profile_theta > 0)
    fig.add_trace(go.Scatter3d(
        x=log_rho[valid], y=np.log10(profile_theta[valid]), z=profile_ll[valid],
        mode="lines", line=dict(color="red", width=6), name="Profile ℓ(ρ)",
    ))

    _, _, roots = find_all_phi_roots(K, y, rho_grid=rho)
    for r in roots:
        z_val = loglik_rho_theta(r["rho"], r["theta"], lam, z2, n) - offset
        fig.add_trace(go.Scatter3d(
            x=[np.log10(r["rho"])], y=[np.log10(r["theta"])], z=[z_val],
            mode="markers", marker=dict(size=8, color="cyan", symbol="x"),
            name="Phi root",
        ))
    fig.update_layout(
        scene=dict(xaxis_title="log₁₀ ρ", yaxis_title="log₁₀ θ",
                   zaxis_title="log-likelihood (offset)"),
        title="Log-likelihood ℓ(ρ,θ) with profile curve ℓ(ρ)",
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig, profile_theta, profile_ll + offset


# ===================================================================
# Profile log-likelihood 2D plots
# ===================================================================

def plot_profile_loglik_curve(K, y, log_rho_bounds=(-6, 6), n_rho=400):
    """
    Two-panel plot: (1) profile ell(rho), (2) profile theta(rho).

    Returns fig, axes, roots.
    """
    lam, z2, n = prep_eigs(K, y)
    log_rho = np.linspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
    rho = 10.0 ** log_rho

    profile_ll = np.array([compute_profile_loglik(r, lam, z2, n) for r in rho])
    profile_theta = np.array([compute_profile_theta(r, lam, z2, n) for r in rho])
    _, _, roots = find_all_phi_roots(K, y, rho_grid=rho)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1 = axes[0]
    ax1.plot(log_rho, profile_ll, "b-", linewidth=2, label="Profile ℓ(ρ)")
    for r in roots:
        ll_at_root = compute_profile_loglik(r["rho"], lam, z2, n)
        ax1.axvline(np.log10(r["rho"]), color="red", linestyle=":", linewidth=1.5)
        ax1.scatter(np.log10(r["rho"]), ll_at_root, color="red", marker="o", s=80, zorder=5,
                    label="Phi root")
    ax1.set_ylabel("Profile log-likelihood ℓ(ρ)")
    ax1.set_title("Profile Log-Likelihood: ℓ(ρ) = ℓ(ρ, θ(ρ))")
    ax1.grid(True, alpha=0.3)
    handles, labels = ax1.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax1.legend(unique.values(), unique.keys())

    ax2 = axes[1]
    ax2.plot(log_rho, np.log10(profile_theta), "g-", linewidth=2, label="θ(ρ)")
    for r in roots:
        ax2.axvline(np.log10(r["rho"]), color="red", linestyle=":", linewidth=1.5)
        ax2.scatter(np.log10(r["rho"]), np.log10(r["theta"]), color="red", marker="o",
                    s=80, zorder=5)
    ax2.set_xlabel("log₁₀ ρ")
    ax2.set_ylabel("log₁₀ θ(ρ)")
    ax2.set_title("Profile θ(ρ) = (1/n) y⊤Hₙ⁻¹y")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    return fig, axes, roots


def plot_profile_derivative(K, y, log_rho_bounds=(-6, 6), n_rho=400):
    """Plot dℓ/dρ vs log10(rho)."""
    lam, z2, n = prep_eigs(K, y)
    log_rho = np.linspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
    rho = 10.0 ** log_rho

    profile_dll = np.array([compute_profile_loglik_derivative(r, lam, z2, n) for r in rho])
    _, _, roots = find_all_phi_roots(K, y, rho_grid=rho)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(log_rho, profile_dll, "m-", linewidth=2, label="dℓ/dρ")
    ax.axhline(0.0, color="k", linestyle="--", linewidth=1.0)
    for r in roots:
        dll_at_root = compute_profile_loglik_derivative(r["rho"], lam, z2, n)
        ax.axvline(np.log10(r["rho"]), color="red", linestyle=":", linewidth=1.5)
        ax.scatter(np.log10(r["rho"]), dll_at_root, color="red", marker="o", s=80, zorder=5,
                   label="Phi root")
    ax.set_xlabel("log₁₀ ρ")
    ax.set_ylabel("dℓ/dρ")
    ax.set_title("Derivative of profile log-likelihood dℓ/dρ")
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys())
    plt.tight_layout()
    return fig, ax, roots


# ===================================================================
# ISE / GCV / profile LL comparison
# ===================================================================

def plot_ise_gcv_loglik(
    X_train, y_train, K_train, X_test, f_test,
    kernel_type="fbm", kernel_params=None,
    log_rho_bounds=(-6, 10), n_rho=500,
):
    """
    Four-panel comparison: ISE, GCV, profile ℓ(ρ), and -ℓ(ρ).

    Returns fig, axes, results dict.
    """
    kernel_params = kernel_params or {}
    lam, Q = np.linalg.eigh(K_train)
    z = Q.T @ y_train
    z2 = z ** 2
    n = len(y_train)

    log_rho = np.linspace(log_rho_bounds[0], log_rho_bounds[1], n_rho)
    rho = 10.0 ** log_rho

    ise_vals = np.array([
        compute_ise(r, X_train, y_train, X_test, f_test, K_train, kernel_type, kernel_params)
        for r in rho
    ])
    gcv_vals = np.array([compute_gcv(r, lam, z2, n) for r in rho])
    loglik_vals = np.array([compute_profile_loglik(r, lam, z2, n) for r in rho])
    _, _, roots = find_all_phi_roots(K_train, y_train, rho_grid=rho)

    valid_ise = np.isfinite(ise_vals)
    valid_gcv = np.isfinite(gcv_vals)
    valid_ll = np.isfinite(loglik_vals)

    rho_ise_opt = rho[valid_ise][np.argmin(ise_vals[valid_ise])] if valid_ise.any() else np.nan
    rho_gcv_opt = rho[valid_gcv][np.argmin(gcv_vals[valid_gcv])] if valid_gcv.any() else np.nan
    rho_ll_opt = rho[valid_ll][np.argmax(loglik_vals[valid_ll])] if valid_ll.any() else np.nan

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

    # ISE
    ax1 = axes[0]
    ax1.plot(log_rho, ise_vals, "b-", linewidth=2, label="ISE")
    ax1.axvline(np.log10(rho_ise_opt), color="blue", linestyle="--", linewidth=1.5, alpha=0.7,
                label=f"ISE min at ρ={rho_ise_opt:.2e}")
    for r in roots:
        ax1.axvline(np.log10(r["rho"]), color="red", linestyle=":", linewidth=1.5)
    ax1.set_ylabel("ISE")
    ax1.set_title("Integrated Squared Error")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    # GCV
    ax2 = axes[1]
    ax2.plot(log_rho, gcv_vals, "g-", linewidth=2, label="GCV")
    ax2.axvline(np.log10(rho_gcv_opt), color="green", linestyle="--", linewidth=1.5, alpha=0.7,
                label=f"GCV min at ρ={rho_gcv_opt:.2e}")
    for r in roots:
        ax2.axvline(np.log10(r["rho"]), color="red", linestyle=":", linewidth=1.5)
    ax2.set_ylabel("GCV")
    ax2.set_title("Generalised Cross-Validation")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    # Profile LL
    ax3 = axes[2]
    ax3.plot(log_rho, loglik_vals, "m-", linewidth=2, label="ℓ(ρ)")
    ax3.axvline(np.log10(rho_ll_opt), color="purple", linestyle="--", linewidth=1.5, alpha=0.7,
                label=f"ℓ max at ρ={rho_ll_opt:.2e}")
    for r in roots:
        ax3.axvline(np.log10(r["rho"]), color="red", linestyle=":", linewidth=1.5, label="Phi root")
        ax3.scatter(np.log10(r["rho"]), compute_profile_loglik(r["rho"], lam, z2, n),
                    color="red", marker="o", s=80, zorder=5)
    ax3.set_ylabel("ℓ(ρ)")
    ax3.set_title("Profile Log-Likelihood")
    ax3.grid(True, alpha=0.3)
    handles, labels = ax3.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax3.legend(unique.values(), unique.keys(), loc="lower right")

    # Negative profile LL
    ax4 = axes[3]
    ax4.plot(log_rho, -loglik_vals, "c-", linewidth=2, label="-ℓ(ρ)")
    ax4.axvline(np.log10(rho_ll_opt), color="darkcyan", linestyle="--", linewidth=1.5, alpha=0.7,
                label=f"-ℓ min at ρ={rho_ll_opt:.2e}")
    for r in roots:
        ax4.axvline(np.log10(r["rho"]), color="red", linestyle=":", linewidth=1.5)
        ax4.scatter(np.log10(r["rho"]), -compute_profile_loglik(r["rho"], lam, z2, n),
                    color="red", marker="o", s=80, zorder=5)
    ax4.set_xlabel("log₁₀ ρ")
    ax4.set_ylabel("-ℓ(ρ)")
    ax4.set_title("Negative Profile Log-Likelihood")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="upper right")

    plt.tight_layout()
    results = {
        "rho_ise_opt": rho_ise_opt,
        "rho_gcv_opt": rho_gcv_opt,
        "rho_ll_opt": rho_ll_opt,
        "roots": roots,
    }
    return fig, axes, results
