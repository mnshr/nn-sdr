"""Visualize distributions and diagnostic structure of SDR benchmark data models.

Generates three multi-panel diagnostic figures and a Markdown distributional summary:
  1. fig1_baseline_M1_M4.png       — Current review-paper baseline models (M1-M4)
  2. fig2_candidates_M5_M7.png     — Top candidate models (M5, M6a, M6b, M7)
  3. fig3_stress_tests_M8_M11.png  — Additional 2025-2026 stress tests (M8-M11)
  4. model_distributions_summary.md

Usage:
    env -u CONDA_PREFIX MPLCONFIGDIR=/tmp/mpl_cache \\
      uv run --offline --python 3.12 --with numpy --with scipy --with matplotlib \\
      python simulations/viz/visualize_data_models.py --n 2000 --p 20 --seed 202612
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, kurtosis, norm, skew, t as student_t

# Colorblind-safe Okabe-Ito inspired palette
BLUE = "#0072B2"
ORANGE = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
GOLD = "#E69F00"
SKY = "#56B4E9"
DARK = "#222222"
GRAY = "#7A7A7A"

ALL_MODELS = [
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6a",
    "M6b",
    "M7",
    "M8",
    "M9",
    "M10",
    "M11",
]


def configure_style() -> None:
    """Apply clean publication-ready matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _draw_multivariate_t(
    rng: np.random.Generator, n: int, cov: np.ndarray, df: float
) -> np.ndarray:
    """Draw n samples from centered multivariate Student-t(df, 0, cov)."""
    p = cov.shape[0]
    g = rng.multivariate_normal(np.zeros(p), cov, size=n)
    chi = rng.chisquare(df, size=n) / df
    return g / np.sqrt(chi[:, None])


def draw_model(name: str, n: int, p: int, rng: np.random.Generator) -> dict[str, Any]:
    """Generate synthetic data and metadata for the requested SDR model."""
    eps = rng.standard_normal(n)

    if name == "M1":
        X = rng.standard_normal((n, p))
        signal = X[:, 0].copy()
        noise_sd = np.ones(n)
        y = signal + eps
        return {
            "name": "M1",
            "title": "M1: Linear Mean",
            "equation": r"$Y = X_1 + \varepsilon$",
            "X": X,
            "y": y,
            "signal": signal,
            "noise_sd": noise_sd,
            "z": {"x1": X[:, 0]},
            "d_lin": 1,
            "d_nl": 1,
            "cov_label": r"$\mathcal{N}(\mathbf{0}, \mathbf{I}_p)$",
            "citation": "Baseline (Li, 1991)",
            "extra": {},
        }

    if name == "M2":
        X = rng.standard_normal((n, p))
        signal = (X[:, 0] ** 2 - 1.0) / np.sqrt(2.0)
        noise_sd = np.ones(n)
        y = signal + eps
        return {
            "name": "M2",
            "title": "M2: Symmetric Quadratic",
            "equation": r"$Y = (X_1^2 - 1)/\sqrt{2} + \varepsilon$",
            "X": X,
            "y": y,
            "signal": signal,
            "noise_sd": noise_sd,
            "z": {"x1": X[:, 0]},
            "d_lin": 1,
            "d_nl": 1,
            "cov_label": r"$\mathcal{N}(\mathbf{0}, \mathbf{I}_p)$",
            "citation": "Baseline (Cook & Weisberg, 1991)",
            "extra": {},
        }

    if name == "M3":
        X = rng.standard_normal((n, p))
        z0 = X[:, 0] * X[:, 1]
        signal = z0.copy()
        noise_sd = np.ones(n)
        y = signal + eps
        return {
            "name": "M3",
            "title": "M3: Interaction",
            "equation": r"$Y = X_1 X_2 + \varepsilon$",
            "X": X,
            "y": y,
            "signal": signal,
            "noise_sd": noise_sd,
            "z": {"z0": z0, "x1": X[:, 0], "x2": X[:, 1]},
            "d_lin": 2,
            "d_nl": 1,
            "cov_label": r"$\mathcal{N}(\mathbf{0}, \mathbf{I}_p)$",
            "citation": "Baseline (Lee et al., 2013)",
            "extra": {},
        }

    if name == "M4":
        X = rng.standard_normal((n, p))
        signal = X[:, 0].copy()
        noise_sd = np.exp((X[:, 1] - 0.5) / 2.0)
        y = signal + noise_sd * eps
        return {
            "name": "M4",
            "title": "M4: Heteroscedastic Variance",
            "equation": r"$Y = X_1 + \exp((X_2 - 0.5)/2)\,\varepsilon$",
            "X": X,
            "y": y,
            "signal": signal,
            "noise_sd": noise_sd,
            "z": {"x1": X[:, 0], "x2": X[:, 1]},
            "d_lin": 2,
            "d_nl": 2,
            "cov_label": r"$\mathcal{N}(\mathbf{0}, \mathbf{I}_p)$",
            "citation": "Baseline (CMS=1, CS=2)",
            "extra": {},
        }

    if name == "M5":
        X = rng.normal(loc=0.2, scale=np.sqrt(0.5), size=(n, p))
        z1 = np.sin((X[:, 0] + X[:, 1]) * np.pi / 10.0) + X[:, 0] ** 2
        z2 = 2.0 * (np.sin((X[:, 2] + X[:, 3]) * np.pi / 10.0) ** 2) + X[:, 2] ** 2
        y = z1 + z2 * eps
        return {
            "name": "M5",
            "title": "M5: BENN Model D-IV",
            "equation": r"$Y = Z_1 + Z_2\,\varepsilon$ (NL mean & var)",
            "X": X,
            "y": y,
            "signal": z1,
            "noise_sd": np.abs(z2),
            "z": {"z1": z1, "z2": z2},
            "d_lin": 4,
            "d_nl": 2,
            "cov_label": r"$\mathcal{N}(0.2, 0.5\,\mathbf{I}_p)$",
            "citation": "Tang & Li (2024/2026)",
            "extra": {},
        }

    if name == "M6a":
        X = rng.poisson(lam=1.0, size=(n, p)).astype(np.float64) - 1.0
        z0 = ((X[:, 0] + X[:, 1]) ** 2) * np.log(X[:, 0] ** 2 + X[:, 1] ** 2 + 0.001)
        noise_sd = np.full(n, 0.5)
        y = z0 + 0.5 * eps
        return {
            "name": "M6a",
            "title": "M6a: GMDD/BENN Model C (Poisson X)",
            "equation": r"$Y = (X_1+X_2)^2\log(X_1^2+X_2^2+10^{-3}) + 0.5\varepsilon$",
            "X": X,
            "y": y,
            "signal": z0,
            "noise_sd": noise_sd,
            "z": {"z0": z0, "x1": X[:, 0], "x2": X[:, 1]},
            "d_lin": 2,
            "d_nl": 1,
            "cov_label": r"$\mathrm{Poisson}(1) - 1$",
            "citation": "Chen et al. (2024); Tang & Li (2024)",
            "extra": {},
        }

    if name == "M6b":
        cov = 0.6 * np.eye(p) + 0.4 * np.ones((p, p))
        X = _draw_multivariate_t(rng, n, cov, df=4.0)
        z0 = X[:, 0] / (1.0 + (1.0 + X[:, 1]) ** 2) + (1.0 + X[:, 1]) ** 2
        noise_sd = np.full(n, 0.5)
        y = z0 + 0.5 * eps
        return {
            "name": "M6b",
            "title": "M6b: GMDD/BENN Model A (Corr. t4 X)",
            "equation": r"$Y = X_1/(1+(1+X_2)^2) + (1+X_2)^2 + 0.5\varepsilon$",
            "X": X,
            "y": y,
            "signal": z0,
            "noise_sd": noise_sd,
            "z": {"z0": z0, "x1": X[:, 0], "x2": X[:, 1]},
            "d_lin": 2,
            "d_nl": 1,
            "cov_label": r"$t_4(\mathbf{0}, 0.6\mathbf{I}_p + 0.4\mathbf{1}\mathbf{1}^\top)$",
            "citation": "Chen et al. (2024); Tang & Li (2024)",
            "extra": {},
        }

    if name == "M7":
        X = rng.normal(loc=0.2, scale=np.sqrt(0.5), size=(n, p))
        z0 = 2.0 * (np.sin((X[:, 2] + X[:, 3]) * np.pi / 10.0) ** 2) + X[:, 2] ** 2
        signal = np.zeros(n)
        y = z0 * eps
        return {
            "name": "M7",
            "title": "M7: BENN Model E-IV (Pure Variance)",
            "equation": r"$Y = [2\sin^2((X_3+X_4)\pi/10) + X_3^2]\,\varepsilon$",
            "X": X,
            "y": y,
            "signal": signal,
            "noise_sd": np.abs(z0),
            "z": {"z0": z0},
            "d_lin": 2,
            "d_nl": 1,
            "cov_label": r"$\mathcal{N}(0.2, 0.5\,\mathbf{I}_p)$",
            "citation": "Tang & Li (2024/2026)",
            "extra": {},
        }

    if name == "M8":
        X = rng.uniform(0.0, 2.0, size=(n, p))
        sd3 = np.std(X[:, :3], axis=1, ddof=1)
        z0 = X[:, 0] + sd3
        e1 = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=n)
        e2 = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=n)
        y = z0 + e1 + e2
        noise_sd = np.full(n, np.sqrt(2.0))
        return {
            "name": "M8",
            "title": "M8: Belted Engression (Std)",
            "equation": r"$Y = X_1 + \mathrm{sd}(X_1,X_2,X_3) + \varepsilon_1 + \varepsilon_2$",
            "X": X,
            "y": y,
            "signal": z0,
            "noise_sd": noise_sd,
            "z": {"z0": z0, "x1": X[:, 0], "x2": X[:, 1], "sd3": sd3},
            "d_lin": 3,
            "d_nl": 1,
            "cov_label": r"$\mathrm{Unif}([0, 2]^p)$",
            "citation": "Tan, Li, & Xue (2026)",
            "extra": {},
        }

    if name == "M9":
        X = rng.standard_normal((n, p))
        b3 = np.zeros(p)
        b3[0], b3[1] = 1.0, 0.5
        b4 = np.zeros(p)
        b4[0], b4[2] = -1.0, 0.5
        idx3 = X @ b3
        idx4 = X @ b4
        comp = rng.binomial(1, 0.7, size=n)  # 0 w.p. 0.3, 1 w.p. 0.7
        y = np.where(comp == 0, idx3 + eps, idx4 + eps)
        signal = 0.3 * idx3 + 0.7 * idx4
        return {
            "name": "M9",
            "title": "M9: FlowSDR Model III (Mixture)",
            "equation": r"$Y|X \sim 0.3\mathcal{N}(\beta_3^\top X, 1) + 0.7\mathcal{N}(\beta_4^\top X, 1)$",
            "X": X,
            "y": y,
            "signal": signal,
            "noise_sd": None,
            "z": {"idx3": idx3, "idx4": idx4},
            "d_lin": 2,
            "d_nl": 2,
            "cov_label": r"$\mathcal{N}(\mathbf{0}, \mathbf{I}_p)$",
            "citation": "Dong et al. (2026)",
            "extra": {"comp": comp},
        }

    if name == "M10":
        X = rng.standard_normal((n, p))
        w = (X[:, 0] + X[:, 1]) / np.sqrt(2.0)
        y_t3 = rng.standard_t(df=3.0, size=n) / np.sqrt(3.0)
        y = np.where(w > 0.0, eps, y_t3)
        return {
            "name": "M10",
            "title": "M10: FlowSDR Model IV (Pure Tail-Shift)",
            "equation": r"$Y|X \sim \mathcal{N}(0,1)\mathbf{1}_{W>0} + (t_3/\sqrt{3})\mathbf{1}_{W\leq 0}$",
            "X": X,
            "y": y,
            "signal": np.zeros(n),
            "noise_sd": np.ones(n),
            "z": {"w": w},
            "d_lin": 1,
            "d_nl": 1,
            "cov_label": r"$\mathcal{N}(\mathbf{0}, \mathbf{I}_p)$",
            "citation": "Dong et al. (2026)",
            "extra": {},
        }

    if name == "M11":
        idx = np.arange(p)
        cov = 0.5 ** np.abs(idx[:, None] - idx[None, :])
        X = _draw_multivariate_t(rng, n, cov, df=4.0)
        eps_t4 = rng.standard_t(df=4.0, size=n)
        z0 = np.sin((X[:, 0] ** 2 + X[:, 1] ** 2) * np.pi / 10.0) + X[:, 0] ** 2
        h = z0 + eps_t4
        is_outlier = rng.binomial(1, 0.1, size=n).astype(bool)
        y = np.where(is_outlier, 10.0 * h, h)
        return {
            "name": "M11",
            "title": "M11: DPSVM Model B (10% Outliers)",
            "equation": r"$H = \sin((X_1^2+X_2^2)\pi/10)+X_1^2+t_4;\ Y = 10H$ w.p. $0.1$",
            "X": X,
            "y": y,
            "signal": z0,
            "noise_sd": None,
            "z": {"z0": z0, "x1": X[:, 0], "x2": X[:, 1]},
            "d_lin": 2,
            "d_nl": 1,
            "cov_label": r"$t_4(\mathbf{0}, \mathbf{S}_p),\ S_{ij}=0.5^{|i-j|}$",
            "citation": "Chen, Liu, & Qiu (2025)",
            "extra": {"is_outlier": is_outlier},
        }

    raise ValueError(f"Unknown model name: {name}")


def safe_kde(vals: np.ndarray, grid: np.ndarray, q_clip: tuple[float, float] = (0.5, 99.5)) -> np.ndarray | None:
    """Compute a guarded 1D Gaussian KDE immune to NaN/Inf or heavy-tail collapse."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return None
    lo, hi = np.percentile(v, q_clip)
    v_fit = v[(v >= lo) & (v <= hi)]
    if len(v_fit) < 10 or np.std(v_fit) < 1e-8:
        return None
    try:
        kde = gaussian_kde(v_fit)
        scale = len(v_fit) / len(v)
        return kde(grid) * scale
    except Exception:
        return None


def binned_summary(
    x: np.ndarray,
    y: np.ndarray,
    n_bins: int = 12,
    use_quantiles: bool = True,
    min_count: int = 10,
) -> dict[str, np.ndarray]:
    """Compute binned mean, median, SD, Q10, and Q90 of y across bins of x."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    if use_quantiles:
        edges = np.unique(np.quantile(xv, np.linspace(0.02, 0.98, n_bins + 1)))
    else:
        edges = np.linspace(xv.min(), xv.max(), n_bins + 1)

    centers, means, medians, sds, q10s, q90s = [], [], [], [], [], []
    for i in range(len(edges) - 1):
        if i == len(edges) - 2:
            m = (xv >= edges[i]) & (xv <= edges[i + 1])
        else:
            m = (xv >= edges[i]) & (xv < edges[i + 1])
        if np.sum(m) < min_count:
            continue
        centers.append(np.median(xv[m]))
        means.append(np.mean(yv[m]))
        medians.append(np.median(yv[m]))
        sds.append(np.std(yv[m], ddof=1))
        q10s.append(np.quantile(yv[m], 0.10))
        q90s.append(np.quantile(yv[m], 0.90))

    return {
        "x": np.array(centers),
        "mean": np.array(means),
        "median": np.array(medians),
        "sd": np.array(sds),
        "q10": np.array(q10s),
        "q90": np.array(q90s),
    }


def sir_slice_means(x1: np.ndarray, y: np.ndarray, n_slices: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute E[X1 | Y in slice h] and standard errors over H quantile slices."""
    order = np.argsort(y, kind="mergesort")
    slices = np.array_split(order, n_slices)
    y_mid, x_mean, x_se = [], [], []
    for idx in slices:
        if len(idx) == 0:
            continue
        y_mid.append(np.mean(y[idx]))
        x_mean.append(np.mean(x1[idx]))
        x_se.append(np.std(x1[idx], ddof=1) / np.sqrt(len(idx)))
    return np.array(y_mid), np.array(x_mean), np.array(x_se)


def _compute_stats(y: np.ndarray, signal: np.ndarray | None) -> dict[str, float]:
    v = y[np.isfinite(y)]
    stats = {
        "mean": float(np.mean(v)),
        "sd": float(np.std(v, ddof=1)),
        "median": float(np.median(v)),
        "iqr": float(np.quantile(v, 0.75) - np.quantile(v, 0.25)),
        "skew": float(skew(v)),
        "kurt": float(kurtosis(v, fisher=True)),
        "q01": float(np.quantile(v, 0.01)),
        "q99": float(np.quantile(v, 0.99)),
        "snr": float("nan"),
    }
    if signal is not None:
        s = signal[np.isfinite(y) & np.isfinite(signal)]
        r = y[np.isfinite(y) & np.isfinite(signal)] - s
        vr = np.var(r, ddof=1)
        if vr > 1e-12:
            stats["snr"] = float(np.var(s, ddof=1) / vr)
    return stats


def _add_stats_box(ax: plt.Axes, stats: dict[str, float], note: str | None = None, loc: str = "upper right") -> None:
    lines = [
        f"mean={stats['mean']:.2f}, SD={stats['sd']:.2f}",
        f"skew={stats['skew']:.2f}, kurt={stats['kurt']:.2f}",
    ]
    if np.isfinite(stats["snr"]):
        lines.append(f"emp SNR={stats['snr']:.2f}")
    if note:
        lines.append(note)
    txt = "\n".join(lines)
    x_pos = 0.97 if "right" in loc else 0.03
    ha = "right" if "right" in loc else "left"
    ax.text(
        x_pos,
        0.96,
        txt,
        transform=ax.transAxes,
        ha=ha,
        va="top",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CCCCCC"},
    )


def plot_marginal_y(
    ax: plt.Axes,
    y: np.ndarray,
    title: str,
    signal: np.ndarray | None = None,
    q_range: tuple[float, float] | None = None,
    overlay_normal: bool = True,
    log_y: bool = False,
) -> None:
    """Plot marginal Y histogram, guarded KDE, optional Gaussian overlay, and stats box."""
    stats = _compute_stats(y, signal)
    v = y[np.isfinite(y)]
    note = None
    if q_range is not None:
        lo, hi = np.percentile(v, q_range)
        v_plot = v[(v >= lo) & (v <= hi)]
        pct_kept = 100.0 * len(v_plot) / len(v)
        if pct_kept < 99.9:
            note = f"shown: Q{q_range[0]:g}-Q{q_range[1]:g} ({pct_kept:.1f}%)"
    else:
        lo, hi = float(v.min()), float(v.max())
        v_plot = v

    ax.hist(
        v_plot,
        bins=42,
        range=(lo, hi),
        density=True,
        color=SKY,
        alpha=0.55,
        edgecolor="white",
        linewidth=0.4,
        label="Empirical hist.",
    )
    grid = np.linspace(lo, hi, 300)
    if not log_y:
        kde_vals = safe_kde(v, grid, q_clip=q_range if q_range else (0.2, 99.8))
        if kde_vals is not None:
            ax.plot(grid, kde_vals, color=BLUE, lw=1.8, label="KDE")
        if overlay_normal:
            mu_p, sd_p = np.mean(v_plot), max(np.std(v_plot, ddof=1), 1e-6)
            ax.plot(grid, norm.pdf(grid, mu_p, sd_p), color=ORANGE, ls="--", lw=1.3, label="Matched Normal")
    else:
        ax.set_yscale("log")
        kde_vals = safe_kde(v, grid, q_clip=q_range if q_range else (0.0, 100.0))
        if kde_vals is not None:
            ax.plot(grid, np.maximum(kde_vals, 1e-6), color=BLUE, lw=1.8, label="KDE")
        ax.set_ylim(bottom=1e-4)

    ax.set_title(title)
    ax.set_xlabel(r"$Y$")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left", frameon=True, framealpha=0.85)
    _add_stats_box(ax, stats, note=note, loc="upper right")


def _clip_bounds(arr: np.ndarray, q_lo: float = 1.0, q_hi: float = 99.0) -> tuple[float, float]:
    v = arr[np.isfinite(arr)]
    return float(np.percentile(v, q_lo)), float(np.percentile(v, q_hi))


def build_fig1(models: dict[str, dict[str, Any]], out_path: str, dpi: int) -> None:
    """fig1_baseline_M1_M4.png: 4 x 3 diagnostic figure for baseline models M1-M4."""
    fig, axes = plt.subplots(4, 3, figsize=(15.0, 14.0), constrained_layout=True)
    fig.suptitle(
        "Figure 1: Baseline Review-Paper Data Models (M1–M4) — X ~ N(0, I_p), SNR = 1, Bayes MSE* = 1.0",
        fontsize=13,
        fontweight="bold",
    )

    # Row 0: M1
    d = models["M1"]
    x1, y = d["z"]["x1"], d["y"]
    ax = axes[0, 0]
    ax.scatter(x1, y, s=9, alpha=0.28, color=BLUE, edgecolors="none")
    bs = binned_summary(x1, y)
    ax.plot(bs["x"], bs["mean"], color=ORANGE, lw=2.0, label="Binned mean")
    ax.fill_between(bs["x"], bs["mean"] - bs["sd"], bs["mean"] + bs["sd"], color=ORANGE, alpha=0.18, label="±1 SD")
    ax.set_title(f"{d['title']}: {d['equation']}")
    ax.set_xlabel(r"$X_1$")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    ym, xm, xse = sir_slice_means(x1, y, n_slices=10)
    ax.errorbar(ym, xm, yerr=1.96 * xse, fmt="o-", color=TEAL, lw=1.8, capsize=3, label="SIR slice mean ±1.96 SE")
    ax.axhline(0.0, color=GRAY, ls=":", lw=1.0)
    ax.set_title("M1 Inverse Regression (SIR Slices)")
    ax.set_xlabel(r"Slice mean of $Y$ ($H=10$)")
    ax.set_ylabel(r"$\widehat{\mathbb{E}}[X_1 \mid Y \in H_h]$")
    ax.legend(loc="upper left")
    plot_marginal_y(axes[0, 2], y, "M1 Marginal Y Distribution", signal=d["signal"])

    # Row 1: M2
    d = models["M2"]
    x1, y = d["z"]["x1"], d["y"]
    ax = axes[1, 0]
    ax.scatter(x1, y, s=9, alpha=0.28, color=BLUE, edgecolors="none")
    bs = binned_summary(x1, y)
    ax.plot(bs["x"], bs["mean"], color=ORANGE, lw=2.0, label="Binned mean")
    ax.fill_between(bs["x"], bs["mean"] - bs["sd"], bs["mean"] + bs["sd"], color=ORANGE, alpha=0.18, label="±1 SD")
    ax.set_title(f"{d['title']}: {d['equation']}")
    ax.set_xlabel(r"$X_1$")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper center")

    ax = axes[1, 1]
    ym, xm, xse = sir_slice_means(x1, y, n_slices=10)
    ax.errorbar(ym, xm, yerr=1.96 * xse, fmt="o-", color=ORANGE, lw=1.8, capsize=3, label="SIR slice mean ±1.96 SE")
    ax.axhline(0.0, color=GRAY, ls=":", lw=1.0)
    ax.set_ylim(-0.6, 0.6)
    ax.set_title("M2 Inverse Regression (SIR Blind to Symmetry)")
    ax.set_xlabel(r"Slice mean of $Y$ ($H=10$)")
    ax.set_ylabel(r"$\widehat{\mathbb{E}}[X_1 \mid Y \in H_h]$")
    ax.legend(loc="upper left")
    plot_marginal_y(axes[1, 2], y, "M2 Marginal Y Distribution", signal=d["signal"])

    # Row 2: M3
    d = models["M3"]
    z0, x1, x2, y = d["z"]["z0"], d["z"]["x1"], d["z"]["x2"], d["y"]
    ax = axes[2, 0]
    ax.scatter(z0, y, s=9, alpha=0.28, color=BLUE, edgecolors="none")
    bs = binned_summary(z0, y)
    ax.plot(bs["x"], bs["mean"], color=ORANGE, lw=2.0, label="Binned mean")
    ax.fill_between(bs["x"], bs["mean"] - bs["sd"], bs["mean"] + bs["sd"], color=ORANGE, alpha=0.18, label="±1 SD")
    ax.set_title(f"{d['title']}: {d['equation']}")
    ax.set_xlabel(r"$Z_0 = X_1 X_2$ ($d_{\mathrm{nl}}=1$)")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper left")

    ax = axes[2, 1]
    vmin, vmax = _clip_bounds(y, 2, 98)
    sc = ax.scatter(x1, x2, c=np.clip(y, vmin, vmax), cmap="coolwarm", s=10, alpha=0.65, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(r"$Y$ (clipped Q02–Q98)", fontsize=8)
    ax.set_title(r"M3 Saddle Geometry ($d_{\mathrm{lin}}=2$)")
    ax.set_xlabel(r"$X_1$")
    ax.set_ylabel(r"$X_2$")
    plot_marginal_y(axes[2, 2], y, "M3 Marginal Y Distribution", signal=d["signal"])

    # Row 3: M4
    d = models["M4"]
    x1, x2, y = d["z"]["x1"], d["z"]["x2"], d["y"]
    ax = axes[3, 0]
    vmin, vmax = _clip_bounds(x2, 2, 98)
    sc = ax.scatter(x1, y, c=np.clip(x2, vmin, vmax), cmap="viridis", s=10, alpha=0.55, edgecolors="none")
    bs = binned_summary(x1, y)
    ax.plot(bs["x"], bs["mean"], color=ORANGE, lw=2.0, label="Binned mean")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(r"$X_2$ (scale index)", fontsize=8)
    ax.set_title(f"{d['title']}: {d['equation']}")
    ax.set_xlabel(r"$X_1$ (CMS mean index)")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper left")

    ax = axes[3, 1]
    abs_res = np.abs(y - x1)
    ax.scatter(x2, abs_res, s=9, alpha=0.25, color=TEAL, edgecolors="none")
    x_grid = np.linspace(np.percentile(x2, 1), np.percentile(x2, 99), 200)
    sd_true = np.exp((x_grid - 0.5) / 2.0)
    ax.plot(x_grid, sd_true, color=DARK, lw=1.9, ls="-", label=r"True SD $\exp((X_2-0.5)/2)$")
    bs_sd = binned_summary(x2, y - x1)
    ax.plot(bs_sd["x"], bs_sd["sd"], "o--", color=ORANGE, lw=1.6, ms=4, label="Binned empirical SD")
    ax.set_ylim(0, np.percentile(abs_res, 99) * 1.1)
    ax.set_title(r"M4 Variance Signal: $|Y - X_1|$ vs $X_2$")
    ax.set_xlabel(r"$X_2$ (CS-only direction)")
    ax.set_ylabel(r"$|Y - X_1|$ / SD")
    ax.legend(loc="upper left")
    plot_marginal_y(axes[3, 2], y, "M4 Marginal Y Distribution", signal=d["signal"])

    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def build_fig2(models: dict[str, dict[str, Any]], out_path: str, dpi: int) -> None:
    """fig2_candidates_M5_M7.png: 4 x 3 diagnostic figure for M5, M6a, M6b, and M7."""
    fig, axes = plt.subplots(4, 3, figsize=(15.0, 14.0), constrained_layout=True)
    fig.suptitle(
        "Figure 2: Top Candidate Nonlinear SDR Data Models (M5–M7) — Non-Gaussian X & Nonlinear Heteroscedasticity",
        fontsize=13,
        fontweight="bold",
    )

    # Row 0: M5 (BENN D-IV)
    d = models["M5"]
    z1, z2, y = d["z"]["z1"], d["z"]["z2"], d["y"]
    ax = axes[0, 0]
    y_lo, y_hi = _clip_bounds(y, 1, 99)
    z2_lo, z2_hi = _clip_bounds(z2, 1, 99)
    m = (y >= y_lo) & (y <= y_hi)
    sc = ax.scatter(z1[m], y[m], c=np.clip(z2[m], z2_lo, z2_hi), cmap="plasma", s=10, alpha=0.55, edgecolors="none")
    bs = binned_summary(z1, y)
    ax.plot(bs["x"], bs["median"], color=DARK, lw=2.0, label="Binned median")
    ax.fill_between(bs["x"], bs["q10"], bs["q90"], color=SKY, alpha=0.22, label="Q10–Q90")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(r"$Z_2$ (clipped Q01–Q99)", fontsize=8)
    ax.set_title(f"{d['title']}: {d['equation']}")
    ax.set_xlabel(r"$Z_1$ (nonlinear mean)")
    ax.set_ylabel(r"$Y$ (shown Q01–Q99)")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    abs_res = np.abs(y - z1)
    r_hi = np.percentile(abs_res, 99)
    z2_grid = np.linspace(0.0, np.percentile(z2, 99), 200)
    ax.scatter(z2, abs_res, s=9, alpha=0.24, color=TEAL, edgecolors="none")
    ax.plot(z2_grid, np.sqrt(2.0 / np.pi) * z2_grid, color=DARK, lw=1.9, label=r"$\sqrt{2/\pi}\,Z_2$ (true $\mathbb{E}|r|$)")
    bs_r = binned_summary(z2, y - z1)
    ax.plot(bs_r["x"], bs_r["sd"], "o--", color=ORANGE, lw=1.6, ms=4, label="Binned empirical SD")
    ax.set_xlim(left=-0.05, right=np.percentile(z2, 99) * 1.05)
    ax.set_ylim(0.0, r_hi * 1.1)
    ax.set_title(r"M5 Scale Signal: $|Y - Z_1|$ vs $Z_2$")
    ax.set_xlabel(r"$Z_2$ (nonlinear SD)")
    ax.set_ylabel(r"$|Y - Z_1|$ / SD")
    ax.legend(loc="upper left")
    plot_marginal_y(axes[0, 2], y, "M5 Marginal Y (Q01–Q99)", signal=d["signal"], q_range=(1, 99))

    # Row 1: M6a (GMDD/BENN Model C, Poisson X)
    d = models["M6a"]
    z0, x1, x2, y = d["z"]["z0"], d["z"]["x1"], d["z"]["x2"], d["y"]
    rng_jit = np.random.default_rng(123)
    ax = axes[1, 0]
    y_lo, y_hi = _clip_bounds(y, 0.5, 99.5)
    z_lo, z_hi = _clip_bounds(z0, 0.5, 99.5)
    m = (y >= y_lo) & (y <= y_hi) & (z0 >= z_lo) & (z0 <= z_hi)
    ax.scatter(z0[m], y[m], s=10, alpha=0.30, color=BLUE, edgecolors="none")
    bs = binned_summary(z0[m], y[m])
    ax.plot(bs["x"], bs["median"], color=ORANGE, lw=2.0, label="Binned median")
    ax.fill_between(bs["x"], bs["q10"], bs["q90"], color=ORANGE, alpha=0.18, label="Q10–Q90")
    ax.set_title(f"{d['title']} (Q00.5–Q99.5)")
    ax.set_xlabel(r"$Z_0 = (X_1+X_2)^2\log(X_1^2+X_2^2+10^{-3})$")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper left")

    ax = axes[1, 1]
    jx = x1 + rng_jit.uniform(-0.08, 0.08, size=len(x1))
    jy = x2 + rng_jit.uniform(-0.08, 0.08, size=len(x2))
    vmin, vmax = _clip_bounds(y, 2, 98)
    sc = ax.scatter(jx, jy, c=np.clip(y, vmin, vmax), cmap="viridis", s=12, alpha=0.55, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(r"$Y$ (clipped Q02–Q98)", fontsize=8)
    ax.set_title("M6a Discrete Skewed Poisson Lattice (jitter=0.08)")
    ax.set_xlabel(r"$X_1 = \mathrm{Pois}(1) - 1$")
    ax.set_ylabel(r"$X_2 = \mathrm{Pois}(1) - 1$")
    plot_marginal_y(axes[1, 2], y, "M6a Marginal Y (Q01–Q99)", signal=d["signal"], q_range=(1, 99))

    # Row 2: M6b (GMDD/BENN Model A, Correlated t4 X)
    d = models["M6b"]
    z0, x1, x2, y = d["z"]["z0"], d["z"]["x1"], d["z"]["x2"], d["y"]
    ax = axes[2, 0]
    y_lo, y_hi = _clip_bounds(y, 1, 99)
    z_lo, z_hi = _clip_bounds(z0, 1, 99)
    m = (y >= y_lo) & (y <= y_hi) & (z0 >= z_lo) & (z0 <= z_hi)
    ax.scatter(z0[m], y[m], s=10, alpha=0.30, color=BLUE, edgecolors="none")
    bs = binned_summary(z0[m], y[m])
    ax.plot(bs["x"], bs["median"], color=ORANGE, lw=2.0, label="Binned median")
    ax.fill_between(bs["x"], bs["q10"], bs["q90"], color=ORANGE, alpha=0.18, label="Q10–Q90")
    ax.set_title(f"{d['title']} (Q01–Q99)")
    ax.set_xlabel(r"$Z_0 = X_1/(1+(1+X_2)^2) + (1+X_2)^2$")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper left")

    ax = axes[2, 1]
    x1_lo, x1_hi = _clip_bounds(x1, 1, 99)
    x2_lo, x2_hi = _clip_bounds(x2, 1, 99)
    mc = (x1 >= x1_lo) & (x1 <= x1_hi) & (x2 >= x2_lo) & (x2 <= x2_hi)
    vmin, vmax = _clip_bounds(y, 2, 98)
    sc = ax.scatter(x1[mc], x2[mc], c=np.clip(y[mc], vmin, vmax), cmap="viridis", s=10, alpha=0.60, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(r"$Y$ (clipped Q02–Q98)", fontsize=8)
    ax.set_title(r"M6b Correlated Heavy-Tailed $t_4$ Covariates (Q01–Q99)")
    ax.set_xlabel(r"$X_1$")
    ax.set_ylabel(r"$X_2$")
    plot_marginal_y(axes[2, 2], y, "M6b Marginal Y (Q01–Q99)", signal=d["signal"], q_range=(1, 99))

    # Row 3: M7 (BENN E-IV, Pure Nonlinear Variance)
    d = models["M7"]
    z0, y = d["z"]["z0"], d["y"]
    ax = axes[3, 0]
    y_lo, y_hi = _clip_bounds(y, 1, 99)
    z_lo, z_hi = _clip_bounds(z0, 0, 99)
    m = (y >= y_lo) & (y <= y_hi) & (z0 <= z_hi)
    ax.scatter(z0[m], y[m], s=9, alpha=0.28, color=BLUE, edgecolors="none")
    bs = binned_summary(z0, y)
    ax.plot(bs["x"], bs["mean"], color=ORANGE, lw=2.0, label="Binned mean (≈0)")
    ax.fill_between(bs["x"], bs["q10"], bs["q90"], color=ORANGE, alpha=0.18, label="Q10–Q90 fan-out")
    ax.set_title(f"{d['title']}: Zero Mean")
    ax.set_xlabel(r"$Z_0 = 2\sin^2((X_3+X_4)\pi/10) + X_3^2$")
    ax.set_ylabel(r"$Y$ (shown Q01–Q99)")
    ax.legend(loc="upper left")

    ax = axes[3, 1]
    abs_y = np.abs(y)
    ax.scatter(z0[z0 <= z_hi], abs_y[z0 <= z_hi], s=9, alpha=0.24, color=TEAL, edgecolors="none")
    z_grid = np.linspace(0.0, z_hi, 200)
    ax.plot(z_grid, np.sqrt(2.0 / np.pi) * z_grid, color=DARK, lw=1.9, label=r"$\sqrt{2/\pi}\,Z_0$ (true $\mathbb{E}|Y|$)")
    ax.plot(bs["x"], bs["sd"], "o--", color=ORANGE, lw=1.6, ms=4, label="Binned empirical SD")
    ax.set_ylim(0.0, np.percentile(abs_y, 99) * 1.1)
    ax.set_title(r"M7 Pure Scale Signal: $|Y|$ vs $Z_0$")
    ax.set_xlabel(r"$Z_0$")
    ax.set_ylabel(r"$|Y|$ / SD")
    ax.legend(loc="upper left")
    plot_marginal_y(axes[3, 2], y, "M7 Marginal Y (Q01–Q99)", signal=d["signal"], q_range=(1, 99))

    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def build_fig3(models: dict[str, dict[str, Any]], out_path: str, dpi: int) -> None:
    """fig3_stress_tests_M8_M11.png: 4 x 3 diagnostic figure for M8-M11."""
    fig, axes = plt.subplots(4, 3, figsize=(15.0, 14.0), constrained_layout=True)
    fig.suptitle(
        "Figure 3: Optional 2025–2026 Stress-Test Data Models (M8–M11) — Non-Additive, Multimodal, Tail-Shift & Outliers",
        fontsize=12.8,
        fontweight="bold",
    )

    # Row 0: M8 (Belted Engression Std)
    d = models["M8"]
    z0, x1, x2, sd3, y = d["z"]["z0"], d["z"]["x1"], d["z"]["x2"], d["z"]["sd3"], d["y"]
    ax = axes[0, 0]
    ax.scatter(z0, y, s=9, alpha=0.28, color=BLUE, edgecolors="none")
    bs = binned_summary(z0, y)
    ax.plot(bs["x"], bs["mean"], color=ORANGE, lw=2.0, label="Binned mean")
    ax.fill_between(bs["x"], bs["mean"] - bs["sd"], bs["mean"] + bs["sd"], color=ORANGE, alpha=0.18, label="±1 SD")
    ax.set_title(f"{d['title']}: {d['equation']}")
    ax.set_xlabel(r"$Z_0 = X_1 + \mathrm{sd}(X_1, X_2, X_3)$ ($d_{\mathrm{nl}}=1$)")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    sc = ax.scatter(x1, x2, c=sd3, cmap="magma", s=10, alpha=0.65, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(r"$\mathrm{sd}(X_1, X_2, X_3)$", fontsize=8)
    ax.set_title(r"M8 Non-Polynomial Feature on $[0, 2]^2$ ($d_{\mathrm{lin}}=3$)")
    ax.set_xlabel(r"$X_1$")
    ax.set_ylabel(r"$X_2$")
    plot_marginal_y(axes[0, 2], y, "M8 Marginal Y Distribution", signal=d["signal"])

    # Row 1: M9 (FlowSDR Model III Mixture)
    d = models["M9"]
    idx3, idx4, comp, y = d["z"]["idx3"], d["z"]["idx4"], d["extra"]["comp"], d["y"]
    ax = axes[1, 0]
    m0 = comp == 0
    m1 = comp == 1
    ax.scatter(idx3[m0], y[m0], s=11, alpha=0.45, color=ORANGE, edgecolors="none", label=r"Comp. 0 (p=0.3): $\beta_3^\top X$")
    ax.scatter(idx3[m1], y[m1], s=9, alpha=0.28, color=BLUE, edgecolors="none", label=r"Comp. 1 (p=0.7): $\beta_4^\top X$")
    ax.set_title(f"{d['title']}: Two-Component Mixture")
    ax.set_xlabel(r"$\beta_3^\top X = X_1 + 0.5 X_2$")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper left")

    ax = axes[1, 1]
    sep_hi = (idx3 - idx4) > 2.5
    sep_lo = (idx3 - idx4) < -2.5
    grid = np.linspace(-7.0, 7.0, 300)
    k_hi = safe_kde(y[sep_hi], grid, q_clip=(0.0, 100.0))
    k_lo = safe_kde(y[sep_lo], grid, q_clip=(0.0, 100.0))
    if k_hi is not None:
        ax.plot(grid, k_hi, color=ORANGE, lw=2.0, label=rf"$\beta_3^\top X - \beta_4^\top X > 2.5$ (n={sep_hi.sum()})")
        ax.fill_between(grid, 0, k_hi, color=ORANGE, alpha=0.15)
    if k_lo is not None:
        ax.plot(grid, k_lo, color=BLUE, lw=2.0, label=rf"$\beta_3^\top X - \beta_4^\top X < -2.5$ (n={sep_lo.sum()})")
        ax.fill_between(grid, 0, k_lo, color=BLUE, alpha=0.15)
    ax.set_title("M9 Bimodal Conditional Density Slices")
    ax.set_xlabel(r"$Y$")
    ax.set_ylabel("Conditional Density")
    ax.legend(loc="upper right")
    plot_marginal_y(axes[1, 2], y, "M9 Marginal Y Distribution", signal=d["signal"])

    # Row 2: M10 (FlowSDR Model IV Pure Tail-Shift)
    d = models["M10"]
    w, y = d["z"]["w"], d["y"]
    ax = axes[2, 0]
    y_clip = np.clip(y, -6.0, 6.0)
    ax.scatter(w, y_clip, s=9, alpha=0.28, color=np.where(w > 0, BLUE, ORANGE), edgecolors="none")
    bs = binned_summary(w, y, n_bins=10)
    ax.plot(bs["x"], bs["mean"], color=DARK, lw=2.0, label="Binned mean (≈0)")
    ax.plot(bs["x"], bs["mean"] + bs["sd"], color=TEAL, ls="--", lw=1.5, label="±1 SD (≈1)")
    ax.plot(bs["x"], bs["mean"] - bs["sd"], color=TEAL, ls="--", lw=1.5)
    ax.axvline(0.0, color=PURPLE, ls=":", lw=1.8, label=r"Regime split $W=0$")
    ax.set_ylim(-6.4, 6.4)
    ax.set_title(f"{d['title']}: Mean=0, Var=1")
    ax.set_xlabel(r"$W = (X_1 + X_2)/\sqrt{2}$")
    ax.set_ylabel(r"$Y$ (clipped to $[-6, 6]$)")
    ax.legend(loc="upper left", fontsize=7.0)

    ax = axes[2, 1]
    grid = np.linspace(-6.0, 6.0, 350)
    pdf_norm = norm.pdf(grid, 0.0, 1.0)
    pdf_t3 = student_t.pdf(grid * np.sqrt(3.0), df=3.0) * np.sqrt(3.0)
    ax.plot(grid, pdf_norm, color=BLUE, lw=2.0, label=r"True $W>0$: $\mathcal{N}(0, 1)$")
    ax.plot(grid, pdf_t3, color=ORANGE, lw=2.0, label=r"True $W\leq 0$: $t_3/\sqrt{3}$")
    k_pos = safe_kde(y[w > 0], grid, q_clip=(0.5, 99.5))
    k_neg = safe_kde(y[w <= 0], grid, q_clip=(0.5, 99.5))
    if k_pos is not None:
        ax.plot(grid, np.maximum(k_pos, 1e-5), color=BLUE, ls="--", lw=1.2, alpha=0.85, label="Emp. KDE (W>0)")
    if k_neg is not None:
        ax.plot(grid, np.maximum(k_neg, 1e-5), color=ORANGE, ls="--", lw=1.2, alpha=0.85, label="Emp. KDE (W≤0)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.2)
    ax.set_title("M10 Conditional Log-Density (Heavy Tail Regime)")
    ax.set_xlabel(r"$Y$")
    ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper right", fontsize=7.1)
    plot_marginal_y(axes[2, 2], y, "M10 Marginal Y (log density, Q00.5–Q99.5)", signal=d["signal"], q_range=(0.5, 99.5), overlay_normal=False, log_y=True)

    # Row 3: M11 (DPSVM Model B, 10% Outliers)
    d = models["M11"]
    z0, is_out, y = d["z"]["z0"], d["extra"]["is_outlier"], d["y"]
    ax = axes[3, 0]
    z_hi = np.percentile(z0, 99)
    mz = z0 <= z_hi
    ax.scatter(z0[mz & ~is_out], y[mz & ~is_out], s=10, alpha=0.35, color=BLUE, edgecolors="none", label="Inliers (90%)")
    ax.scatter(z0[mz & is_out], y[mz & is_out], s=18, alpha=0.75, color=ORANGE, marker="x", lw=1.0, label="10× Outliers (10%)")
    ax.set_yscale("symlog", linthresh=5.0)
    ax.set_title(f"{d['title']}: Symlog Scale")
    ax.set_xlabel(r"$Z_0 = \sin((X_1^2+X_2^2)\pi/10) + X_1^2$ (≤Q99)")
    ax.set_ylabel(r"$Y$ (symlog)")
    ax.legend(loc="upper left")

    ax = axes[3, 1]
    y_q05, y_q95 = _clip_bounds(y, 5, 95)
    z_q95 = np.percentile(z0, 95)
    m_zoom = (z0 <= z_q95) & (y >= y_q05) & (y <= y_q95)
    ax.scatter(z0[m_zoom & ~is_out], y[m_zoom & ~is_out], s=10, alpha=0.35, color=BLUE, edgecolors="none", label="Inliers")
    ax.scatter(z0[m_zoom & is_out], y[m_zoom & is_out], s=16, alpha=0.75, color=ORANGE, marker="x", lw=1.0, label="Outliers in Q05–Q95")
    z_line = np.linspace(0.0, z_q95, 100)
    ax.plot(z_line, z_line, color=DARK, ls="-", lw=1.6, label=r"$Y = Z_0$ (true curve)")
    ax.set_title("M11 Zoomed Core (Y: Q05–Q95, Z0: ≤Q95)")
    ax.set_xlabel(r"$Z_0$")
    ax.set_ylabel(r"$Y$")
    ax.legend(loc="upper left")

    ax = axes[3, 2]
    stats = _compute_stats(y, d["signal"])
    v_in = y[~is_out]
    v_out = y[is_out]
    lo, hi = _clip_bounds(y, 1, 99)
    bins = np.linspace(lo, hi, 44)
    ax.hist(np.clip(v_in, lo, hi), bins=bins, color=BLUE, alpha=0.58, edgecolor="white", lw=0.4, label=f"Inliers (n={(~is_out).sum()})")
    ax.hist(np.clip(v_out, lo, hi), bins=bins, color=ORANGE, alpha=0.72, edgecolor="white", lw=0.4, label=f"Outliers (n={is_out.sum()})")
    ax.set_yscale("log")
    ax.set_title("M11 Marginal Y: Inliers vs Outliers (Q01–Q99)")
    ax.set_xlabel(r"$Y$ (clipped Q01–Q99)")
    ax.set_ylabel("Count (log scale)")
    ax.legend(loc="upper left")
    _add_stats_box(ax, stats, note="extreme heavy tail", loc="upper right")

    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def write_summary_md(models: dict[str, dict[str, Any]], out_path: str, n: int, p: int, seed: int) -> None:
    """Write Markdown table summarizing empirical distributions of all 12 models."""
    lines = [
        "# SDR Data Models — Empirical Distributional Summary",
        "",
        f"- **Sample size ($n$)**: `{n}`",
        f"- **Ambient dimension ($p$)**: `{p}`",
        f"- **Seed**: `{seed}`",
        "- **Figures**: `fig1_baseline_M1_M4.png`, `fig2_candidates_M5_M7.png`, `fig3_stress_tests_M8_M11.png`",
        "",
        "| Model | Covariates | $d_{\\mathrm{lin}}$ | $d_{\\mathrm{nl}}$ | Mean | SD | Median | IQR | Skew | Ex. Kurt | Q01 | Q99 | Emp. SNR | Source |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for name in ALL_MODELS:
        d = models[name]
        st = _compute_stats(d["y"], d["signal"])
        snr_str = f"{st['snr']:.2f}" if np.isfinite(st["snr"]) else "—"
        lines.append(
            f"| **{d['title']}** | {d['cov_label']} | {d['d_lin']} | {d['d_nl']} "
            f"| {st['mean']:.2f} | {st['sd']:.2f} | {st['median']:.2f} | {st['iqr']:.2f} "
            f"| {st['skew']:.2f} | {st['kurt']:.2f} | {st['q01']:.2f} | {st['q99']:.2f} "
            f"| {snr_str} | {d['citation']} |"
        )
    lines.extend(
        [
            "",
            "### Notes",
            "- **Emp. SNR** is computed as $\\widehat{\\mathrm{Var}}(\\mathbb{E}[Y\\mid X]) / \\widehat{\\mathrm{Var}}(Y - \\mathbb{E}[Y\\mid X])$; for **M9** (mixture) the marginal conditional mean is shown, and for **M11** (10% `10x` outliers + $t_4$ noise) the sample noise variance is dominated by extreme outliers.",
            "- Display quantiles (`Q01–Q99` or `Q00.5–Q99.5`) are applied only for plot readability on heavy-tailed models (**M5–M7**, **M10–M11**); all summary statistics above are computed on the full unclipped draws.",
            "- **M1–M4** are calibrated to $\\mathrm{SNR}=1$ and Bayes risk $\\mathrm{MSE}^*=1.0$ under $\\mathbf{X}\\sim\\mathcal{N}_p(\\mathbf{0},\\mathbf{I}_p)$, matching `simulations/run_review_benchmark.py`.",
            "",
        ]
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize SDR baseline and candidate data models (M1-M11).")
    parser.add_argument("--n", type=int, default=2000, help="Sample size drawn per model.")
    parser.add_argument("--p", type=int, default=20, help="Ambient predictor dimension.")
    parser.add_argument("--seed", type=int, default=202612, help="Deterministic RNG seed.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), "results", "model_visualizations"),
        help="Output directory for generated PNGs and Markdown summary.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="PNG resolution (dots per inch).")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    configure_style()

    models: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(ALL_MODELS):
        rng = np.random.default_rng(args.seed + 1000 * idx)
        models[name] = draw_model(name, args.n, args.p, rng)

    fig1_path = os.path.join(args.out_dir, "fig1_baseline_M1_M4.png")
    fig2_path = os.path.join(args.out_dir, "fig2_candidates_M5_M7.png")
    fig3_path = os.path.join(args.out_dir, "fig3_stress_tests_M8_M11.png")
    md_path = os.path.join(args.out_dir, "model_distributions_summary.md")

    build_fig1(models, fig1_path, args.dpi)
    build_fig2(models, fig2_path, args.dpi)
    build_fig3(models, fig3_path, args.dpi)
    write_summary_md(models, md_path, args.n, args.p, args.seed)

    print(f"Saved outputs to {args.out_dir}:")
    for path in (fig1_path, fig2_path, fig3_path, md_path):
        print(f"  - {os.path.basename(path)} ({os.path.getsize(path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
