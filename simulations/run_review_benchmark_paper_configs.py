"""Review-Paper Simulation Benchmark with Original-Paper Neural SDR Configurations.

Compares 3 classical SDR methods (SIR, SAVE, MAVE) and 5 neural network SDR
configurations (DDR, DRNN, BENN, BENN_KER, GMDD) using the exact hyperparameters
reported in each neural method's original paper and official upstream codebase.

Key updates vs. simulations/run_review_benchmark.py (left untouched):
  - Neural SDR methods use exact original-paper configurations (see PAPER_CONFIGS).
  - Distance correlation (dCor) is dropped from evaluation per Dec 18, 2026 meeting;
    conditional KPC(Y, X | Z) is retained as the primary nonlinear sufficiency metric.
  - Supports baseline models M1-M4 (default) plus nonlinear candidates M5, M6a, M6b.

Usage examples:
    # 1-replicate smoke test (M1-M4, n=500)
    env -u CONDA_PREFIX uv run --offline --python 3.12 \\
      --with numpy --with scipy --with pandas --with scikit-learn --with torch --with dcor --with matplotlib --with seaborn \\
      python simulations/run_review_benchmark_paper_configs.py \\
      --reps 1 --n-list 500 --models M1 M2 M3 M4 \\
      --out-dir results/review_benchmark_paper_configs_smoke

    # 5-replicate pilot (M1-M4 + M5, M6a, M6b; n in {500, 2000})
    env -u CONDA_PREFIX uv run --offline --python 3.12 \\
      --with numpy --with scipy --with pandas --with scikit-learn --with torch --with dcor --with matplotlib --with seaborn \\
      python simulations/run_review_benchmark_paper_configs.py \\
      --reps 5 --n-list 500 2000 --models M1 M2 M3 M4 M5 M6a M6b
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils.validation import check_array, check_X_y
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DDR_DIR = os.path.join(REPO_ROOT, "methods", "DDR")
DRNN_DIR = os.path.join(REPO_ROOT, "methods", "DRNN")
BENN_APP_DIR = os.path.join(REPO_ROOT, "methods", "BENN", "application-1")

for _d in (DDR_DIR, DRNN_DIR, BENN_APP_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import model_reg as ddr_mod  # noqa: E402
from NSDR import NSDR as UpstreamNSDR  # noqa: E402
from utils import DRNN as UpstreamDRNN  # noqa: E402


DEFAULT_MODELS = ["M1", "M2", "M3", "M4"]
SUPPORTED_MODELS = ["M1", "M2", "M3", "M4", "M5", "M6a", "M6b"]
ALL_METHODS = ["SIR", "SAVE", "MAVE", "DDR", "DRNN", "BENN", "BENN_KER", "GMDD"]
LINEAR_METHODS = {"SIR", "SAVE", "MAVE", "DRNN"}

PAPER_CONFIGS: dict[str, dict[str, str]] = {
    "DDR": {
        "reference": "Huang et al. (2024), IEEE TIT",
        "source": "methods/DDR/demo_reg_toys.py & model_reg.py",
        "architecture": "G: p->32->16->8->d, D: d->16->8->1 (LeakyReLU 0.2)",
        "optimization": "Adam(lr=1e-3, wd=1e-4), batch_size=64, n_epochs=300",
        "key_hyperparams": "zlr=3.0 (ep<150), 2.0 (150<=ep<225), 1.0 (ep>=225)",
    },
    "DRNN": {
        "reference": "Xu & Yu (2024), arXiv:2412.19033",
        "source": "methods/DRNN/demo.ipynb & utils.py",
        "architecture": "Linear(p->d, no bias) -> 64 -> 32 -> 1 (ReLU)",
        "optimization": "Adam(lr=0.1, wd=0), StepLR(step_size=200, gamma=0.9), bs=64",
        "key_hyperparams": "gamma=0.0, n_iter=1000 (d<=2) / 2000 (d>=3), max_try=5",
    },
    "BENN": {
        "reference": "Tang & Li (2024/2026), JASA (BENN-2 poly)",
        "source": "methods/BENN/simulation-model-D-IV/implementation/benn-model4-poly.py",
        "architecture": "Belt: l1=2, r1=50 -> d; Ensemble: l2=2, r2=50 -> m=2 (ReLU)",
        "optimization": "Full-batch Adam(lr=1e-3, wd=0), epochs=100 (100 updates)",
        "key_hyperparams": "m=2 standardized polynomial terms [Y, Y^2/2!]",
    },
    "BENN_KER": {
        "reference": "Tang & Li (2024/2026), JASA (BENN-1000 kernel)",
        "source": "methods/BENN/simulation-model-D-IV/implementation/benn-all-ens-m-ker.py",
        "architecture": "Belt: l1=2, r1=50 -> d; Ensemble: l2=1, r2=2000 -> m=1000 (ReLU)",
        "optimization": "Full-batch Adam(lr=1e-3, wd=0), epochs=150 (150 updates)",
        "key_hyperparams": "m=1000 Gaussian kernels, y*~Unif(mu+/-2sd), bw=sd",
    },
    "GMDD": {
        "reference": "Chen, Jiao, Qiu, & Yu (2024), Ann. Stat. (GMDDNet-S)",
        "source": "methods/BENN/simulation-model-D-IV/implementation/my_gmdd_correct.py",
        "architecture": "generate_default_net(p) w/ Xavier uniform init (ReLU)",
        "optimization": "Adam(lr=1e-3), batch_size=100, iter_num=100",
        "key_hyperparams": "method='seq', y_mode=0 (Euclidean), adaptive_cv=False, early_stop=False",
    },
}


class CompatNSDR(UpstreamNSDR):
    """Compatibility subclass of BENN/NSDR supporting scikit-learn >= 1.6."""

    def _validate_data(self, X, y="no_validation", reset=True, **kwargs):
        kwargs.pop("allow_nd", None)
        if isinstance(y, str) and y == "no_validation":
            X_out = check_array(X, **kwargs)
            if reset:
                self.n_features_in_ = X_out.shape[1]
            return X_out
        X_out, y_out = check_X_y(X, y, **kwargs)
        if reset:
            self.n_features_in_ = X_out.shape[1]
        return X_out, y_out


def set_all_seeds(seed: int) -> None:
    """Fix NumPy and PyTorch seeds deterministically for replication reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Data Generation (M1-M4 calibrated SNR=1 baselines + M5, M6a, M6b candidates)
# ---------------------------------------------------------------------------

def _draw_multivariate_t(rng: np.random.Generator, n: int, cov: np.ndarray, df: float) -> np.ndarray:
    """Draw n samples from centered multivariate Student-t(df, 0, cov)."""
    p = cov.shape[0]
    g = rng.multivariate_normal(np.zeros(p), cov, size=n)
    chi = rng.chisquare(df, size=n) / df
    return g / np.sqrt(chi[:, None])


def _draw_model_xy(rng: np.random.Generator, model_name: str, n: int, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = rng.standard_normal(n)
    if model_name == "M1":
        X = rng.standard_normal((n, p))
        y = X[:, 0] + eps
        z_true = X[:, [0]]
    elif model_name == "M2":
        X = rng.standard_normal((n, p))
        y = (X[:, 0] ** 2 - 1.0) / np.sqrt(2.0) + eps
        z_true = X[:, [0]]
    elif model_name == "M3":
        X = rng.standard_normal((n, p))
        y = X[:, 0] * X[:, 1] + eps
        z_true = (X[:, 0] * X[:, 1])[:, None]
    elif model_name == "M4":
        # f(x2) = exp((x2 - 0.5)/2) => E[f^2(x2)] = E[exp(x2 - 0.5)] = 1 (SNR = 1)
        X = rng.standard_normal((n, p))
        f_x2 = np.exp((X[:, 1] - 0.5) / 2.0)
        y = X[:, 0] + f_x2 * eps
        z_true = X[:, :2]
    elif model_name == "M5":
        # BENN Model D-IV (Tang & Li, 2024/2026)
        X = rng.normal(loc=0.2, scale=np.sqrt(0.5), size=(n, p))
        z1 = np.sin((X[:, 0] + X[:, 1]) * np.pi / 10.0) + X[:, 0] ** 2
        z2 = 2.0 * (np.sin((X[:, 2] + X[:, 3]) * np.pi / 10.0) ** 2) + X[:, 2] ** 2
        y = z1 + z2 * eps
        z_true = np.column_stack([z1, z2])
    elif model_name == "M6a":
        # GMDDNet / BENN Model C with shifted Poisson covariates (Chen et al., 2024; Tang & Li, 2024)
        X = rng.poisson(lam=1.0, size=(n, p)).astype(np.float64) - 1.0
        z0 = ((X[:, 0] + X[:, 1]) ** 2) * np.log(X[:, 0] ** 2 + X[:, 1] ** 2 + 0.001)
        y = z0 + 0.5 * eps
        z_true = z0[:, None]
    elif model_name == "M6b":
        # GMDDNet / BENN Model A with correlated t_4 covariates (Chen et al., 2024; Tang & Li, 2024)
        cov = 0.6 * np.eye(p) + 0.4 * np.ones((p, p))
        X = _draw_multivariate_t(rng, n, cov, df=4.0)
        z0 = X[:, 0] / (1.0 + (1.0 + X[:, 1]) ** 2) + (1.0 + X[:, 1]) ** 2
        y = z0 + 0.5 * eps
        z_true = z0[:, None]
    else:
        raise ValueError(f"Unknown model: {model_name}. Supported: {SUPPORTED_MODELS}")
    return X.astype(np.float64), y.reshape(-1, 1).astype(np.float64), z_true.astype(np.float64)


def generate_dataset(model_name: str, n_train: int, n_test: int, p: int, seed: int) -> dict:
    """Generate deterministic train/test split and ground-truth subspace specification."""
    rng = np.random.default_rng(seed)
    X_tr, y_tr, z_true_tr = _draw_model_xy(rng, model_name, n_train, p)
    X_te, y_te, z_true_te = _draw_model_xy(rng, model_name, n_test, p)

    if model_name in ("M1", "M2"):
        d_lin, d_nl = 1, 1
    elif model_name in ("M3", "M6a", "M6b"):
        d_lin, d_nl = 2, 1
    elif model_name == "M4":
        d_lin, d_nl = 2, 2
    elif model_name == "M5":
        d_lin, d_nl = 4, 2
    else:
        raise ValueError(f"Unknown model: {model_name}")

    B0 = np.zeros((p, d_lin), dtype=np.float64)
    for j in range(d_lin):
        B0[j, j] = 1.0

    return {
        "X_tr": X_tr,
        "y_tr": y_tr,
        "z_true_tr": z_true_tr,
        "X_te": X_te,
        "y_te": y_te,
        "z_true_te": z_true_te,
        "B0": B0,
        "d_lin": d_lin,
        "d_nl": d_nl,
    }


# ---------------------------------------------------------------------------
# Classical SDR Methods (SIR, SAVE, rMAVE — identical to run_review_benchmark.py)
# ---------------------------------------------------------------------------

def _inv_sqrt_cov(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whiten predictors to Z = (X - mu) @ Sigma^{-1/2} so Cov(Z) ≈ I_p (Li, 1991).

    Note: Uses *all* p eigenvalues/eigenvectors of Cov(Xc) strictly to invert the
    matrix square root (not top-d PCA dimensionality reduction).
    """
    mean = X.mean(axis=0)
    Xc = X - mean
    # Small ridge keeps Sigma well-conditioned if predictors are nearly collinear.
    cov = np.cov(Xc, rowvar=False) + 1e-6 * np.eye(X.shape[1])
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Floor eigenvalues so 1/sqrt(lambda) cannot blow up on near-zero modes.
    eigvals = np.maximum(eigvals, 1e-8)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return mean, Xc @ inv_sqrt, inv_sqrt


def _quantile_slices(y: np.ndarray, n_slices: int = 10) -> list[np.ndarray]:
    """Partition indices into H equal-count quantile slices of Y (Li, 1991).

    Approximates conditional moments given Y without choosing a kernel bandwidth.
    """
    order = np.argsort(y.ravel(), kind="mergesort")
    return np.array_split(order, min(n_slices, len(order)))


def fit_sir(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliced Inverse Regression (Li, 1991; Cook, 1998).

    Estimates the central subspace S_{Y|X} via the covariance of the inverse
    regression curve: M_SIR = sum_h (n_h / n) * z_bar_h z_bar_h^T ≈ Cov(E[Z | Y]).
    """
    n, p = X_tr.shape
    # Step 1: Center and whiten predictors so E[Z] = 0 and Cov(Z) ≈ I_p.
    _, Z, inv_sqrt = _inv_sqrt_cov(X_tr)

    # Step 2: Slice Z by quantiles of Y and accumulate weighted slice-mean outer products.
    M = np.zeros((p, p), dtype=np.float64)
    for idx in _quantile_slices(y_tr, 10):
        if len(idx) == 0:
            continue
        z_bar = Z[idx].mean(axis=0, keepdims=True)
        M += (len(idx) / n) * (z_bar.T @ z_bar)

    # Step 3: Eigendecompose M; eigenvalues only rank directions across Y-slices,
    # while the top-d *eigenvectors* V_d are the directions kept in whitened Z-space.
    eigvals, eigvecs = np.linalg.eigh(M)
    top_v = eigvecs[:, np.argsort(eigvals)[::-1][:d]]

    # Step 4: Map Z-space directions back to X-scale (Z @ V_d = Xc @ Sigma^{-1/2} @ V_d),
    # then QR-orthonormalize so B_hat has orthonormal columns spanning the same subspace.
    B_hat, _ = np.linalg.qr(inv_sqrt @ top_v)
    return B_hat, X_tr @ B_hat, X_te @ B_hat


def fit_save(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliced Average Variance Estimation (Cook & Weisberg, 1991; Cook, 1998).

    Uses second-order inverse moments M_SAVE = E[(I_p - Cov(Z | Y))^2] to detect
    symmetric signals (e.g., M2) where first-order SIR vanishes (E[Z | Y] = 0).
    Requires both the Linearity Condition and Constant Variance Condition.
    """
    n, p = X_tr.shape
    # Step 1: Center and whiten predictors so E[Z] = 0 and Cov(Z) ≈ I_p.
    _, Z, inv_sqrt = _inv_sqrt_cov(X_tr)

    # Step 2: Within each Y-slice, measure how much Cov(Z | Y in S_h) departs from I_p.
    # Squaring (I_p - Cov_h) prevents positive and negative departures from canceling.
    M = np.zeros((p, p), dtype=np.float64)
    I_p = np.eye(p)
    for idx in _quantile_slices(y_tr, 10):
        # Need at least 3 points for a stable sample covariance estimate in each slice.
        if len(idx) < 3:
            continue
        cov_h = np.cov(Z[idx], rowvar=False, ddof=1)
        diff = I_p - cov_h
        M += (len(idx) / n) * (diff @ diff)

    # Step 3: Rank directions by eigenvalues and keep the top-d eigenvectors in Z-space.
    eigvals, eigvecs = np.linalg.eigh(M)
    top_v = eigvecs[:, np.argsort(eigvals)[::-1][:d]]

    # Step 4: Transform Z-space directions back to X-scale and QR-orthonormalize the basis.
    B_hat, _ = np.linalg.qr(inv_sqrt @ top_v)
    return B_hat, X_tr @ B_hat, X_te @ B_hat


def _opg_gradient_matrix(
    X_std: np.ndarray,
    y_vec: np.ndarray,
    anchor_idx: np.ndarray,
    B_curr: np.ndarray | None,
    bw: float,
) -> np.ndarray:
    """Outer Product of Gradients (OPG) kernel matrix for OPG / rMAVE (Xia et al., 2002).

    Fits a local linear model around each anchor point x_j and collects the slopes
    b_hat_j ≈ ∇E[Y | X = x_j]. Because gradients of g(B^T X) lie in span(B), the
    averaged outer product G = (1/m) sum_j b_hat_j b_hat_j^T spans the central mean
    subspace without requiring elliptical predictors.
    """
    n, p = X_std.shape
    m = len(anchor_idx)
    if B_curr is None:
        # OPG initialization: compute Gaussian kernel weights in full p-dim X-space
        # using an adaptive k-NN bandwidth so every anchor has sufficient local support.
        anchors = X_std[anchor_idx]
        sq_dist = np.sum((anchors[:, None, :] - X_std[None, :, :]) ** 2, axis=2)
        k_nn = min(n - 1, max(45, 3 * p))
        kth = np.partition(sq_dist, k_nn, axis=1)[:, k_nn : k_nn + 1]
        h2 = np.maximum(kth, 1e-6)
        weights = np.exp(-sq_dist / (2.0 * h2))
    else:
        # rMAVE refinement: recompute Gaussian kernel weights in the *projected* d-dim
        # subspace U = X_std @ B_curr to mitigate the high-dimensional curse of smoothing.
        U = X_std @ B_curr
        U_anc = U[anchor_idx]
        sq_dist = np.sum((U_anc[:, None, :] - U[None, :, :]) ** 2, axis=2)
        weights = np.exp(-sq_dist / (2.0 * bw * bw))

    # Row-normalize kernel weights so each anchor's weighted regression sums to 1.
    weights /= weights.sum(axis=1, keepdims=True) + 1e-12

    # Batched local linear weighted least squares: Y_i ≈ a_j + b_j^T (X_i - X_j).
    diffs = X_std[None, :, :] - X_std[anchor_idx][:, None, :]
    ones = np.ones((m, n, 1), dtype=np.float64)
    D = np.concatenate([ones, diffs], axis=2)
    Dw = D * weights[:, :, None]
    # Small ridge term stabilizes (D^T W D) when local neighborhoods are sparse or collinear.
    XtWX = np.einsum("mni,mnj->mij", Dw, D) + 1e-4 * np.eye(p + 1)[None, :, :]
    XtWy = np.einsum("mni,n->mi", Dw, y_vec)
    # Drop column 0 (the local intercept a_j) to retain only the gradient vectors b_hat_j.
    coef = np.linalg.solve(XtWX, XtWy[:, :, None])[:, 1:, 0]
    # Outer product of gradients: G = (1/m) sum_j b_hat_j b_hat_j^T.
    return (coef.T @ coef) / m


def fit_mave(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refined MAVE (rMAVE; Xia et al., 2002) for the central mean subspace S_{E[Y|X]}.

    Initializes with full-dimensional OPG, then alternates kernel smoothing inside
    the projected d-dim subspace with eigendecomposition of the gradient outer product.
    """
    n, p = X_tr.shape
    # Standardize covariates so Euclidean distances treat all coordinates equally.
    scaler = StandardScaler().fit(X_tr)
    X_std = scaler.transform(X_tr)
    y_vec = y_tr.ravel()

    # Subsample up to 250 anchor points to keep batched (m x n x p) smoothing tractable.
    rng = np.random.default_rng(seed + 777)
    m_anchors = min(n, 250)
    anchor_idx = rng.choice(n, size=m_anchors, replace=False)

    # Step 1: OPG initialization (kernel weights in full p-dim space).
    G0 = _opg_gradient_matrix(X_std, y_vec, anchor_idx, B_curr=None, bw=1.0)
    eigvals, eigvecs = np.linalg.eigh(G0)
    B_curr = eigvecs[:, np.argsort(eigvals)[::-1][:d]]

    # Step 2: 8 rMAVE refinement iterations with a gradually shrinking d-dim
    # Silverman-style bandwidth h ~ n^{-1/(d+4)}.
    bw_base = max(0.35, 1.4 * (n ** (-1.0 / (d + 4.0))))
    for it in range(8):
        bw = max(bw_base * (0.95 ** it), 0.25)
        G = _opg_gradient_matrix(X_std, y_vec, anchor_idx, B_curr=B_curr, bw=bw)
        ev, evec = np.linalg.eigh(G)
        B_curr = evec[:, np.argsort(ev)[::-1][:d]]

    # Step 3: Rescale directions back from standardized X_std to original X units,
    # then QR-orthonormalize so columns form an orthonormal basis for span(B_hat).
    B_hat, _ = np.linalg.qr(B_curr / (scaler.scale_[:, None] + 1e-12))
    return B_hat, X_tr @ B_hat, X_te @ B_hat


# ---------------------------------------------------------------------------
# Neural Network SDR Methods — Exact Original-Paper Configurations
# ---------------------------------------------------------------------------

def fit_ddr(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int
) -> tuple[None, np.ndarray, np.ndarray]:
    """Deep Dimension Reduction (Huang et al., 2024; methods/DDR/demo_reg_toys.py).

    Trains a nonlinear encoder G: R^p -> R^d jointly with a discriminator D: R^d -> R.
    Inside ddr_mod.train, each mini-batch performs:
      1) Discriminator update: distinguish latent w = G(X) from Uniform[0, 1]^d noise.
      2) Latent gradient step: w_target = w + zlr * grad_w(-D(w)), pushing w toward
         mutually independent uniform coordinates.
      3) Generator update: minimize MSE(w_target, G(X)) - dCor(G(X), Y), balancing
         disentanglement (independence) against predictive sufficiency for Y.
    Returns B_hat=None because the learned representation G(X) is nonlinear.
    """
    set_all_seeds(seed)
    device = torch.device("cpu")
    args = SimpleNamespace(latent_dim=d)
    tr_ds = TensorDataset(torch.from_numpy(X_tr.astype(np.float32)), torch.from_numpy(y_tr.astype(np.float32)))
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True, drop_last=False)

    # Original architectures: G: p->32->16->8->d, D: d->16->8->1 (LeakyReLU 0.2).
    d_net = ddr_mod.Discriminator(ndim=d).to(device)
    g_net = ddr_mod.Generator(xdim=X_tr.shape[1], ndim=d).to(device)
    opt_g = torch.optim.Adam(g_net.parameters(), weight_decay=1e-4)
    opt_d = torch.optim.Adam(d_net.parameters(), weight_decay=1e-4)

    # Stepwise-decaying latent gradient-flow step size (zlr) from the reference script.
    n_epochs = 300
    for epoch in range(1, n_epochs + 1):
        if epoch < 150:
            zlr = 3.0
        elif epoch < 225:
            zlr = 2.0
        else:
            zlr = 1.0
        ddr_mod.train(args, epoch, g_net, d_net, tr_loader, opt_g, opt_d, zlr, device)

    # Extract the nonlinear latent representation (first element of Generator's output tuple).
    g_net.eval()
    with torch.no_grad():
        Z_tr = g_net(torch.from_numpy(X_tr.astype(np.float32)).to(device))[0].cpu().numpy()
        Z_te = g_net(torch.from_numpy(X_te.astype(np.float32)).to(device))[0].cpu().numpy()
    return None, Z_tr.astype(np.float64), Z_te.astype(np.float64)


def fit_drnn(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dimension Reduction Neural Network (Xu & Yu, 2024; methods/DRNN/demo.ipynb).

    Models a linear SDR bottleneck inside an end-to-end regression network:
    X -> Linear(p -> d, bias=False) -> MLP(d -> 64 -> 32 -> 1, ReLU) -> Y_hat.
    Trained with MSE loss (gamma=0.0 disables row-wise group-lasso sparsity penalty)
    across max_try=5 random restarts, keeping the restart with lowest final loss.
    """
    set_all_seeds(seed)
    n_iter = 1000 if d <= 2 else 2000
    model = UpstreamDRNN(
        k=d,
        gamma=0.0,
        lr=0.1,
        n_iter=n_iter,
        n_hidden=64,
        step_size=200,
        eps=0.0,
        device="cpu",
    )
    model.run(X_tr.astype(np.float32), y_tr.astype(np.float32), max_try=5)
    # Extract the learned linear weight matrix (p x d) and QR-orthonormalize its span.
    B_raw = model.beta.numpy().astype(np.float64)
    B_hat, _ = np.linalg.qr(B_raw)
    return B_hat, X_tr @ B_hat, X_te @ B_hat


class BENNNet(nn.Module):
    """Belted and Ensembled Neural Network (Tang & Li, 2024/2026).

    Two-stage bottleneck architecture:
      - dim_red_layer_stack ("belt"): maps X in R^p -> low-dim representation Z = f(X) in R^d.
      - ens_reg_layer_stack ("ensemble"): maps Z -> m transformed response targets [g_1(Y), ..., g_m(Y)].
    Forcing all m regression tasks to share the d-dim belt encourages Z to retain
    all information needed for the conditional distribution F_{Y|X} (Yin & Li, 2011).
    """

    def __init__(self, p_in: int, m_out: int, d_belt: int, l1: int, l2: int, r1: int, r2: int):
        super().__init__()
        # Dimension-reduction stack (l1 hidden ReLU layers of width r1 -> d_belt bottleneck).
        dr_layers: list[nn.Module] = [nn.Linear(p_in, r1), nn.ReLU()]
        for _ in range(1, l1):
            dr_layers.extend([nn.Linear(r1, r1), nn.ReLU()])
        dr_layers.append(nn.Linear(r1, d_belt))
        self.dim_red_layer_stack = nn.Sequential(*dr_layers)

        # Ensemble regression stack (l2 hidden ReLU layers of width r2 -> m_out targets).
        ens_layers: list[nn.Module] = [nn.Linear(d_belt, r2), nn.ReLU()]
        for _ in range(1, l2):
            ens_layers.extend([nn.Linear(r2, r2), nn.ReLU()])
        ens_layers.append(nn.Linear(r2, m_out))
        self.ens_reg_layer_stack = nn.Sequential(*ens_layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.dim_red_layer_stack(x)
        out = self.ens_reg_layer_stack(z)
        return out, z


def fit_benn_poly(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int
) -> tuple[None, np.ndarray, np.ndarray]:
    """Polynomial BENN-2 (Tang & Li, 2024/2026; benn-model4-poly.py).

    Trains BENNNet to simultaneously predict m=2 standardized polynomial moments of Y:
    [Y, Y^2 / 2!]. Predicting both first and second moments forces the belt Z = f(X)
    to preserve conditional mean and conditional variance (symmetric) signals.
    Returns B_hat=None because the belt mapping f(X) is nonlinear.
    """
    set_all_seeds(seed)
    # Build standardized polynomial ensemble targets: [z(Y), z(Y^2 / 2)].
    m_poly = 2
    y_mean, y_std = y_tr.mean(), y_tr.std() + 1e-8
    y_norm = (y_tr - y_mean) / y_std
    y2 = (y_tr ** 2) / 2.0
    y2_norm = (y2 - y2.mean()) / (y2.std() + 1e-8)
    Y_poly = np.concatenate([y_norm, y2_norm], axis=1).astype(np.float32)

    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    Y_tr_t = torch.from_numpy(Y_poly)
    X_te_t = torch.from_numpy(X_te.astype(np.float32))

    # Original BENN-2 config: belt l1=2, r1=50 -> d; ensemble l2=2, r2=50 -> m=2.
    net = BENNNet(p_in=X_tr.shape[1], m_out=m_poly, d_belt=d, l1=2, l2=2, r1=50, r2=50)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=0.0)
    loss_fn = nn.MSELoss()

    # Full-batch Adam (100 gradient updates on the entire training set).
    epochs = 100
    for _ in range(epochs):
        net.train()
        pred, _ = net(X_tr_t)
        loss = loss_fn(pred, Y_tr_t)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Extract only the learned d-dim belt representation Z (discard the ensemble head).
    net.eval()
    with torch.inference_mode():
        _, Z_tr = net(X_tr_t)
        _, Z_te = net(X_te_t)
    return None, Z_tr.numpy().astype(np.float64), Z_te.numpy().astype(np.float64)


def fit_benn_kernel(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int
) -> tuple[None, np.ndarray, np.ndarray]:
    """Gaussian Kernel BENN-1000 (Tang & Li, 2024/2026; benn-all-ens-m-ker.py).

    Replaces the 2 polynomial targets with m=1000 characteristic Gaussian kernel
    evaluations g_j(Y) = exp(-0.5 * ((Y - y_j*) / sd_Y)^2) at random centers
    y_j* ~ Unif(mean_Y - 2*sd_Y, mean_Y + 2*sd_Y). This rich ensemble targets the
    entire conditional distribution F_{Y|X}, not just its first two moments.
    Returns B_hat=None because the belt mapping f(X) is nonlinear.
    """
    set_all_seeds(seed)
    m_ker = 1000
    y_vec = y_tr.ravel()
    y_mean = float(y_vec.mean())
    y_std = float(y_vec.std())
    bw = y_std + 1e-8
    y_list = np.random.uniform(low=y_mean - 2.0 * y_std, high=y_mean + 2.0 * y_std, size=m_ker)

    # Vectorized kernel target matrix Y_ker of shape (n, m_ker): exp(-((y_i - y_j*) / bw)^2 / 2).
    Y_ker = np.exp(-0.5 * ((y_vec[:, None] - y_list[None, :]) / bw) ** 2).astype(np.float32)

    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    Y_tr_t = torch.from_numpy(Y_ker)
    X_te_t = torch.from_numpy(X_te.astype(np.float32))

    # Original BENN-1000 config: belt l1=2, r1=50 -> d; wider ensemble l2=1, r2=2000 -> m=1000.
    net = BENNNet(p_in=X_tr.shape[1], m_out=m_ker, d_belt=d, l1=2, l2=1, r1=50, r2=2000)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=0.0)
    loss_fn = nn.MSELoss()

    # Full-batch Adam (150 gradient updates on the entire training set).
    epochs = 150
    for _ in range(epochs):
        net.train()
        pred, _ = net(X_tr_t)
        loss = loss_fn(pred, Y_tr_t)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Extract only the learned d-dim belt representation Z.
    net.eval()
    with torch.inference_mode():
        _, Z_tr = net(X_tr_t)
        _, Z_te = net(X_te_t)
    return None, Z_tr.numpy().astype(np.float64), Z_te.numpy().astype(np.float64)


def fit_gmdd(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int
) -> tuple[None, np.ndarray, np.ndarray]:
    """GMDDNet-S (Chen, Jiao, Qiu, & Yu, 2024; my_gmdd_correct.py).

    Sequential Generalized Martingale Difference Divergence network (method='seq'):
    extracts d nonlinear components f_1(X), ..., f_d(X) one at a time. Each component
    maximizes the double-centered covariance between f_k(X) and pairwise response
    distances (y_mode=0 uses Euclidean ||Y_i - Y_j||), while penalizing dependence on
    previously extracted components so the representations remain non-redundant.
    Returns B_hat=None because each f_k(X) is a nonlinear neural network.
    """
    set_all_seeds(seed)
    p = X_tr.shape[1]
    # Default MLP width doubles from 2^(floor(log2(p))+1) then tapers to 16 -> 1.
    net_seq = CompatNSDR.generate_default_net(p)
    net_seq.apply(CompatNSDR.init_xv_uniform)
    model = CompatNSDR(
        neural_network=net_seq,
        max_dim=d,
        method="seq",          # Sequential component-by-component extraction (GMDDNet-S)
        adaptive_cv=False,     # Disable CV tuning to match the fixed original-paper setup
        retrain=True,
        early_stop=False,
        debug=False,
        device="cpu",
        categorical_y=False,
        iter_num=100,
        batch_size=100,
        lr=1e-3,
        optimizer="adam",
        y_mode=0,              # Euclidean pairwise distance ||Y_i - Y_j||
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_tr.astype(np.float32), y_tr.ravel().astype(np.float32))
        Z_tr = model.transform(X_tr.astype(np.float32))
        Z_te = model.transform(X_te.astype(np.float32))
    return None, Z_tr.astype(np.float64), Z_te.astype(np.float64)


def run_method(method_name: str, data: dict, seed: int) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, float]:
    """Dispatch single method run and record exact wall-clock runtime."""
    X_tr, y_tr, X_te = data["X_tr"], data["y_tr"], data["X_te"]
    d = data["d_lin"] if method_name in LINEAR_METHODS else data["d_nl"]

    t0 = time.perf_counter()
    if method_name == "SIR":
        B_hat, Z_tr, Z_te = fit_sir(X_tr, y_tr, X_te, d)
    elif method_name == "SAVE":
        B_hat, Z_tr, Z_te = fit_save(X_tr, y_tr, X_te, d)
    elif method_name == "MAVE":
        B_hat, Z_tr, Z_te = fit_mave(X_tr, y_tr, X_te, d, seed)
    elif method_name == "DDR":
        B_hat, Z_tr, Z_te = fit_ddr(X_tr, y_tr, X_te, d, seed)
    elif method_name == "DRNN":
        B_hat, Z_tr, Z_te = fit_drnn(X_tr, y_tr, X_te, d, seed)
    elif method_name == "BENN":
        B_hat, Z_tr, Z_te = fit_benn_poly(X_tr, y_tr, X_te, d, seed)
    elif method_name == "BENN_KER":
        B_hat, Z_tr, Z_te = fit_benn_kernel(X_tr, y_tr, X_te, d, seed)
    elif method_name == "GMDD":
        B_hat, Z_tr, Z_te = fit_gmdd(X_tr, y_tr, X_te, d, seed)
    else:
        raise ValueError(f"Unknown method: {method_name}")
    elapsed = time.perf_counter() - t0
    return B_hat, Z_tr, Z_te, elapsed


# ---------------------------------------------------------------------------
# Evaluation Metrics (Distance Correlation removed per Dec 18, 2026 meeting)
# ---------------------------------------------------------------------------

def frobenius_subspace_dist(B0: np.ndarray, B_hat: np.ndarray | None) -> float:
    """Squared Frobenius distance ||P_B0 - P_Bhat||_F^2 between orthogonal projections.

    Rotation-invariant error metric for linear SDR: 0 means span(B_hat) == span(B0).
    Returns NaN for nonlinear methods (which do not produce a linear basis B_hat).
    """
    if B_hat is None:
        return float("nan")
    # Orthonormalize both bases via QR so P = Q @ Q^T is invariant to column scaling/rotation.
    Q0, _ = np.linalg.qr(B0)
    Qh, _ = np.linalg.qr(B_hat)
    P0 = Q0 @ Q0.T
    Ph = Qh @ Qh.T
    return float(np.sum((P0 - Ph) ** 2))


def compute_kpc_metrics(X_te: np.ndarray, Z_te: np.ndarray, y_te: np.ndarray) -> tuple[float, float]:
    """Nearest-neighbor Kernel Partial Correlation metrics (Huang, Sen, & Chatterjee, 2022).

    Uses a Gaussian kernel K_y on Y (median-heuristic bandwidth) and 1-NN graphs in
    Z-space and (Z, X)-space:
      - kpc_zy   = KPC(Y, Z):     marginal dependence captured by Z (higher is better).
      - kpc_cond = KPC(Y, X | Z): residual dependence of Y on X given Z (near 0 means
                                  Y _|_ X | Z, i.e., Z is sufficient).
    """
    y = y_te.ravel()
    n = len(y)
    # Gaussian response kernel with median pairwise distance as bandwidth.
    dy = np.abs(y[:, None] - y[None, :])
    nonzero = dy[dy > 0]
    bw_y = float(np.median(nonzero)) if len(nonzero) > 0 else 1.0
    bw_y = max(bw_y, 1e-6)
    K_y = np.exp(-0.5 * (dy / bw_y) ** 2)

    # Standardize Z and X; downweight X by 1/sqrt(p) so (Z, X) distances balance both blocks.
    Z_s = StandardScaler().fit_transform(Z_te)
    X_s = StandardScaler().fit_transform(X_te)
    ZX_s = np.concatenate([Z_s, X_s / np.sqrt(X_s.shape[1])], axis=1)

    # Column 1 is the closest *other* point (column 0 is the point itself).
    nn_z = cKDTree(Z_s).query(Z_s, k=2)[1][:, 1]
    nn_zx = cKDTree(ZX_s).query(ZX_s, k=2)[1][:, 1]

    k_z = float(np.mean(K_y[np.arange(n), nn_z]))
    k_zx = float(np.mean(K_y[np.arange(n), nn_zx]))
    k_mean = float(np.mean(K_y))

    kpc_zy = (k_z - k_mean) / max(1.0 - k_mean, 1e-8)
    kpc_cond = (k_zx - k_z) / max(1.0 - k_z, 1e-8)
    return float(kpc_zy), float(kpc_cond)


def evaluate_all_metrics(
    data: dict,
    B_hat: np.ndarray | None,
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    elapsed: float,
) -> dict:
    """Evaluate an SDR fit across geometric, sufficiency, and predictive criteria:

      - frob_dist:   Linear subspace error ||P_B0 - P_Bhat||_F^2 (lower is better).
      - cond_hsic:   Conditional HSIC(X, Y | Z) via RKHS conditional covariance operators
                     (Fukumizu et al., 2008; Huang et al., 2024; lower is better).
      - kpc_zy:      Marginal KPC(Y, Z) (higher is better).
      - kpc_cond:    Conditional KPC(Y, X | Z) (lower / near 0 is better).
      - test_mse:    Downstream RBF-SVR test MSE using standardized Z (lower is better).
      - runtime_sec: Wall-clock fit time in seconds.
    """
    X_te, y_tr, y_te = data["X_te"], data["y_tr"], data["y_te"]

    frob = frobenius_subspace_dist(data["B0"], B_hat)

    # Conditional HSIC from upstream DDR implementation (median-heuristic RBF kernels).
    with torch.no_grad():
        hsic_t = ddr_mod.HSIC_in(
            torch.from_numpy(X_te.astype(np.float32)),
            torch.from_numpy(Z_te.astype(np.float32)),
            torch.from_numpy(y_te.astype(np.float32)),
            X_te.shape[0],
            torch.device("cpu"),
        )
        cond_hsic = float(hsic_t.item()) if torch.isfinite(hsic_t) else float("nan")

    kpc_zy, kpc_cond = compute_kpc_metrics(X_te, Z_te, y_te)

    # Fit a standardized RBF-SVR on the learned low-dim training features to measure
    # how much predictive accuracy is preserved on held-out test data.
    scaler = StandardScaler().fit(Z_tr)
    Z_tr_s = scaler.transform(Z_tr)
    Z_te_s = scaler.transform(Z_te)
    svr = SVR(kernel="rbf", C=10.0, epsilon=0.1)
    svr.fit(Z_tr_s, y_tr.ravel())
    test_mse = float(mean_squared_error(y_te.ravel(), svr.predict(Z_te_s)))

    return {
        "frob_dist": frob,
        "cond_hsic": cond_hsic,
        "kpc_zy": kpc_zy,
        "kpc_cond": kpc_cond,
        "test_mse": test_mse,
        "runtime_sec": elapsed,
    }


def write_summary_markdown(df: pd.DataFrame, out_dir: str, reps: int) -> None:
    """Write paper-config provenance table, aggregated metrics, and B=100 runtime projections."""
    n_models = max(1, int(df["model"].nunique()))
    lines = [
        "# Review Paper Benchmark — Original-Paper Neural SDR Configurations",
        "",
        f"- **Replications (`reps`)**: {reps} (projection target: $B = 100$)",
        f"- **Models**: {', '.join(df['model'].unique())}",
        f"- **Sample sizes**: {', '.join(map(str, sorted(df['n'].unique())))}",
        f"- **Methods**: {', '.join(df['method'].unique())}",
        "- **Metrics**: Subspace $\\Delta_F^2$ (linear only), Conditional HSIC, KPC($Y,Z$), KPC($Y,X\\mid Z$), downstream RBF-SVR Test MSE, and wall-clock time. Distance correlation (`dCor`) is omitted per Dec 18, 2026 meeting.",
        "",
        "## Original-Paper Neural SDR Configurations",
        "",
        "| Method | Reference | Upstream Source | Architecture | Optimization | Key Hyperparameters |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for m_key, cfg in PAPER_CONFIGS.items():
        lines.append(
            f"| **{m_key}** | {cfg['reference']} | `{cfg['source']}` | {cfg['architecture']} | {cfg['optimization']} | {cfg['key_hyperparams']} |"
        )
    lines.append("")

    metrics = ["frob_dist", "cond_hsic", "kpc_zy", "kpc_cond", "test_mse", "runtime_sec"]
    for (model_name, n_val), grp in df.groupby(["model", "n"], sort=False):
        lines.append(f"## {model_name} ($n = {n_val}$)")
        lines.append("")
        lines.append("| Method | $\\Delta_F^2$ $\\downarrow$ | HSIC $\\downarrow$ | KPC($Z,Y$) $\\uparrow$ | KPC($X,Y\\mid Z$) $\\downarrow$ | Test MSE $\\downarrow$ | Time (s) |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for m in ALL_METHODS:
            sub = grp[grp["method"] == m]
            if sub.empty:
                continue
            vals = []
            for col in metrics:
                s = sub[col].dropna()
                if s.empty:
                    vals.append("—")
                elif reps == 1:
                    vals.append(f"{s.iloc[0]:.3f}")
                else:
                    vals.append(f"{s.mean():.3f} ± {s.std(ddof=0):.3f}")
            lines.append(f"| **{m}** | " + " | ".join(vals) + " |")
        lines.append("")

    lines.append(f"## Runtime Breakdown & Projection for Full $B = 100$ Study ({n_models} model(s))")
    lines.append("")
    lines.append(f"| Sample Size ($n$) | Method | Mean Time / Fit (s) | Projected Time for ${n_models} \\times 100$ Fits (min) |")
    lines.append("| :--- | :--- | :--- | :--- |")
    total_b100_sec = 0.0
    for n_val, n_grp in df.groupby("n"):
        for m in ALL_METHODS:
            sub = n_grp[n_grp["method"] == m]
            if sub.empty:
                continue
            mean_s = float(sub["runtime_sec"].mean())
            proj_s = mean_s * n_models * 100.0
            total_b100_sec += proj_s
            lines.append(f"| {n_val} | **{m}** | {mean_s:.3f} | {proj_s / 60.0:.2f} |")
    lines.append("")
    lines.append(f"- **Total Single-Core Projected Wall-Clock Time ($B = 100$)**: **{total_b100_sec / 60.0:.1f} min** ({total_b100_sec / 3600.0:.2f} hours)")
    lines.append(f"- **Estimated Multi-Core Time (6 parallel workers)**: **~{(total_b100_sec / 6.0) / 60.0:.1f} min**")
    lines.append("")

    with open(os.path.join(out_dir, "benchmark_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NN-SDR review paper benchmark with original-paper configs.")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--n-list", type=int, nargs="+", default=[500, 2000])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=SUPPORTED_MODELS)
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    parser.add_argument("--p", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--seed-base", type=int, default=202612)
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results", "review_benchmark_paper_configs"))
    args = parser.parse_args()

    sub_dir = os.path.join(args.out_dir, "subspaces")
    os.makedirs(sub_dir, exist_ok=True)

    rows = []
    t_all = time.perf_counter()
    for m_idx, model_name in enumerate(args.models):
        for n_idx, n_train in enumerate(args.n_list):
            for rep in range(1, args.reps + 1):
                seed = args.seed_base + 10000 * m_idx + 100 * n_idx + rep
                data = generate_dataset(model_name, n_train, args.n_test, args.p, seed)
                for method_name in args.methods:
                    B_hat, Z_tr, Z_te, elapsed = run_method(method_name, data, seed)
                    metrics = evaluate_all_metrics(data, B_hat, Z_tr, Z_te, elapsed)
                    d_used = data["d_lin"] if method_name in LINEAR_METHODS else data["d_nl"]

                    npz_path = os.path.join(sub_dir, f"{model_name}_n{n_train}_{method_name}_rep{rep}.npz")
                    save_kw = {"Z_test": Z_te, "Z_true_test": data["z_true_te"], "y_test": data["y_te"]}
                    if B_hat is not None:
                        save_kw["B_hat"] = B_hat
                    np.savez_compressed(npz_path, **save_kw)

                    row = {
                        "model": model_name,
                        "n": n_train,
                        "method": method_name,
                        "rep": rep,
                        "seed": seed,
                        "d_used": d_used,
                    }
                    row.update(metrics)
                    rows.append(row)
                    print(
                        f"[{model_name} n={n_train} rep={rep}/{args.reps}] {method_name:<8} | "
                        f"frob={metrics['frob_dist']:.3f} KPC={metrics['kpc_cond']:.3f} "
                        f"MSE={metrics['test_mse']:.3f} t={elapsed:.2f}s",
                        flush=True,
                    )

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out_dir, "benchmark_metrics.csv")
    df.to_csv(csv_path, index=False)
    write_summary_markdown(df, args.out_dir, args.reps)
    print(f"Done in {time.perf_counter() - t_all:.1f}s. Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()
