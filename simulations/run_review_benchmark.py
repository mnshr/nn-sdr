"""Unified 4 x 7 x 2 Review-Paper Simulation Benchmark.

Compares 3 traditional SDR methods (SIR, SAVE, MAVE) and 4 neural network SDR methods
(DDR, DRNN, BENN, GMDD) across 4 calibrated SNR=1 models (M1-M4) and n in {500, 2000}.

Usage examples:
    # Quick 1-replicate smoke test at n=500
    python simulations/run_review_benchmark.py --reps 1 --n-list 500

    # 5-replicate local pilot at n=500 and n=2000
    python simulations/run_review_benchmark.py --reps 5 --n-list 500 2000

    # Full B=100 study (local or HPC)
    python simulations/run_review_benchmark.py --reps 100 --n-list 500 2000
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from types import SimpleNamespace

import dcor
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
from utils import DRNN as UpstreamDRNN  # noqa: E402
from NSDR import NSDR as UpstreamNSDR  # noqa: E402


ALL_MODELS = ["M1", "M2", "M3", "M4"]
ALL_METHODS = ["SIR", "SAVE", "MAVE", "DDR", "DRNN", "BENN", "GMDD"]
LINEAR_METHODS = {"SIR", "SAVE", "MAVE", "DRNN"}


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
# Data Generation (4 SNR=1 Models, p=20, X ~ N(0, I_p), eps ~ N(0, 1))
# ---------------------------------------------------------------------------

def _draw_model_xy(rng: np.random.Generator, model_name: str, n: int, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = rng.standard_normal((n, p))
    eps = rng.standard_normal(n)
    if model_name == "M1":
        y = X[:, 0] + eps
        z_true = X[:, [0]]
    elif model_name == "M2":
        y = (X[:, 0] ** 2 - 1.0) / np.sqrt(2.0) + eps
        z_true = X[:, [0]]
    elif model_name == "M3":
        y = X[:, 0] * X[:, 1] + eps
        z_true = (X[:, 0] * X[:, 1])[:, None]
    elif model_name == "M4":
        # f(x2) = exp((x2 - 0.5)/2) => E[f^2(x2)] = E[exp(x2 - 0.5)] = 1 (SNR = 1)
        f_x2 = np.exp((X[:, 1] - 0.5) / 2.0)
        y = X[:, 0] + f_x2 * eps
        z_true = X[:, :2]
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return X.astype(np.float64), y.reshape(-1, 1).astype(np.float64), z_true.astype(np.float64)


def generate_dataset(model_name: str, n_train: int, n_test: int, p: int, seed: int) -> dict:
    """Generate deterministic train/test split and ground-truth subspace specification."""
    rng = np.random.default_rng(seed)
    X_tr, y_tr, z_true_tr = _draw_model_xy(rng, model_name, n_train, p)
    X_te, y_te, z_true_te = _draw_model_xy(rng, model_name, n_test, p)

    B0 = np.zeros((p, 1 if model_name in ("M1", "M2") else 2), dtype=np.float64)
    B0[0, 0] = 1.0
    if model_name in ("M3", "M4"):
        B0[1, 1] = 1.0

    d_lin = B0.shape[1]
    d_nl = 1 if model_name in ("M1", "M2", "M3") else 2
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
# Seven SDR Methods
# ---------------------------------------------------------------------------

def _inv_sqrt_cov(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = np.cov(Xc, rowvar=False) + 1e-6 * np.eye(X.shape[1])
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-8)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return mean, Xc @ inv_sqrt, inv_sqrt


def _quantile_slices(y: np.ndarray, n_slices: int = 10) -> list[np.ndarray]:
    order = np.argsort(y.ravel(), kind="mergesort")
    return np.array_split(order, min(n_slices, len(order)))


def fit_sir(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, p = X_tr.shape
    _, Z, inv_sqrt = _inv_sqrt_cov(X_tr)
    M = np.zeros((p, p), dtype=np.float64)
    for idx in _quantile_slices(y_tr, 10):
        if len(idx) == 0:
            continue
        z_bar = Z[idx].mean(axis=0, keepdims=True)
        M += (len(idx) / n) * (z_bar.T @ z_bar)
    eigvals, eigvecs = np.linalg.eigh(M)
    top_v = eigvecs[:, np.argsort(eigvals)[::-1][:d]]
    B_hat, _ = np.linalg.qr(inv_sqrt @ top_v)
    return B_hat, X_tr @ B_hat, X_te @ B_hat


def fit_save(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, p = X_tr.shape
    _, Z, inv_sqrt = _inv_sqrt_cov(X_tr)
    M = np.zeros((p, p), dtype=np.float64)
    I_p = np.eye(p)
    for idx in _quantile_slices(y_tr, 10):
        if len(idx) < 3:
            continue
        cov_h = np.cov(Z[idx], rowvar=False, ddof=1)
        diff = I_p - cov_h
        M += (len(idx) / n) * (diff @ diff)
    eigvals, eigvecs = np.linalg.eigh(M)
    top_v = eigvecs[:, np.argsort(eigvals)[::-1][:d]]
    B_hat, _ = np.linalg.qr(inv_sqrt @ top_v)
    return B_hat, X_tr @ B_hat, X_te @ B_hat


def _opg_gradient_matrix(
    X_std: np.ndarray,
    y_vec: np.ndarray,
    anchor_idx: np.ndarray,
    B_curr: np.ndarray | None,
    bw: float,
) -> np.ndarray:
    """Batched local linear kernel weighted least squares for OPG / rMAVE."""
    n, p = X_std.shape
    m = len(anchor_idx)
    if B_curr is None:
        anchors = X_std[anchor_idx]  # (m, p)
        sq_dist = np.sum((anchors[:, None, :] - X_std[None, :, :]) ** 2, axis=2)  # (m, n)
        # Adaptive k-NN bandwidth so Gaussian weights do not underflow in p=20
        k_nn = min(n - 1, max(45, 3 * p))
        kth = np.partition(sq_dist, k_nn, axis=1)[:, k_nn : k_nn + 1]
        h2 = np.maximum(kth, 1e-6)
        weights = np.exp(-sq_dist / (2.0 * h2))
    else:
        U = X_std @ B_curr
        U_anc = U[anchor_idx]
        sq_dist = np.sum((U_anc[:, None, :] - U[None, :, :]) ** 2, axis=2)
        weights = np.exp(-sq_dist / (2.0 * bw * bw))

    weights /= weights.sum(axis=1, keepdims=True) + 1e-12
    diffs = X_std[None, :, :] - X_std[anchor_idx][:, None, :]  # (m, n, p)
    ones = np.ones((m, n, 1), dtype=np.float64)
    D = np.concatenate([ones, diffs], axis=2)  # (m, n, p+1)
    Dw = D * weights[:, :, None]
    XtWX = np.einsum("mni,mnj->mij", Dw, D) + 1e-4 * np.eye(p + 1)[None, :, :]
    XtWy = np.einsum("mni,n->mi", Dw, y_vec)
    coef = np.linalg.solve(XtWX, XtWy[:, :, None])[:, 1:, 0]  # (m, p)
    return (coef.T @ coef) / m


def fit_mave(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refined MAVE (rMAVE; Xia et al., 2002) using batched local linear smoothing."""
    n, p = X_tr.shape
    scaler = StandardScaler().fit(X_tr)
    X_std = scaler.transform(X_tr)
    y_vec = y_tr.ravel()

    rng = np.random.default_rng(seed + 777)
    m_anchors = min(n, 250)
    anchor_idx = rng.choice(n, size=m_anchors, replace=False)

    # Step 0: OPG initialization in full predictor space
    G0 = _opg_gradient_matrix(X_std, y_vec, anchor_idx, B_curr=None, bw=1.0)
    eigvals, eigvecs = np.linalg.eigh(G0)
    B_curr = eigvecs[:, np.argsort(eigvals)[::-1][:d]]

    # Refined MAVE iterations in projected d-dim subspace
    bw_base = max(0.35, 1.4 * (n ** (-1.0 / (d + 4.0))))
    for it in range(8):
        bw = max(bw_base * (0.95 ** it), 0.25)
        G = _opg_gradient_matrix(X_std, y_vec, anchor_idx, B_curr=B_curr, bw=bw)
        ev, evec = np.linalg.eigh(G)
        B_curr = evec[:, np.argsort(ev)[::-1][:d]]

    B_hat, _ = np.linalg.qr(B_curr / (scaler.scale_[:, None] + 1e-12))
    return B_hat, X_tr @ B_hat, X_te @ B_hat


def fit_ddr(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int, n_epochs: int = 180
) -> tuple[None, np.ndarray, np.ndarray]:
    """Run upstream DDR (Huang et al., 2024) from methods/DDR/model_reg.py."""
    set_all_seeds(seed)
    device = torch.device("cpu")
    args = SimpleNamespace(latent_dim=d)
    tr_ds = TensorDataset(torch.from_numpy(X_tr.astype(np.float32)), torch.from_numpy(y_tr.astype(np.float32)))
    tr_loader = DataLoader(tr_ds, batch_size=50, shuffle=True, drop_last=False)

    d_net = ddr_mod.Discriminator(ndim=d).to(device)
    g_net = ddr_mod.Generator(xdim=X_tr.shape[1], ndim=d).to(device)
    opt_g = torch.optim.Adam(g_net.parameters(), weight_decay=1e-4)
    opt_d = torch.optim.Adam(d_net.parameters(), weight_decay=1e-4)

    for epoch in range(1, n_epochs + 1):
        if epoch < int(0.5 * n_epochs):
            zlr = 3.0
        elif epoch < int(0.75 * n_epochs):
            zlr = 2.0
        else:
            zlr = 1.0
        ddr_mod.train(args, epoch, g_net, d_net, tr_loader, opt_g, opt_d, zlr, device)

    g_net.eval()
    with torch.no_grad():
        Z_tr = g_net(torch.from_numpy(X_tr.astype(np.float32)).to(device))[0].cpu().numpy()
        Z_te = g_net(torch.from_numpy(X_te.astype(np.float32)).to(device))[0].cpu().numpy()
    return None, Z_tr.astype(np.float64), Z_te.astype(np.float64)


def fit_drnn(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run upstream DRNN (Xu & Yu, 2024) from methods/DRNN/utils.py."""
    set_all_seeds(seed)
    model = UpstreamDRNN(
        k=d, gamma=0.01, lr=0.05, n_iter=1500, n_hidden=64, step_size=300, eps=0.0, device="cpu"
    )
    model.run(X_tr.astype(np.float32), y_tr.astype(np.float32), max_try=3)
    B_raw = model.beta.numpy().astype(np.float64)
    B_hat, _ = np.linalg.qr(B_raw)
    return B_hat, X_tr @ B_hat, X_te @ B_hat


class BENNNet(nn.Module):
    """Belted and Ensembled Neural Network matching methods/BENN/benn-main-code-poly.ipynb."""

    def __init__(self, p_in: int, m_out: int, d_belt: int, l1: int = 2, l2: int = 2, r1: int = 50, r2: int = 50):
        super().__init__()
        dr_layers: list[nn.Module] = [nn.Linear(p_in, r1), nn.ReLU()]
        for _ in range(1, l1):
            dr_layers.extend([nn.Linear(r1, r1), nn.ReLU()])
        dr_layers.append(nn.Linear(r1, d_belt))
        self.dim_red_layer_stack = nn.Sequential(*dr_layers)

        ens_layers: list[nn.Module] = [nn.Linear(d_belt, r2), nn.ReLU()]
        for _ in range(1, l2):
            ens_layers.extend([nn.Linear(r2, r2), nn.ReLU()])
        ens_layers.append(nn.Linear(r2, m_out))
        self.ens_reg_layer_stack = nn.Sequential(*ens_layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.dim_red_layer_stack(x)
        out = self.ens_reg_layer_stack(z)
        return out, z


def fit_benn(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int, m_poly: int = 4, epochs: int = 150
) -> tuple[None, np.ndarray, np.ndarray]:
    """Polynomial-ensemble BENN (Tang & Li, 2024) targeting full CS including heteroscedasticity."""
    set_all_seeds(seed)
    y_mean, y_std = y_tr.mean(), y_tr.std() + 1e-8
    y_norm = (y_tr - y_mean) / y_std
    cols = [y_norm]
    fact = 1.0
    for k in range(2, m_poly + 1):
        fact *= k
        yk = (y_tr ** k) / fact
        cols.append((yk - yk.mean()) / (yk.std() + 1e-8))
    Y_poly = np.concatenate(cols, axis=1).astype(np.float32)

    ds = TensorDataset(torch.from_numpy(X_tr.astype(np.float32)), torch.from_numpy(Y_poly))
    loader = DataLoader(ds, batch_size=50, shuffle=True)

    net = BENNNet(p_in=X_tr.shape[1], m_out=m_poly, d_belt=d)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    net.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            pred, _ = net(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        _, Z_tr = net(torch.from_numpy(X_tr.astype(np.float32)))
        _, Z_te = net(torch.from_numpy(X_te.astype(np.float32)))
    return None, Z_tr.numpy().astype(np.float64), Z_te.numpy().astype(np.float64)


def fit_gmdd(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, d: int, seed: int, iter_num: int = 80
) -> tuple[None, np.ndarray, np.ndarray]:
    """Run upstream GMDD/NSDR (Chen et al., 2024) from methods/BENN/application-1/NSDR.py."""
    set_all_seeds(seed)
    p = X_tr.shape[1]
    net_seq = CompatNSDR.generate_default_net(p)
    net_seq.apply(CompatNSDR.init_xv_uniform)
    model = CompatNSDR(
        neural_network=net_seq,
        max_dim=d,
        method="seq",
        adaptive_cv=False,
        retrain=True,
        early_stop=False,
        debug=False,
        device="cpu",
        categorical_y=False,
        iter_num=iter_num,
        batch_size=100,
        y_mode=2,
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
        B_hat, Z_tr, Z_te = fit_benn(X_tr, y_tr, X_te, d, seed)
    elif method_name == "GMDD":
        B_hat, Z_tr, Z_te = fit_gmdd(X_tr, y_tr, X_te, d, seed)
    else:
        raise ValueError(f"Unknown method: {method_name}")
    elapsed = time.perf_counter() - t0
    return B_hat, Z_tr, Z_te, elapsed


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

def frobenius_subspace_dist(B0: np.ndarray, B_hat: np.ndarray | None) -> float:
    """Squared Frobenius norm ||P_B0 - P_Bhat||_F^2 between orthogonal projection matrices."""
    if B_hat is None:
        return float("nan")
    Q0, _ = np.linalg.qr(B0)
    Qh, _ = np.linalg.qr(B_hat)
    P0 = Q0 @ Q0.T
    Ph = Qh @ Qh.T
    return float(np.sum((P0 - Ph) ** 2))


def compute_kpc_metrics(X_te: np.ndarray, Z_te: np.ndarray, y_te: np.ndarray) -> tuple[float, float]:
    """Compute marginal KPC(Y, Z) and conditional KPC(Y, X | Z) (Huang, Sen, & Chatterjee, 2022)."""
    y = y_te.ravel()
    n = len(y)
    # RBF kernel on Y using median pairwise distance heuristic
    dy = np.abs(y[:, None] - y[None, :])
    nonzero = dy[dy > 0]
    bw_y = float(np.median(nonzero)) if len(nonzero) > 0 else 1.0
    bw_y = max(bw_y, 1e-6)
    K_y = np.exp(-0.5 * (dy / bw_y) ** 2)

    # Standardize Z and X gently for stable Euclidean 1-NN lookup
    Z_s = StandardScaler().fit_transform(Z_te)
    X_s = StandardScaler().fit_transform(X_te)
    ZX_s = np.concatenate([Z_s, X_s / np.sqrt(X_s.shape[1])], axis=1)

    # 1-NN indices excluding self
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
    """Compute subspace error, dCor, Conditional HSIC, KPC, and downstream SVR Test MSE."""
    X_te, y_tr, y_te, z_true_te = data["X_te"], data["y_tr"], data["y_te"], data["z_true_te"]

    frob = frobenius_subspace_dist(data["B0"], B_hat)
    dcor_z = float(dcor.distance_correlation(Z_te, z_true_te))
    dcor_y = float(dcor.distance_correlation(Z_te, y_te))

    # Conditional HSIC via upstream DDR/model_reg implementation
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

    # Common flexible nonparametric downstream predictor (RBF SVR)
    scaler = StandardScaler().fit(Z_tr)
    Z_tr_s = scaler.transform(Z_tr)
    Z_te_s = scaler.transform(Z_te)
    svr = SVR(kernel="rbf", C=10.0, epsilon=0.1)
    svr.fit(Z_tr_s, y_tr.ravel())
    test_mse = float(mean_squared_error(y_te.ravel(), svr.predict(Z_te_s)))

    return {
        "frob_dist": frob,
        "dcor_z_true": dcor_z,
        "dcor_y": dcor_y,
        "cond_hsic": cond_hsic,
        "kpc_zy": kpc_zy,
        "kpc_cond": kpc_cond,
        "test_mse": test_mse,
        "runtime_sec": elapsed,
    }


def write_summary_markdown(df: pd.DataFrame, out_dir: str, reps: int) -> None:
    """Write aggregated mean +/- SD tables and B=100 runtime projections."""
    lines = [
        "# Review Paper Unified Benchmark — Pilot Summary",
        "",
        f"- **Replications (`reps`)**: {reps} (projection target: $B = 100$)",
        f"- **Models**: {', '.join(df['model'].unique())}",
        f"- **Sample sizes**: {', '.join(map(str, sorted(df['n'].unique())))}",
        f"- **Methods**: {', '.join(df['method'].unique())}",
        "",
    ]

    metrics = ["frob_dist", "dcor_z_true", "dcor_y", "cond_hsic", "kpc_zy", "kpc_cond", "test_mse", "runtime_sec"]
    for (model_name, n_val), grp in df.groupby(["model", "n"], sort=False):
        lines.append(f"## {model_name} ($n = {n_val}$)")
        lines.append("")
        lines.append("| Method | Frob $\\downarrow$ | dCor($Z,Z_0$) $\\uparrow$ | dCor($Z,Y$) $\\uparrow$ | HSIC $\\downarrow$ | KPC($Z,Y$) $\\uparrow$ | KPC($X,Y\\mid Z$) $\\downarrow$ | Test MSE $\\downarrow$ | Time (s) |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for m in ALL_METHODS:
            sub = grp[grp["method"] == m]
            if sub.empty:
                continue
            vals = []
            for col in metrics:
                s = sub[col].dropna()
                if s.empty:
                    vals.append("—")
                else:
                    vals.append(f"{s.mean():.3f} ± {s.std(ddof=0):.3f}")
            lines.append(f"| **{m}** | " + " | ".join(vals) + " |")
        lines.append("")

    # Runtime projection for B = 100
    lines.append("## Runtime Breakdown & Projection for Full $B = 100$ Study")
    lines.append("")
    lines.append("| Sample Size ($n$) | Method | Mean Time / Fit (s) | Projected Time for $4 \\times 100$ Fits (min) |")
    lines.append("| :--- | :--- | :--- | :--- |")
    total_b100_sec = 0.0
    for n_val, n_grp in df.groupby("n"):
        for m in ALL_METHODS:
            sub = n_grp[n_grp["method"] == m]
            if sub.empty:
                continue
            mean_s = float(sub["runtime_sec"].mean())
            proj_s = mean_s * 4.0 * 100.0
            total_b100_sec += proj_s
            lines.append(f"| {n_val} | **{m}** | {mean_s:.3f} | {proj_s / 60.0:.2f} |")
    lines.append("")
    lines.append(f"- **Total Single-Core Projected Wall-Clock Time ($B = 100$)**: **{total_b100_sec / 60.0:.1f} min** ({total_b100_sec / 3600.0:.2f} hours)")
    lines.append(f"- **Estimated Multi-Core Time (6 parallel workers on 10-core Apple M4)**: **~{(total_b100_sec / 6.0) / 60.0:.1f} min**")
    lines.append("")

    with open(os.path.join(out_dir, "pilot_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4x7x2 NN-SDR review paper simulation benchmark.")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--n-list", type=int, nargs="+", default=[500, 2000])
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--p", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--seed-base", type=int, default=202612)
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results", "review_benchmark"))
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

                    row = {"model": model_name, "n": n_train, "method": method_name, "rep": rep, "seed": seed, "d_used": d_used}
                    row.update(metrics)
                    rows.append(row)
                    print(
                        f"[{model_name} n={n_train} rep={rep}/{args.reps}] {method_name:<5} | "
                        f"frob={metrics['frob_dist']:.3f} dCorZ={metrics['dcor_z_true']:.3f} "
                        f"MSE={metrics['test_mse']:.3f} t={elapsed:.2f}s",
                        flush=True,
                    )

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out_dir, "pilot_metrics.csv")
    df.to_csv(csv_path, index=False)
    write_summary_markdown(df, args.out_dir, args.reps)
    print(f"Done in {time.perf_counter() - t_all:.1f}s. Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()
