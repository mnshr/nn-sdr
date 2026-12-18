"""CPU/device-safe runner for DDR (Huang et al., 2024) Model 2 Scenario 2.

Imports the upstream Generator, Discriminator, cor, HSIC_in, train, and test
functions from methods/DDR/model_reg.py without modifying upstream files,
and replaces npLoader's hardcoded .cuda() call with device-agnostic evaluation.
"""

from __future__ import annotations

import argparse
import os
import sys
from math import sqrt

import numpy as np
import torch
import torch.optim as optim
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DDR_DIR = os.path.join(REPO_ROOT, "methods", "DDR")
sys.path.insert(0, DDR_DIR)

from model_reg import Discriminator, Generator, HSIC_in, cor, test, train  # noqa: E402


def eval_latent_loader(loader: DataLoader, net: Generator, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Device-agnostic replacement for npLoader in methods/DDR/model_reg.py."""
    xs, ys = [], []
    net.eval()
    with torch.no_grad():
        for xb, yb in loader:
            latent, _ = net(xb.to(device))
            xs.append(latent.cpu().numpy())
            ys.append(yb.numpy())
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def generate_ddr_data(model_id: int, scenario_id: int, n_sample: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic regression data matching methods/DDR/demo_reg_toys.py."""
    np.random.seed(seed)
    if model_id == 1:
        X = np.random.randn(n_sample, 10)
    elif model_id == 2:
        distributions = [
            {"type": np.random.normal, "kwargs": {"loc": 2, "scale": 1}},
            {"type": np.random.uniform, "kwargs": {"low": -1, "high": 1}},
            {"type": np.random.normal, "kwargs": {"loc": -2, "scale": 1}},
        ]
        coefficients = np.array([0.3, 0.3, 0.3])
        coefficients /= coefficients.sum()
        data = np.zeros((n_sample, len(distributions), 10))
        for idx, distr in enumerate(distributions):
            data[:, idx] = distr["type"](size=(n_sample, 10), **distr["kwargs"])
        random_idx = np.random.choice(np.arange(len(distributions)), size=(n_sample,), p=coefficients)
        X = data[np.arange(n_sample), random_idx]
    elif model_id == 3:
        mean = np.zeros(10)
        cov = 0.3 * np.eye(10) + 0.7 * np.ones((10, 10))
        X = np.random.multivariate_normal(mean, cov, n_sample)
    else:
        raise ValueError(f"Unsupported model id: {model_id}")

    if scenario_id == 1:
        truth = (X[:, 0] + X[:, 1]) ** 2 + (1.0 + np.exp(X[:, 1])) ** 2
    elif scenario_id == 2:
        truth = np.sin(np.pi * (X[:, 0] + X[:, 1]) / 10.0) + X[:, 1] ** 2
    elif scenario_id == 3:
        r = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
        truth = r * np.log(r)
    else:
        raise ValueError(f"Unsupported scenario id: {scenario_id}")

    eps = np.random.randn(n_sample, 1)
    y = truth.reshape(n_sample, 1) + 0.25 * eps
    return X.astype(np.float32), y.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-safe DDR regression toy benchmark runner.")
    parser.add_argument("--batchSz", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=2)
    parser.add_argument("--nEpochs", type=int, default=300)
    parser.add_argument("--nSample", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", type=int, default=2)
    parser.add_argument("--scenario", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    X, y = generate_ddr_data(args.model, args.scenario, args.nSample, args.seed)

    print(f"DDR Benchmark (Huang et al., 2024): model={args.model}, scenario={args.scenario}, n={args.nSample}, epochs={args.nEpochs}, device={device}")
    kf = KFold(n_splits=5)
    dc_scores, hsic_scores, rmse_scores = [], [], []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        train_dat = TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx]))
        test_dat = TensorDataset(torch.from_numpy(X[test_idx]), torch.from_numpy(y[test_idx]))
        train_loader = DataLoader(train_dat, batch_size=args.batchSz, shuffle=True)
        test_loader = DataLoader(test_dat, batch_size=args.batchSz, shuffle=False)
        test_loader_full = DataLoader(test_dat, batch_size=len(test_dat), shuffle=False)

        d_net = Discriminator(ndim=args.latent_dim).to(device)
        net = Generator(xdim=X.shape[1], ndim=args.latent_dim).to(device)
        optimizer = optim.Adam(net.parameters(), weight_decay=1e-4)
        optimizer_d = optim.Adam(d_net.parameters(), weight_decay=1e-4)

        for epoch in range(1, args.nEpochs + 1):
            if epoch < 150:
                zlr = 3.0
            elif epoch < 225:
                zlr = 2.0
            else:
                zlr = 1.0
            train(args, epoch, net, d_net, train_loader, optimizer, optimizer_d, zlr, device)

        net.eval()
        with torch.no_grad():
            x_te_t, y_te_t = next(iter(test_loader_full))
            x_te_t, y_te_t = x_te_t.to(device), y_te_t.to(device)
            lat_t, _ = net(x_te_t)
            dc_val = float(cor(lat_t, y_te_t, x_te_t.shape[0], device).item())
            hsic_val = float(HSIC_in(x_te_t, lat_t, y_te_t, x_te_t.shape[0], device).item())

        z_tr, y_tr_np = eval_latent_loader(train_loader, net, device)
        z_te, y_te_np = eval_latent_loader(test_loader, net, device)
        scaler = StandardScaler()
        z_tr = scaler.fit_transform(z_tr)
        z_te = scaler.transform(z_te)
        reg = LinearRegression().fit(z_tr, y_tr_np)
        rmse = sqrt(mean_squared_error(y_te_np, reg.predict(z_te)))

        dc_scores.append(dc_val)
        hsic_scores.append(hsic_val)
        rmse_scores.append(rmse)
        print(f"Fold {fold}/5 | DDR DC: {dc_val:.4f} | DDR HSIC: {hsic_val:.4f} | Downstream RMSE: {rmse:.4f}")

    print("-" * 60)
    print(f"DDR DC   mean: {np.mean(dc_scores):.4f}  sd: {np.std(dc_scores):.4f}")
    print(f"DDR HSIC mean: {np.mean(hsic_scores):.4f}  sd: {np.std(hsic_scores):.4f}")
    print(f"DDR RMSE mean: {np.mean(rmse_scores):.4f}  sd: {np.std(rmse_scores):.4f}")


if __name__ == "__main__":
    main()
