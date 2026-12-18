"""CPU runner for FCCov-Net (Yuan, Wang, & Yu, 2026, JASA) Non-Euclidean Sphere Simulation.

Reuses upstream CustomNet (mccov_loss), wire, data_generator, embedding, and distance_matrix
from methods/FCCov-Net/Simulations/Non-Euclidean/ without modifying extracted upstream files.
Stubs unused torchvision imports so FNN_2 runs in environments without torchvision installed.
"""

from __future__ import annotations

import os
import sys
import types
import warnings

import dcor
import numpy as np
import torch


def _stub_torchvision() -> None:
    """Provide lightweight stubs for unused torchvision imports in upstream mynet/support_function."""
    if "torchvision" in sys.modules:
        return
    tv = types.ModuleType("torchvision")
    tv_transforms = types.ModuleType("torchvision.transforms")
    tv_models = types.ModuleType("torchvision.models")
    tv_models.resnet18 = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    tv.transforms = tv_transforms  # type: ignore[attr-defined]
    tv.models = tv_models  # type: ignore[attr-defined]
    sys.modules["torchvision"] = tv
    sys.modules["torchvision.transforms"] = tv_transforms
    sys.modules["torchvision.models"] = tv_models


_stub_torchvision()
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FCCOV_NE_DIR = os.path.join(REPO_ROOT, "methods", "FCCov-Net", "Simulations", "Non-Euclidean")
sys.path.insert(0, FCCOV_NE_DIR)

from mynet import CustomNet  # noqa: E402
from revise_sphere import data_generator, distance_matrix, embedding  # noqa: E402
from support_function import wire  # noqa: E402


def run_benchmark(
    func_modes: tuple[int, ...] = (0, 1),
    n_samples: tuple[int, ...] = (300, 500),
    p_dim: int = 20,
    d: int = 2,
    reps: int = 5,
    iter_num: int = 100,
    batch_size: int = 64,
) -> None:
    device = "cpu"
    x_mode = -1  # Unif([0, 1]^p)
    dist_mode = 1  # Geodesic arccos distance on S^2
    eps, gamma = 0.001, 0.2  # WIRE hyperparameters in revise_sphere.py
    blambda = 1e-6  # Default regularization in revise_sphere.py when cv_mccov=False

    print(
        f"FCCov-Net Non-Euclidean Sphere Benchmark (Yuan, Wang, & Yu, 2026): "
        f"p={p_dim}, d={d}, reps={reps}, epochs={iter_num}, device={device}"
    )
    print("=" * 78)
    print(f"{'Setting':<14} | {'n':>5} | {'FCCov-Net dCor (mean +/- SD)':<30} | {'WIRE dCor (mean +/- SD)':<24}")
    print("-" * 78)

    for func_mode in func_modes:
        label = f"Sphere-III-{func_mode + 1}"
        for n_sample in n_samples:
            mccov_scores, wire_scores = [], []
            for rep in range(reps):
                np.random.seed(202600 + 1000 * func_mode + 10 * n_sample + rep)
                torch.manual_seed(202600 + 1000 * func_mode + 10 * n_sample + rep)

                x_train, x_test, y_train, y_test = data_generator(
                    n=n_sample, p=p_dim, func_mode=func_mode, x_mode=x_mode
                )
                emb_test = embedding(x_test, mode=func_mode).astype(np.float64)

                # FCCov-Net (mccov)
                model = CustomNet(
                    architecture="FNN_2",
                    optimizer_name="Adam",
                    iter_num=iter_num,
                    p_dim=p_dim,
                    batch_size=batch_size,
                    blambda=blambda,
                    dist_mode=dist_mode,
                    device=device,
                    output_dim=d,
                )
                model.train_step(x_train, y_train, model.mccov_loss)
                y_hat = model.transform(x_test).astype(np.float64)
                mccov_dcor = float(dcor.distance_correlation(y_hat, emb_test))
                mccov_scores.append(mccov_dcor)

                # WIRE benchmark
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    dis_mat = distance_matrix(y_train, dist_mode, device)
                _, wire_test = wire(x_train, x_test, dis_mat, d, eps, gamma)
                wire_dcor = float(dcor.distance_correlation(wire_test.astype(np.float64), emb_test))
                wire_scores.append(wire_dcor)

            m_str = f"{np.mean(mccov_scores):.4f} +/- {np.std(mccov_scores):.4f}"
            w_str = f"{np.mean(wire_scores):.4f} +/- {np.std(wire_scores):.4f}"
            print(f"{label:<14} | {n_sample:>5} | {m_str:<30} | {w_str:<24}")

    print("=" * 78)


if __name__ == "__main__":
    run_benchmark()
