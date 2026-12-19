[[SDR and Neural Networks]] · [[sdr_papers_summary]]

# Step-by-Step Methodology: $4 \times 7 \times 2$ NN-SDR Review Paper Simulation Benchmark

This document specifies the complete end-to-end experimental methodology implemented in `simulations/run_review_benchmark.py` for the unified $4 \times 7 \times 2$ NN-SDR comparative simulation benchmark. Every pipeline stage defines its exact **Inputs**, **Mathematical & Algorithmic Procedure**, and **Outputs** (including tensor/array shapes, data types, and persisted files).

---

## End-to-End Pipeline Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: Configuration & Seeding                                             │
│   In : CLI flags (--reps, --n-list, --models, --methods, --p, --seed-base)   │
│   Out: Deterministic per-run integer seed per (model, n, rep)                │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: Synthetic Data Generation (Models M1-M4, SNR = 1)                   │
│   In : (model_name, n_train, n_test=500, p=20, seed)                         │
│   Out: X_tr (n x 20), y_tr (n x 1), X_te (500 x 20), y_te (500 x 1),         │
│        z_true_te, B0 (20 x d_lin), d_lin, d_nl                               │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: 7 SDR Estimators (3 Traditional + 4 Neural Network)                 │
│   In : (X_tr, y_tr, X_te, d_lin or d_nl, seed)                               │
│   Out: B_hat (20 x d_lin or None), Z_tr (n x d), Z_te (500 x d), runtime_sec │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 4: 8-Metric Evaluation Suite                                           │
│   In : (data dict, B_hat, Z_tr, Z_te, runtime_sec)                           │
│   Out: frob_dist, dcor_z_true, dcor_y, cond_hsic, kpc_zy, kpc_cond,          │
│        test_mse, runtime_sec                                                 │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 5: Artifact Persistence & Aggregation                                  │
│   Out: subspaces/{model}_n{n}_{method}_rep{rep}.npz                          │
│        pilot_metrics.csv (raw runs) + pilot_summary.md (mean +/- SD tables)  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Standard CLI Invocations
```bash
# 1-replicate smoke test (n = 500)
/tmp/sdr_venv/bin/python simulations/run_review_benchmark.py --reps 1 --n-list 500 --out-dir results/review_benchmark_smoke

# 5-replicate local pilot (n in {500, 2000})
/tmp/sdr_venv/bin/python simulations/run_review_benchmark.py --reps 5 --n-list 500 2000 --out-dir results/review_benchmark

# Full B = 100 study (5,600 fits)
/tmp/sdr_venv/bin/python simulations/run_review_benchmark.py --reps 100 --n-list 500 2000 --out-dir results/review_benchmark_full
```

---

## Stage 1: Experimental Grid & Deterministic Seeding

### Inputs
- `models`: `["M1", "M2", "M3", "M4"]` (index $m \in \{0, 1, 2, 3\}$).
- `n_list`: `[500, 2000]` (index $n_{\text{idx}} \in \{0, 1\}$).
- `methods`: `["SIR", "SAVE", "MAVE", "DDR", "DRNN", "BENN", "GMDD"]`.
- `reps` ($B$): Number of Monte Carlo replications ($B = 1$ smoke test, $B = 5$ local pilot, $B = 100$ full study).
- `p`: Ambient predictor dimension ($p = 20$).
- `n_test`: Held-out evaluation sample size (`n_test = 500`).
- `seed_base`: Base random seed (`202612`).

### Procedure
1. Iterate over `(m_idx, model_name)`, `(n_idx, n_train)`, and `rep in 1..reps`.
2. Compute a unique replication seed:
$$   \text{seed} = \text{seed\_base} + 10000 \cdot m_{\text{idx}} + 100 \cdot n_{\text{idx}} + \text{rep}.
$$  
3. Generate the synthetic training and test sets once per `(model_name, n_train, rep)` using an isolated `np.random.default_rng(seed)` instance so all 7 methods receive the exact same data realization.
4. Before running any stochastic estimator, call `set_all_seeds(seed)` to synchronize both `np.random.seed(seed)` and `torch.manual_seed(seed)`.

### Outputs
- `seed` (`int`): Unique deterministic seed guaranteeing paired comparisons across all 7 estimators and exact replication across runs.

---

## Stage 2: Synthetic Data Generation (Models M1–M4)

### Inputs
- `model_name` $\in \{\text{M1}, \text{M2}, \text{M3}, \text{M4}\}$, `n_train` $\in \{500, 2000\}$, `n_test = 500`, `p = 20`, `seed` (`int`).

### Procedure
For both training ($n = n_{\text{train}}$) and test ($n = 500$) splits, draw independent predictors $\mathbf{X} \sim \mathcal{N}_{p}(\mathbf{0}, \mathbf{I}_{p})$ and noise $\varepsilon \sim \mathcal{N}(0, 1)$ ($\varepsilon \perp\!\!\perp \mathbf{X}$), then generate $Y$ and ground-truth sufficient targets under an exact **signal-to-noise ratio $\text{SNR} = \operatorname{Var}(\mathbb{E}[Y \mid \mathbf{X}]) / \mathbb{E}[\operatorname{Var}(Y \mid \mathbf{X})] = 1$**:

1. **M1 — Linear Mean**:
   \[
$$   Y = X_1 + \varepsilon $$
   \]
   - Target subspace: [[SDR central mean subspace|CMS]] $=$ [[Central-Subspace-Definition-Properties-2005-06-01|CS]] $= \operatorname{span}(\mathbf{e}_1)$, $\mathbf{B}_0 = [\mathbf{e}_1] \in \mathbb{R}^{20 \times 1}$, $Z_0 = X_1$.
   - Calibration: $\operatorname{Var}(X_1) = 1$, $\operatorname{Var}(\varepsilon) = 1 \implies \text{SNR} = 1$.

2. **M2 — Symmetric Quadratic Mean**:
   \[
 $$  Y = \frac{X_1^2 - 1}{\sqrt{2}} + \varepsilon $$
   \]
   - Target subspace: CMS $=$ CS $= \operatorname{span}(\mathbf{e}_1)$, $\mathbf{B}_0 = [\mathbf{e}_1] \in \mathbb{R}^{20 \times 1}$, $Z_0 = X_1$.
   - Calibration: Because $X_1^2 \sim \chi_1^2$ has $\mathbb{E}[X_1^2] = 1$ and $\operatorname{Var}(X_1^2) = 2$, dividing $(X_1^2 - 1)$ by $\sqrt{2}$ ensures $\operatorname{Var}(\mathbb{E}[Y \mid \mathbf{X}]) = 1$ and $\text{SNR} = 1$. Tests symmetry robustness where first-order [[SDR Sliced inverse regression (SIR)|SIR]] (Li, 1991) fails.

3. **M3 — Multiplicative Interaction**:
   \[
$$   Y = X_1 X_2 + \varepsilon $$
   \]
   - Linear target subspace: $\mathbf{B}_0 = [\mathbf{e}_1, \mathbf{e}_2] \in \mathbb{R}^{20 \times 2}$ ($d_{\text{lin}} = 2$).
   - Nonlinear sufficient target ([[A General Theory for Nonlinear SDR 2013|nonlinear SDR]], Lee et al., 2013): $Z_0 = X_1 X_2 \in \mathbb{R}^{1}$ ($d_{\text{nl}} = 1$).
   - Calibration: Since $X_1 \perp\!\!\perp X_2$ with zero mean and unit variance, $\operatorname{Var}(X_1 X_2) = \mathbb{E}[X_1^2]\mathbb{E}[X_2^2] = 1 \implies \text{SNR} = 1$.

4. **M4 — Mean + Heteroscedastic Variance**:
   \[
 $$  Y = X_1 + f(X_2)\,\varepsilon, \qquad f(X_2) = \exp\!\left(\frac{X_2 - 0.5}{2}\right) $$
   \]
   - Target separation: CMS $= \operatorname{span}(\mathbf{e}_1)$ ($d = 1$) vs. full CS $= \operatorname{span}(\mathbf{e}_1, \mathbf{e}_2)$ ($d = 2$); ground-truth $\mathbf{B}_0 = [\mathbf{e}_1, \mathbf{e}_2] \in \mathbb{R}^{20 \times 2}$, $Z_0 = [X_1, X_2]^\top$, $d_{\text{lin}} = d_{\text{nl}} = 2$.
   - Calibration: For $X_2 \sim \mathcal{N}(0, 1)$, the moment-generating function gives $\mathbb{E}[f^2(X_2)] = \mathbb{E}[\exp(X_2 - 0.5)] = e^{-0.5}\cdot e^{1/2} = 1$, so $\mathbb{E}[\operatorname{Var}(Y \mid \mathbf{X})] = 1$ while $\operatorname{Var}(\mathbb{E}[Y \mid \mathbf{X}]) = \operatorname{Var}(X_1) = 1$, maintaining $\text{SNR} = 1$.

### Outputs
A `data` dictionary (`float64` arrays):
- `X_tr`: `(n_train, 20)` training predictors; `y_tr`: `(n_train, 1)` training responses; `z_true_tr`: `(n_train, d_nl)` ground-truth sufficient features.
- `X_te`: `(500, 20)` test predictors; `y_te`: `(500, 1)` test responses; `z_true_te`: `(500, d_nl)` ground-truth test features.
- `B0`: `(20, d_lin)` true orthonormal basis matrix; `d_lin` (`int`); `d_nl` (`int`).

---

## Stage 3: Seven SDR Estimators

Every method receives `(X_tr, y_tr, X_te)` plus target reduced dimension $d$ ($d = d_{\text{lin}}$ for `SIR`, `SAVE`, `MAVE`, `DRNN`; $d = d_{\text{nl}}$ for `DDR`, `BENN`, `GMDD`) and `seed`. Wall-clock duration `runtime_sec` is timed around the fit and transform calls using `time.perf_counter()`.

### 3.1 SIR — Sliced Inverse Regression (Li, 1991)
- **Inputs**: `X_tr (n, 20)`, `y_tr (n, 1)`, `X_te (500, 20)`, $d = d_{\text{lin}}$.
- **Procedure**:
  1. Center $\mathbf{X}_{\text{tr}}$ and compute regularized sample covariance $\hat{\Sigma} = \operatorname{Cov}(\mathbf{X}_{\text{tr}}) + 10^{-6}\mathbf{I}_{20}$ and symmetric inverse square root $\hat{\Sigma}^{-1/2}$ via eigendecomposition (eigenvalues floored at $10^{-8}$). Whiten $\mathbf{Z} = (\mathbf{X}_{\text{tr}} - \bar{\mathbf{X}})\hat{\Sigma}^{-1/2}$.
  2. Partition `y_tr` into $H = 10$ equal-count quantile slices (`np.array_split` on sorted indices).
  3. Compute the inverse regression kernel matrix $\hat{\mathbf{M}}_{\text{SIR}} = \sum_{h=1}^{H} \frac{n_h}{n}\bar{\mathbf{z}}_h \bar{\mathbf{z}}_h^\top$.
  4. Extract the top-$d$ eigenvectors $\mathbf{v}_1, \dots, \mathbf{v}_d$ of $\hat{\mathbf{M}}_{\text{SIR}}$, back-transform $\hat{\Sigma}^{-1/2}[\mathbf{v}_1, \dots, \mathbf{v}_d]$, and orthonormalize via QR factorization.
- **Outputs**: `B_hat (20, d)`, `Z_tr = X_tr @ B_hat`, `Z_te = X_te @ B_hat`, `runtime_sec`.

### 3.2 SAVE — Sliced Average Variance Estimation (Cook & Weisberg, 1991)
- **Inputs**: `X_tr (n, 20)`, `y_tr (n, 1)`, `X_te (500, 20)`, $d = d_{\text{lin}}$.
- **Procedure**:
  1. Whiten predictors to $\mathbf{Z}$ and partition into $H = 10$ quantile slices exactly as in Stage 3.1.
  2. For each slice $h$ with $n_h \ge 3$, compute the within-slice sample covariance $\hat{\Sigma}_h = \operatorname{Cov}(\mathbf{Z}_h)$ (`ddof=1`).
  3. Form the second-order kernel matrix $\hat{\mathbf{M}}_{\text{SAVE}} = \sum_{h=1}^{H} \frac{n_h}{n}(\mathbf{I}_{20} - \hat{\Sigma}_h)^2$.
  4. Extract top-$d$ eigenvectors, back-transform by $\hat{\Sigma}^{-1/2}$, and orthonormalize via QR.
- **Outputs**: `B_hat (20, d)`, `Z_tr = X_tr @ B_hat`, `Z_te = X_te @ B_hat`, `runtime_sec`.

### 3.3 MAVE — Refined Minimum Average Variance Estimation (Xia et al., 2002)
- **Inputs**: `X_tr (n, 20)`, `y_tr (n, 1)`, `X_te (500, 20)`, $d = d_{\text{lin}}$, `seed`.
- **Procedure** (batched rMAVE implementation in `fit_mave`):
  1. Standardize `X_tr` via `StandardScaler` to $\mathbf{X}_{\text{std}}$ and draw $m = \min(n, 250)$ anchor points using `np.random.default_rng(seed + 777)`.
  2. **Step 0 (OPG Initialization)**: For each anchor $j$, compute full-dimensional Gaussian kernel weights $w_{ij} \propto \exp(-\|\mathbf{x}_{\text{std}, i} - \mathbf{x}_{\text{std}, j}\|^2 / (2 h_j^2))$ using an adaptive $k$-nearest-neighbor squared bandwidth $h_j^2$ ($k = \min(n - 1, \max(45, 3p)) = 60$) to avoid kernel underflow in $p = 20$. Solve batched weighted local linear regression (with ridge $10^{-4}\mathbf{I}_{p+1}$) for local gradients $\hat{\mathbf{b}}_j \in \mathbb{R}^{20}$, then initialize $\mathbf{B}^{(0)}$ as the top-$d$ eigenvectors of $\frac{1}{m}\sum_{j=1}^m \hat{\mathbf{b}}_j \hat{\mathbf{b}}_j^\top$.
  3. **Refined Iterations (8 steps)**: Recompute Gaussian kernel weights in the projected $d$-dimensional subspace $\mathbf{U} = \mathbf{X}_{\text{std}}\mathbf{B}^{(t)}$ with bandwidth $h_t = \max(h_{\text{base}} \cdot 0.95^t, 0.25)$, where $h_{\text{base}} = \max(0.35, 1.4\, n^{-1/(d+4)})$, re-solving the batched local linear gradients and updating $\mathbf{B}^{(t+1)}$.
  4. Rescale $\mathbf{B}^{(8)}$ by inverse feature standard deviations and orthonormalize via QR.
- **Outputs**: `B_hat (20, d)`, `Z_tr = X_tr @ B_hat`, `Z_te = X_te @ B_hat`, `runtime_sec`.

### 3.4 DDR — Deep Dimension Reduction (Huang et al., 2024)
- **Inputs**: `X_tr (n, 20)`, `y_tr (n, 1)`, `X_te (500, 20)`, $d = d_{\text{nl}}$, `seed`, `n_epochs = 180`.
- **Procedure** (directly calls upstream `Generator`, `Discriminator`, and `train` in `nn-sdr/methods/DDR/model_reg.py`):
  1. Construct representer `Generator(xdim=20, ndim=d)` ($20 \to 32 \to 16 \to 8 \to d$, LeakyReLU `0.2`) and discriminator `Discriminator(ndim=d)` ($d \to 16 \to 8 \to 1$, LeakyReLU `0.2`) on CPU, with Adam optimizers (`weight_decay=1e-4`).
  2. Train with mini-batches of `batch_size = 50` for 180 epochs, using the upstream particle-transport step-size schedule `zlr = 3.0` (epochs 1–89), `2.0` (90–134), and `1.0` (135–180) to push representations toward the uniform/Gaussian reference while maximizing distance correlation $\mathcal{V}_n(\hat{\mathbf{Z}}, Y)$ (Székely et al., 2007).
  3. Evaluate `g_net` in `eval()` mode without gradients to extract representations.
- **Outputs**: `B_hat = None`, `Z_tr (n, d)`, `Z_te (500, d)`, `runtime_sec`.

### 3.5 DRNN — Rank-Regularized Deep Neural Network (Xu & Yu, 2024)
- **Inputs**: `X_tr (n, 20)`, `y_tr (n, 1)`, `X_te (500, 20)`, $d = d_{\text{lin}}$, `seed`.
- **Procedure** (directly calls upstream `DRNN` in `nn-sdr/methods/DRNN/utils.py`):
  1. Construct linear dimension-reduction layer `nn.Linear(20, d, bias=False)` followed by a 2-hidden-layer ReLU MLP (`d -> 64 -> 32 -> 1`).
  2. Optimize MSE prediction loss plus $\ell_{2,1}$ group-row norm penalty $\gamma \sum_{r} \|\mathbf{w}_r\|_2$ ($\gamma = 0.01$, Adam `lr=0.05`, `StepLR` with `step_size=300`, `gamma=0.9`, batch size 64, 1500 gradient steps, keeping best of `max_try=3` restarts).
  3. Extract the first-layer weight matrix $\mathbf{W}^\top \in \mathbb{R}^{20 \times d}$ and orthonormalize via QR.
- **Outputs**: `B_hat (20, d)`, `Z_tr = X_tr @ B_hat`, `Z_te = X_te @ B_hat`, `runtime_sec`.

### 3.6 BENN — Belted and Ensembled Neural Network (Tang & Li, 2024)
- **Inputs**: `X_tr (n, 20)`, `y_tr (n, 1)`, `X_te (500, 20)`, $d = d_{\text{nl}}$, `seed`, `m_poly = 4`, `epochs = 150`.
- **Procedure** (matches polynomial ensemble in `nn-sdr/methods/BENN/benn-main-code-poly.ipynb`):
  1. Transform scalar $Y$ into an $m = 4$ standardized polynomial moment vector:
     \[ $$
     \tilde{\mathbf{Y}} = \left[ \operatorname{std}(Y),\; \operatorname{std}\!\left(\frac{Y^2}{2!}\right),\; \operatorname{std}\!\left(\frac{Y^3}{3!}\right),\; \operatorname{std}\!\left(\frac{Y^4}{4!}\right) \right] \in \mathbb{R}^{n \times 4}, $$
     \]
     enabling sensitivity to higher-order conditional moments (variance in M4 and quadratic/interaction structure in M2–M3).
  2. Train `BENNNet` (`l1 = 2`, `r1 = 50` dimension-reduction ReLU stack to belt size $d$; `l2 = 2`, `r2 = 50` ensemble regression ReLU stack to output size $4$) using Adam (`lr=1e-3`), batch size 50, MSE loss for 150 epochs.
  3. Extract belt outputs from `dim_red_layer_stack`.
- **Outputs**: `B_hat = None`, `Z_tr (n, d)`, `Z_te (500, d)`, `runtime_sec`.

### 3.7 GMDD / NSDR — Generalized Martingale Difference Divergence Net (Chen et al., 2024)
- **Inputs**: `X_tr (n, 20)`, `y_tr (n, 1)`, `X_te (500, 20)`, $d = d_{\text{nl}}$, `seed`, `iter_num = 80`.
- **Procedure** (directly calls upstream `NSDR` in `nn-sdr/methods/BENN/application-1/NSDR.py` via `CompatNSDR`, which bridges `_validate_data` for `scikit-learn >= 1.6`):
  1. Initialize the default MLP architecture (`generate_default_net(20)` with Xavier uniform initialization).
  2. Fit sequential orthogonalized subnetworks (`method="seq"`, `max_dim=d`, `y_mode=2` rational characteristic distance kernel, `iter_num=80`, `batch_size=100`, `adaptive_cv=False`, `retrain=True`, `early_stop=False`, `device="cpu"`), minimizing empirical GMDD loss while penalizing variance and cross-component covariance.
  3. Call `model.transform` on `X_tr` and `X_te`.
- **Outputs**: `B_hat = None`, `Z_tr (n, d)`, `Z_te (500, d)`, `runtime_sec`.

---

## Stage 4: Evaluation Metrics Suite

### Inputs
- Held-out test tuple `(X_te, y_te, z_true_te, B0)` and training responses `y_tr`.
- Method outputs: `B_hat` (`(20, d_lin)` or `None`), `Z_tr (n_train, d)`, `Z_te (500, d)`, `elapsed` (`float`).

### Procedure & Mathematical Definitions
1. **`frob_dist` ($\downarrow$, Linear Methods Only)** (Cook, 1998; Tang & Li, 2024):
   $$ \[
   \Delta_F^2(\mathbf{B}_0, \hat{\mathbf{B}}) = \|\mathbf{P}_{\mathbf{B}_0} - \mathbf{P}_{\hat{\mathbf{B}}}\|_F^2 = \|\mathbf{Q}_0 \mathbf{Q}_0^\top - \hat{\mathbf{Q}} \hat{\mathbf{Q}}^\top\|_F^2,
   \]$$ 
   where $\mathbf{Q}_0, \hat{\mathbf{Q}}$ are QR-orthonormalized bases. Note that missing 1 of 2 orthogonal directions yields $\Delta_F^2 = 2$; missing both yields $\Delta_F^2 = 4$ (when $d=2$). Nonlinear representation methods (`DDR`, `BENN`, `GMDD`) record `NaN`.
2. **`dcor_z_true` ($\uparrow$)** (Székely et al., 2007):
   Empirical distance correlation $\operatorname{dCor}(\hat{\mathbf{Z}}_{\text{te}}, \mathbf{Z}_{0,\text{te}}) \in [0, 1]$ computed via `dcor.distance_correlation`. Values near $1$ indicate full nonlinear/linear recovery of the true sufficient predictor(s).
3. **`dcor_y` ($\uparrow$)** (Székely et al., 2007):
   Empirical distance correlation $\operatorname{dCor}(\hat{\mathbf{Z}}_{\text{te}}, Y_{\text{te}}) \in [0, 1]$ measuring joint statistical dependence between the learned features and test response.
4. **`cond_hsic` ($\downarrow$)** (Fukumizu et al., 2008):
   Conditional Hilbert-Schmidt Independence Criterion $\operatorname{HSIC}(Y_{\text{te}}, \mathbf{X}_{\text{te}} \mid \hat{\mathbf{Z}}_{\text{te}})$ evaluated using upstream `DDR/model_reg.py::HSIC_in`. Lower values reflect stronger conditional independence $Y \perp\!\!\perp \mathbf{X} \mid \hat{\mathbf{Z}}$. *(Caveat: `HSIC_in` scales with the dimensionality $d$ of $\hat{\mathbf{Z}}$, so on M3 where $d_{\text{lin}}=2$ and $d_{\text{nl}}=1$, HSIC values are comparable within each dimensionality group rather than across $d=1$ vs. $d=2$.)*
5. **`kpc_zy` ($\uparrow$ Marginal KPC)** (Huang, Sen, & Chatterjee, 2022):
   Uses an RBF Gaussian kernel $k_Y(y, y') = \exp(-(y-y')^2 / (2\sigma_Y^2))$ with median pairwise distance bandwidth $\sigma_Y$ and 1-nearest neighbor lookup $M(i)$ in standardized $\hat{\mathbf{Z}}_{\text{te}}$ via `scipy.spatial.cKDTree`:
   \[
   $$ \hat{\rho}^2(Y, \hat{\mathbf{Z}}) = \frac{\frac{1}{n}\sum_{i=1}^n k_Y(Y_i, Y_{M(i)}) - \bar{K}_Y}{1 - \bar{K}_Y}. $$
   \]
6. **`kpc_cond` ($\downarrow \to 0$ Conditional KPC)** (Huang, Sen, & Chatterjee, 2022):
   Compares 1-NN kernel similarity in standardized $\hat{\mathbf{Z}}_{\text{te}}$ ($M(i)$) against joint standardized $[\hat{\mathbf{Z}}_{\text{te}},\, \mathbf{X}_{\text{te}}/\sqrt{p}]$ ($N(i)$):
   \[
$$   \hat{\rho}^2(Y, \mathbf{X} \mid \hat{\mathbf{Z}}) = \frac{\frac{1}{n}\sum_{i=1}^n k_Y(Y_i, Y_{N(i)}) - \frac{1}{n}\sum_{i=1}^n k_Y(Y_i, Y_{M(i)})}{1 - \frac{1}{n}\sum_{i=1}^n k_Y(Y_i, Y_{M(i)})}.
$$   \]
   Values near $0$ confirm that full predictors $\mathbf{X}$ add no predictive kernel information beyond $\hat{\mathbf{Z}}$.
7. **`test_mse` ($\downarrow$ Common Downstream Prediction Error)**:
   Fit `StandardScaler` on `Z_tr`, transform `Z_tr` and `Z_te`, fit a shared flexible nonparametric regressor `SVR(kernel="rbf", C=10.0, epsilon=0.1)` on `(Z_tr_s, y_tr)`, and compute out-of-sample $\operatorname{MSE}(y_{\text{te}}, \hat{y}_{\text{te}})$. Because $\operatorname{Var}(\varepsilon) = 1$ in M1–M3 and $\mathbb{E}[\operatorname{Var}(\varepsilon f(X_2))] = 1$ in M4, the Bayes-optimal MSE lower bound across all 4 models is $1.0$.
8. **`runtime_sec` ($\downarrow$)**:
   Exact wall-clock seconds elapsed during Stage 3 fit and transform.

### Outputs
Flat metrics dictionary (`dict[str, float]`) with 8 scalar entries per run.

---

## Stage 5: Artifact Persistence, Aggregation & Reproducibility

### Inputs
- Per-run outputs `(B_hat, Z_te, z_true_te, y_te)` and metric dictionaries across all runs.

### Procedure & Outputs
1. **Per-Run Subspace Archives** (`{out_dir}/subspaces/{model}_n{n}_{method}_rep{rep}.npz`):
   Compressed NumPy archives storing `Z_test`, `Z_true_test`, `y_test`, and (for linear methods) `B_hat`. This preserves the learned representations on disk so additional evaluation metrics (e.g., $\Delta_{\text{op}}$, alternative regressors, residual checks) can be computed later without re-training.
2. **Raw Metrics Table** (`{out_dir}/pilot_metrics.csv`):
   CSV table containing 1 row per `(model, n, method, rep)` run with columns `model, n, method, rep, seed, d_used, frob_dist, dcor_z_true, dcor_y, cond_hsic, kpc_zy, kpc_cond, test_mse, runtime_sec` ($280$ rows for $B = 5$; $5{,}600$ rows for $B = 100$).
3. **Aggregated Summary & Runtime Projection** (`{out_dir}/pilot_summary.md`):
   Markdown report containing mean $\pm$ SD summary tables grouped by `(model, n)` across all 7 methods, plus mean fit times per sample size and projected single-core / 6-worker wall-clock totals for $B = 100$.

---

## Verified Local Pilot Results (5 Replications on Apple M4)

Running `simulations/run_review_benchmark.py --reps 5 --n-list 500 2000` (280 total fits) completed on CPU in **281.5 seconds (~4.7 min)** and reproduced the expected theoretical behaviors across all four models (`results/review_benchmark/pilot_summary.md`):
- **M1 ($n = 2000$)**: **MAVE** (`frob = 0.020`, MSE `1.059`), **SIR** (`frob = 0.021`, MSE `1.062`), **DRNN** (`frob = 0.044`, MSE `1.073`), and **SAVE** (`frob = 0.047`, MSE `1.082`) achieve near-optimal recovery near the Bayes MSE floor ($1.0$).
- **M2 ($n = 2000$)**: **SIR** fails on symmetric curvature (`frob = 1.892`, MSE `2.003`), while **MAVE** (`0.010`, MSE `1.017`), **DRNN** (`0.031`, MSE `1.035`), and **SAVE** (`0.040`, MSE `1.045`) succeed.
- **M3 ($n = 2000$)**: Linear **MAVE** (`frob = 0.055`) and **SAVE** (`0.146`) recover the 2D plane while **DDR** ($d = 1$) leads nonlinear 1D interaction compression ($\operatorname{dCor}(Z, X_1 X_2) = 0.709$).
- **M4 ($n = 2000$)**: CMS methods **MAVE** (`frob = 1.600`) and **DRNN** (`1.899`) isolate only $X_1$ and miss heteroscedastic $X_2$, whereas **SIR** (`0.333`) and **SAVE** (`0.618`) detect both directions.
- **Projected $B = 100$ Full Study Time**: **87.9 min (1.47 hours)** single-core, or **~14.7 min** parallelized across 6 workers on this 10-core Apple M4 laptop.

---

## Suggested New Notes
- `Kernel Partial Correlation (KPC)` — standalone concept note detailing Huang, Sen, & Chatterjee (2022) conditional independence theory and 1-NN kernel estimators.
- `Review Paper 4x7x2 Simulation Results` — final note summarizing the full $B = 100$ benchmark tables and figures once executed.
