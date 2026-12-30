"""
core_compositional_tda_ext.py
Standalone IEEE-754 float64 Compositional Geometry, CoDA Zero-Imputation,
BLAS-Accelerated Voronoi-MaxMin Landmark TDA, and ADEMP MCSE Kernel.
"""

import numpy as np
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage

MASTER_SEED = 42


def simplex_closure(X):
    """Row-normalizes non-negative matrix X onto the probability simplex S^D."""
    arr = np.asarray(X, dtype=np.float64)
    row_sums = np.maximum(np.sum(arr, axis=1, keepdims=True), 1e-300)
    return arr / row_sums


def chord_cosine_pdist(X, eps_pad=1e-10):
    """
    Cancellation-free pairwise Cosine distance in float64 using the unit-chord
    identity: d_cos(u, v) = 0.5 * ||u/||u||_2 - v/||v||_2||_2^2.
    """
    X_e = np.asarray(X, dtype=np.float64) + eps_pad
    norms = np.linalg.norm(X_e, axis=1, keepdims=True)
    U = X_e / np.maximum(norms, 1e-300)
    return np.maximum(0.0, 0.5 * pdist(U, metric="sqeuclidean"))


def subsampled_cosine_contrast(X, max_sub=1500, seed=42):
    """Computes Relative Cosine Distance Contrast C = sigma_d / mu_d."""
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    X_sub = X[rng.choice(N, size=max_sub, replace=False)] if N > max_sub else X
    d_vec = chord_cosine_pdist(X_sub, eps_pad=1e-12)
    mu = float(np.mean(d_vec))
    if mu <= 0.0 or len(d_vec) < 2:
        return 0.0
    return float(np.std(d_vec, ddof=1) / mu)


def coda_clr_transform(Counts_or_Simp, method="gbm_bayes"):
    """
    Transforms discrete count or compositional matrices (N x D) into CLR space
    under five CoDA zero-handling protocols:
      1) 'uniform_1e10' : Standard uniform pseudocount P + 1e-10
      2) 'adaptive_eps' : Dimension-scaled pseudocount P + 1/(10*D)
      3) 'mult_uniform' : Martin-Fernandez (2003) multiplicative zero replacement
      4) 'rclr'         : Martino et al. (2019) Robust CLR on non-zero support
      5) 'gbm_bayes'    : Empirical-Bayes Geometric Bayesian-Multiplicative replacement
                          shrinking sampling zeros toward corpus marginal pi_hat
    """
    C = np.asarray(Counts_or_Simp, dtype=np.float64)
    N, D = C.shape
    row_totals = np.maximum(np.sum(C, axis=1, keepdims=True), 1e-300)
    P = C / row_totals

    if method == "uniform_1e10":
        L = np.log(P + 1e-10)
        return L - np.mean(L, axis=1, keepdims=True)
    elif method == "adaptive_eps":
        eps_d = 1.0 / (10.0 * D)
        L = np.log(P + eps_d)
        return L - np.mean(L, axis=1, keepdims=True)
    elif method == "mult_uniform":
        delta = 0.65 / D
        is_zero = C <= 0.0
        n_zeros = np.sum(is_zero, axis=1, keepdims=True)
        eff_delta = np.minimum(delta, 0.90 / np.maximum(n_zeros, 1.0))
        P_rep = np.where(is_zero, eff_delta, P * (1.0 - n_zeros * eff_delta))
        L = np.log(np.maximum(P_rep, 1e-300))
        return L - np.mean(L, axis=1, keepdims=True)
    elif method == "rclr":
        mask_nz = P > 0.0
        L_nz = np.where(mask_nz, np.log(np.where(mask_nz, P, 1.0)), 0.0)
        cnt_nz = np.maximum(np.sum(mask_nz, axis=1, keepdims=True), 1.0)
        mean_nz = np.sum(L_nz, axis=1, keepdims=True) / cnt_nz
        return np.where(mask_nz, L_nz - mean_nz, 0.0)
    elif method == "gbm_bayes":
        pi_hat = (np.sum(C, axis=0, keepdims=True) + 0.5) / (np.sum(C) + 0.5 * D)
        s_prior = max(1.0, float(np.median(row_totals)) * 0.25)
        P_gbm = (C + s_prior * pi_hat) / (row_totals + s_prior)
        L = np.log(np.maximum(P_gbm, 1e-300))
        return L - np.mean(L, axis=1, keepdims=True)
    raise ValueError(f"Unknown CoDA zero method: {method}")


def exact_h0_deaths_from_pdist(d_vec):
    """Exact float64 0-th Betti persistence death times via Kruskal single-linkage MST."""
    if len(d_vec) == 0:
        return np.array([0.0], dtype=np.float64)
    return np.sort(linkage(d_vec, method="single")[:, 2])


def exact_h0_wasserstein(deaths_a, deaths_b):
    """Exact float64 1D prefix-minimum dynamic programming H0 1-Wasserstein distance."""
    a = np.sort(np.asarray(deaths_a, dtype=np.float64))
    b = np.sort(np.asarray(deaths_b, dtype=np.float64))
    m, n = len(a), len(b)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    ca = a * inv_sqrt2
    cb = b * inv_sqrt2
    cum_cb = np.concatenate(([0.0], np.cumsum(cb)))
    prev = cum_cb.copy()
    for i in range(m):
        cand = np.minimum(prev[1:] + ca[i], prev[:-1] + np.abs(a[i] - b))
        base = np.concatenate(([prev[0] + ca[i]], cand)) - cum_cb
        prev = np.minimum.accumulate(base) + cum_cb
    return float(prev[n])


def fast_maxmin_tda_gap(CLR_X, L=120, seed=42, refine_bridge=True):
    """
    O(N * L * D) BLAS-accelerated Greedy Farthest-Point (MaxMin) Landmark TDA.
    Allocates zero N x N matrices and refines the maximal Kruskal cut across
    Voronoi landmark cells for high-accuracy Chimera Gap estimation.
    """
    rng = np.random.default_rng(seed)
    N = CLR_X.shape[0]
    if N <= L:
        d_full = pdist(CLR_X, metric="euclidean")
        return np.arange(N), float(np.max(linkage(d_full, method="single")[:, 2]))

    landmarks = np.empty(L, dtype=np.int64)
    row_sq = np.einsum("ij,ij->i", CLR_X, CLR_X)

    first_idx = int(rng.integers(0, N))
    landmarks[0] = first_idx
    min_d2 = np.maximum(0.0, row_sq + row_sq[first_idx] - 2.0 * (CLR_X @ CLR_X[first_idx]))
    nearest_lm = np.zeros(N, dtype=np.int32)

    for k in range(1, L):
        next_idx = int(np.argmax(min_d2))
        landmarks[k] = next_idx
        d2_k = np.maximum(0.0, row_sq + row_sq[next_idx] - 2.0 * (CLR_X @ CLR_X[next_idx]))
        improved = d2_k < min_d2
        min_d2[improved] = d2_k[improved]
        nearest_lm[improved] = k

    Z_lm = linkage(pdist(CLR_X[landmarks], metric="euclidean"), method="single")
    gap_raw = float(np.max(Z_lm[:, 2]))
    if not refine_bridge:
        return landmarks, gap_raw

    comp_b = set()
    stack = [int(Z_lm[-1, 1])]
    while stack:
        node = stack.pop()
        if node < L:
            comp_b.add(node)
        else:
            row_z = Z_lm[node - L]
            stack.append(int(row_z[0]))
            stack.append(int(row_z[1]))

    in_b_lm = np.array([k in comp_b for k in range(L)], dtype=bool)
    mask_B = in_b_lm[nearest_lm]
    idx_A = np.where(~mask_B)[0]
    idx_B = np.where(mask_B)[0]
    if len(idx_A) == 0 or len(idx_B) == 0:
        return landmarks, gap_raw

    idx_small, idx_large = (idx_B, idx_A) if len(idx_A) > len(idx_B) else (idx_A, idx_B)
    if len(idx_small) > 250:
        idx_small = rng.choice(idx_small, size=250, replace=False)

    S = CLR_X[idx_small]
    L_mat = CLR_X[idx_large]
    d2_cross = np.maximum(
        0.0, row_sq[idx_small][:, None] + row_sq[idx_large][None, :] - 2.0 * (S @ L_mat.T)
    )
    return landmarks, float(np.sqrt(np.min(d2_cross)))


def minority_cluster_f1(y_true_bin, y_pred):
    """Best F1-score for isolating the minority class (label == 1) across predicted clusters."""
    y_t = np.asarray(y_true_bin, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n_min = int(np.sum(y_t == 1))
    if n_min == 0:
        return 0.0
    best_f1 = 0.0
    for c in np.unique(y_p):
        mask_c = y_p == c
        tp = int(np.sum((y_t == 1) & mask_c))
        tot_c = int(np.sum(mask_c))
        if tp > 0 and tot_c > 0:
            prec = tp / tot_c
            rec = tp / n_min
            f1 = (2.0 * prec * rec) / (prec + rec)
            if f1 > best_f1:
                best_f1 = f1
    return float(best_f1)


def summarize_mc(values):
    """Returns (Mean, SD, MCSE, CI95_Low, CI95_High, Valid_T)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t = int(len(arr))
    if t == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, 0
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if t > 1 else 0.0
    mcse = float(sd / np.sqrt(t)) if t > 1 else 0.0
    return mean, sd, mcse, mean - 1.96 * mcse, mean + 1.96 * mcse, t
