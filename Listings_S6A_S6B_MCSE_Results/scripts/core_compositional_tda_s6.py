"""
core_compositional_tda_s6.py
Exact IEEE-754 float64 Compositional, CoDA GBM-CLR, Scale-Invariant Empirical-Bayes
Simplex Shrinkage CLR, Fast BLAS SVD, and TDA Audit Kernel for Real Text Corpora.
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


def chord_cosine_pdist(X, eps_pad=1e-12):
    """Cancellation-free float64 unit-sphere chord cosine distance."""
    X_e = np.asarray(X, dtype=np.float64) + eps_pad
    norms = np.linalg.norm(X_e, axis=1, keepdims=True)
    U = X_e / np.maximum(norms, 1e-300)
    return np.maximum(0.0, 0.5 * pdist(U, metric="sqeuclidean"))


def coda_gbm_clr(Counts):
    """
    Empirical-Bayes Geometric Bayesian-Multiplicative (GBM) zero replacement
    followed by exact float64 Centered Log-Ratio (CLR) transformation.
    """
    C = np.asarray(Counts, dtype=np.float64)
    N, D = C.shape
    row_totals = np.maximum(np.sum(C, axis=1, keepdims=True), 1.0)
    pi_hat = (np.sum(C, axis=0, keepdims=True) + 0.5) / (np.sum(C) + 0.5 * D)
    s_prior = max(1.0, float(np.median(row_totals)) * 0.25)
    P_gbm = (C + s_prior * pi_hat) / (row_totals + s_prior)
    L = np.log(np.maximum(P_gbm, 1e-300))
    return L - np.mean(L, axis=1, keepdims=True)


def scale_invariant_eb_clr(Counts, lam_shrink=0.15):
    """
    Scale-Invariant Empirical-Bayes Simplex Shrinkage CLR:
      P_ij* = (1 - lam_shrink) * (C_ij / L_i) + lam_shrink * pi_hat_j
    Eliminates zero singularities while remaining invariant to document length L_i
    between terse and verbose documents sharing identical topic compositions.
    """
    C = np.asarray(Counts, dtype=np.float64)
    N, D = C.shape
    L_i = np.maximum(np.sum(C, axis=1, keepdims=True), 1.0)
    P_emp = C / L_i
    pi_hat = np.mean(P_emp, axis=0, keepdims=True) + 1.0 / (10.0 * D)
    pi_hat /= np.sum(pi_hat)
    P_star = (1.0 - lam_shrink) * P_emp + lam_shrink * pi_hat
    L_log = np.log(np.maximum(P_star, 1e-300))
    return L_log - np.mean(L_log, axis=1, keepdims=True)


def fast_blas_svd_scores(X, n_components=5, center=True, n_iter=3, seed=42):
    """Halko-Martinsson-Tropp (2011) float64 BLAS-accelerated SVD subspace projection."""
    A = np.asarray(X, dtype=np.float64)
    if center:
        A = A - np.mean(A, axis=0, keepdims=True)
    N, D = A.shape
    k_eff = min(N - 1, D, n_components)
    k_over = min(N, D, k_eff + 10)
    rng = np.random.default_rng(seed)
    Omega = rng.standard_normal((D, k_over))
    Q, _ = np.linalg.qr(A @ Omega, mode="reduced")
    for _ in range(n_iter):
        Qz, _ = np.linalg.qr(A.T @ Q, mode="reduced")
    Q, _ = np.linalg.qr(A @ Qz, mode="reduced")
    B = Q.T @ A
    Ub, S, _ = np.linalg.svd(B, full_matrices=False)
    return (Q @ Ub[:, :k_eff]) * S[:k_eff][None, :]


def exact_h0_chimera_gap(Z):
    """Exact float64 0-th Betti maximum finite MST bridge (Chimera Gap Gamma_C)."""
    d_vec = pdist(np.asarray(Z, dtype=np.float64), metric="euclidean")
    if len(d_vec) == 0:
        return 0.0
    return float(np.max(linkage(d_vec, method="single")[:, 2]))


def summarize_boot(values):
    """Returns (Point_Est_b0, Boot_Mean, Boot_SE, CI95_Low, CI95_High)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    pt = float(arr[0])
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return pt, mean, se, pt - 1.96 * se, pt + 1.96 * se
