"""
core_compositional_tda.py
Exact IEEE-754 float64 Compositional Geometry, Persistent Homology (H0/H1),
and Monte Carlo Standard Error (MCSE) Kernel.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage
from scipy.optimize import linear_sum_assignment
from scipy.stats import skew

MASTER_SEED = 42


def simplex_closure(X):
    """Row-normalizes non-negative matrix X onto the probability simplex S^D."""
    arr = np.asarray(X, dtype=np.float64)
    row_sums = np.maximum(np.sum(arr, axis=1, keepdims=True), 1e-300)
    return arr / row_sums


def chord_cosine_pdist(X, eps_pad=1e-10):
    """
    Cancellation-free pairwise Cosine distance in float64 using the exact
    unit-sphere chord identity: d_cos(u, v) = 0.5 * ||u/||u||_2 - v/||v||_2||_2^2.
    """
    X_e = np.asarray(X, dtype=np.float64) + eps_pad
    norms = np.linalg.norm(X_e, axis=1, keepdims=True)
    U = X_e / np.maximum(norms, 1e-300)
    return np.maximum(0.0, 0.5 * pdist(U, metric="sqeuclidean"))


def clr_aitchison_pdist(X_simp, eps_zero=1e-10):
    """Exact float64 Centered Log-Ratio (CLR) Aitchison pairwise distance vector."""
    log_X = np.log(np.asarray(X_simp, dtype=np.float64) + eps_zero)
    clr = log_X - np.mean(log_X, axis=1, keepdims=True)
    return pdist(clr, metric="euclidean")


def exact_h0_deaths_from_pdist(d_vec):
    """
    Extracts exact float64 0-dimensional Vietoris-Rips persistence death times
    via Kruskal's Minimum Spanning Tree (single-linkage hierarchy).
    """
    if len(d_vec) == 0:
        return np.array([0.0], dtype=np.float64)
    return np.sort(linkage(d_vec, method="single")[:, 2])


def exact_h0_wasserstein(deaths_a, deaths_b):
    """
    Exact float64 1-Wasserstein distance (L2 ground metric in birth-death plane)
    for H0 diagrams where all births = 0, via vectorized prefix-minimum DP.
    """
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


def exact_bipartite_h0_wasserstein_ref(deaths_a, deaths_b):
    """Reference Hungarian O(N^3) bipartite solver for machine-precision self-audit."""
    a = np.asarray(deaths_a, dtype=np.float64)
    b = np.asarray(deaths_b, dtype=np.float64)
    n1, n2 = len(a), len(b)
    sqrt2 = np.sqrt(2.0)
    D = np.zeros((n1 + n2, n1 + n2), dtype=np.float64)
    D[:n1, :n2] = np.abs(a[:, None] - b[None, :])
    tr = np.full((n1, n1), 1e12)
    np.fill_diagonal(tr, a / sqrt2)
    bl = np.full((n2, n2), 1e12)
    np.fill_diagonal(bl, b / sqrt2)
    D[:n1, n2:] = tr
    D[n1:, :n2] = bl
    r, c = linear_sum_assignment(D)
    return float(D[r, c].sum())


def hubness_skewness_from_dist(D_mat, k=15):
    """Computes k-NN occurrence skewness directly from float64 distance matrix."""
    N = D_mat.shape[0]
    k_eff = min(k, N - 1)
    D_tmp = np.array(D_mat, dtype=np.float64, copy=True)
    np.fill_diagonal(D_tmp, np.inf)
    nn_idx = np.argsort(D_tmp, axis=1, kind="mergesort")[:, :k_eff]
    counts = np.bincount(nn_idx.ravel(), minlength=N)
    return float(skew(counts, bias=True))


def relative_distance_contrast(d_vec):
    """Computes Relative Distance Contrast C = sigma_d / mu_d."""
    mu = float(np.mean(d_vec))
    if mu <= 0.0 or len(d_vec) < 2:
        return 0.0
    return float(np.std(d_vec, ddof=1) / mu)


def closed_form_log_uniform_var(a, b):
    """Proposition 4: Exact Var(ln X) for X ~ U(a, b), kappa = b / a."""
    kappa = float(b) / float(a)
    return 1.0 - (kappa * (np.log(kappa) ** 2)) / ((kappa - 1.0) ** 2)


def summarize_mc(values):
    """Returns (Mean, SD, MCSE, CI95_Low, CI95_High, Valid_T) following ADEMP."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t = int(len(arr))
    if t == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, 0
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if t > 1 else 0.0
    mcse = float(sd / np.sqrt(t)) if t > 1 else 0.0
    return mean, sd, mcse, mean - 1.96 * mcse, mean + 1.96 * mcse, t


def run_precision_self_audit(csv_dir):
    """Executes algebraic and numerical precision checks to machine epsilon."""
    rows = []

    U_pair = np.array([[1.0e8, 1.0, 0.0], [1.0e8, 0.0, 1.0]], dtype=np.float64)
    d_naive = float(pdist(U_pair, metric="cosine")[0])
    d_chord = float(chord_cosine_pdist(U_pair, eps_pad=0.0)[0])
    d_exact = 1.0e-16
    rows.append({
        "Check_ID": "A1_Naive_Cosine_m1e8",
        "Description": "Standard 1 - dot/(||u||||v||) at m=1e8 (catastrophic cancellation)",
        "Theoretical_Target": d_exact,
        "Computed_Value": d_naive,
        "Abs_Error": abs(d_naive - d_exact),
        "Status": "CATASTROPHIC_ZERO_COLLAPSE" if d_naive == 0.0 else "WARN"
    })
    rows.append({
        "Check_ID": "A2_Chord_Cosine_m1e8",
        "Description": "Float64 unit-chord cosine identity 0.5*||u_hat - v_hat||^2 at m=1e8",
        "Theoretical_Target": d_exact,
        "Computed_Value": d_chord,
        "Abs_Error": abs(d_chord - d_exact),
        "Status": "PASS" if abs(d_chord - d_exact) < 1e-28 else "FAIL"
    })

    rng = np.random.default_rng(MASTER_SEED)
    a = rng.exponential(2.0, size=199) ** 2
    b = rng.exponential(4.0, size=199) ** 1.5
    w_dp = exact_h0_wasserstein(a, b)
    w_hu = exact_bipartite_h0_wasserstein_ref(a, b)
    rows.append({
        "Check_ID": "A3_H0_Wasserstein_DP_vs_Hungarian",
        "Description": "1D Prefix-Min DP H0 Wasserstein vs Hungarian linear_sum_assignment (N=200)",
        "Theoretical_Target": w_hu,
        "Computed_Value": w_dp,
        "Abs_Error": abs(w_dp - w_hu),
        "Status": "PASS" if abs(w_dp - w_hu) < 1e-10 else "FAIL"
    })

    X0 = rng.uniform(0.05, 0.95, size=(40, 30))
    Xm = X0.copy()
    Xm[:, :5] *= 1000.0
    g0 = float(exact_h0_deaths_from_pdist(clr_aitchison_pdist(simplex_closure(X0), eps_zero=0.0))[-1])
    gm = float(exact_h0_deaths_from_pdist(clr_aitchison_pdist(simplex_closure(Xm), eps_zero=0.0))[-1])
    rows.append({
        "Check_ID": "A4_Prop3_Aitchison_Hub_Invariance",
        "Description": "Exact invariance of Aitchison MST Chimera Gap under m=1000x hub burst",
        "Theoretical_Target": g0,
        "Computed_Value": gm,
        "Abs_Error": abs(gm - g0),
        "Status": "PASS" if abs(gm - g0) < 1e-12 else "FAIL"
    })

    var_theo = closed_form_log_uniform_var(0.01, 0.20)
    samples_u = rng.uniform(0.01, 0.20, size=2_000_000)
    var_mc = float(np.var(np.log(samples_u), ddof=1))
    rows.append({
        "Check_ID": "A5_Prop4_LogUniform_Variance",
        "Description": "Closed-form Var(ln U(0.01,0.20)) vs 2x10^6 Monte Carlo draw",
        "Theoretical_Target": var_theo,
        "Computed_Value": var_mc,
        "Abs_Error": abs(var_mc - var_theo),
        "Status": "PASS" if abs(var_mc - var_theo) < 2e-3 else "FAIL"
    })

    df_audit = pd.DataFrame(rows)
    df_audit.to_csv(f"{csv_dir}/table_s0_precision_audit.csv", index=False)
    return df_audit
