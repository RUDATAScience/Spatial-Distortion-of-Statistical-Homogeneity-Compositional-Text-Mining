"""
Listing_S1_truncation_smoothing.py
Multi-Trial MCSE Evaluation of Hypothesis 4 (Scale-Free Fractal Invariance under
Top-p Frequency Truncation across p and Zipf alpha) and Validation 1 (Failure of
Univariate Smoothing Heuristics vs. Aitchison TDA Chimera Gap Auditing).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from joblib import Parallel, delayed

from core_compositional_tda import (
    MASTER_SEED,
    simplex_closure,
    chord_cosine_pdist,
    clr_aitchison_pdist,
    exact_h0_deaths_from_pdist,
    exact_h0_wasserstein,
    hubness_skewness_from_dist,
    closed_form_log_uniform_var,
    summarize_mc,
)


def _h4_truncation_single_trial(N, D, cutoff_p, alpha_zipf, beta_skew, seed_seq):
    rng = np.random.default_rng(seed_seq)
    cut_idx = max(1, int(D * cutoff_p))
    X_base = rng.uniform(0.0, 0.2, size=(N, D))
    ranks = np.arange(1, D + 1, dtype=np.float64)
    weights = 1.0 + beta_skew / (ranks ** alpha_zipf)
    X_skew = X_base * weights

    Xb_cut = simplex_closure(X_base[:, cut_idx:])
    Xs_cut = simplex_closure(X_skew[:, cut_idx:])

    db_cut = chord_cosine_pdist(Xb_cut)
    ds_cut = chord_cosine_pdist(Xs_cut)

    w_h0_post = exact_h0_wasserstein(
        exact_h0_deaths_from_pdist(db_cut),
        exact_h0_deaths_from_pdist(ds_cut),
    )
    hub_b = hubness_skewness_from_dist(squareform(db_cut), k=15)
    hub_s = hubness_skewness_from_dist(squareform(ds_cut), k=15)
    emp_dom_ratio = float(weights[cut_idx] / weights[-1])
    return [hub_b, hub_s, w_h0_post, emp_dom_ratio]


def _apply_smoother(X_skewed, method):
    if method == "Unsmoothed":
        return X_skewed.copy()
    elif method == "Log1p":
        return np.log1p(X_skewed)
    elif method == "Sqrt_Hellinger":
        return np.sqrt(np.maximum(X_skewed, 0.0))
    elif method == "Sublinear_TFIDF":
        tf_sub = np.log1p(X_skewed)
        df_proxy = np.sum(X_skewed > np.percentile(X_skewed, 25, axis=0, keepdims=True), axis=0)
        idf = np.log((1.0 + X_skewed.shape[0]) / (1.0 + df_proxy)) + 1.0
        return tf_sub * idf[None, :]
    raise ValueError(f"Unknown smoother: {method}")


def _val1_tda_single_trial(N_per_grp, D, step_idx, smoother, seed_seq):
    rng = np.random.default_rng(seed_seq)
    X_A = rng.uniform(0.01, 0.20, size=(N_per_grp, D))
    X_B = rng.uniform(0.70, 0.90, size=(N_per_grp, D))
    X_raw = np.vstack([X_A, X_B])

    ranks = np.arange(1, D + 1, dtype=np.float64)
    base_skew = 10.0 + (step_idx + 1) * 5.0
    zipf_mult = 1.0 + base_skew / (ranks ** 0.8)
    X_skewed = X_raw * zipf_mult

    X_sm = _apply_smoother(X_skewed, smoother)
    X_simp = simplex_closure(X_sm)

    d_ait = clr_aitchison_pdist(X_simp)
    chimera_gap = float(exact_h0_deaths_from_pdist(d_ait)[-1])
    return chimera_gap


def _val1_umap_single_trial(N_per_grp, D, step_idx, smoother, seed_seq, umap_seed):
    import umap

    rng = np.random.default_rng(seed_seq)
    X_A = rng.uniform(0.01, 0.20, size=(N_per_grp, D))
    X_B = rng.uniform(0.70, 0.90, size=(N_per_grp, D))
    X_raw = np.vstack([X_A, X_B])
    y_true = np.array([0] * N_per_grp + [1] * N_per_grp)

    ranks = np.arange(1, D + 1, dtype=np.float64)
    base_skew = 10.0 + (step_idx + 1) * 5.0
    zipf_mult = 1.0 + base_skew / (ranks ** 0.8)
    X_skewed = X_raw * zipf_mult

    X_sm = _apply_smoother(X_skewed, smoother)
    X_simp = simplex_closure(X_sm)

    D_cos_mat = squareform(chord_cosine_pdist(X_simp))
    emb = umap.UMAP(n_components=2, metric="precomputed", random_state=umap_seed).fit_transform(D_cos_mat)

    c_A = np.mean(emb[:N_per_grp], axis=0)
    c_B = np.mean(emb[N_per_grp:], axis=0)
    vis_dist = float(np.linalg.norm(c_A - c_B))

    lbl_umap = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=umap_seed).fit_predict(emb)
    ari_umap = float(adjusted_rand_score(y_true, lbl_umap))
    return [vis_dist, ari_umap]


def run_listing_s1(csv_dir, fig_dir, N=200, T_h4=60, T_tda=80, T_umap=20, resume=True):
    f_h4 = f"{csv_dir}/table_s1a_h4_fractal_truncation_mcse.csv"
    f_v1 = f"{csv_dir}/table_s1b_val1_smoothing_chimera_mcse.csv"
    dims_h4 = [50, 500, 5000, 25000]
    cutoffs = [0.01, 0.05, 0.10, 0.20]
    alphas = [0.5, 0.8, 1.0]
    dims_v1 = [10, 50, 500, 5000, 25000]
    smoothers = ["Unsmoothed", "Log1p", "Sqrt_Hellinger", "Sublinear_TFIDF"]

    if resume and os.path.exists(f_h4):
        print("  -> [Listing S1] Found cached table_s1a_h4_fractal_truncation_mcse.csv; reusing.")
        df_h4 = pd.read_csv(f_h4)
    else:
        print("  -> [Listing S1] Running H4 Top-p Truncation Fractal Invariance Grid...")
        h4_rows = []
        for d_idx, D in enumerate(dims_h4):
            t_eff = T_h4 if D <= 5000 else max(30, T_h4 // 2)
            beta_skew = 15.0 + d_idx * 5.0
            for p_idx, p_cut in enumerate(cutoffs):
                for a_idx, alpha in enumerate(alphas):
                    if p_cut != 0.05 and alpha != 0.5:
                        continue
                    seeds = [
                        np.random.SeedSequence([MASTER_SEED, 200, d_idx, p_idx, a_idx, t])
                        for t in range(t_eff)
                    ]
                    res = np.array(
                        Parallel(n_jobs=-1)(
                            delayed(_h4_truncation_single_trial)(N, D, p_cut, alpha, beta_skew, s)
                            for s in seeds
                        )
                    )
                    hb_m, _, hb_mcse, _, _, _ = summarize_mc(res[:, 0])
                    hs_m, hs_sd, hs_mcse, hs_lo, hs_hi, _ = summarize_mc(res[:, 1])
                    wh0_m, _, wh0_mcse, _, _, _ = summarize_mc(res[:, 2])
                    theo_lim = p_cut ** (-alpha)

                    h4_rows.append({
                        "Original_Dim_D": D,
                        "Remaining_Dim": D - max(1, int(D * p_cut)),
                        "Cutoff_Ratio_p": p_cut,
                        "Zipf_Alpha": alpha,
                        "Asymptotic_Limit_p_neg_alpha": theo_lim,
                        "Finite_Beta_Dom_Ratio": float(np.mean(res[:, 3])),
                        "Replications_T": t_eff,
                        "Residual_Hubness_Base_Mean": hb_m,
                        "Residual_Hubness_Skew_Mean": hs_m,
                        "Residual_Hubness_Skew_SD": hs_sd,
                        "Residual_Hubness_Skew_MCSE": hs_mcse,
                        "Residual_Hubness_CI95_Low": hs_lo,
                        "Residual_Hubness_CI95_High": hs_hi,
                        "PostCutoff_WH0_Mean": wh0_m,
                        "PostCutoff_WH0_MCSE": wh0_mcse,
                    })
        df_h4 = pd.DataFrame(h4_rows)
        df_h4.to_csv(f_h4, index=False)

    if resume and os.path.exists(f_v1):
        print("  -> [Listing S1] Found cached table_s1b_val1_smoothing_chimera_mcse.csv; reusing.")
        df_v1 = pd.read_csv(f_v1)
    else:
        print("  -> [Listing S1] Running Validation 1 Smoothing Benchmark (4 Pipelines x 5 Scales)...")
        N_grp = N // 2
        sig_A2 = closed_form_log_uniform_var(0.01, 0.20)
        sig_B2 = closed_form_log_uniform_var(0.70, 0.90)
        c_asymp = np.sqrt(sig_A2 + sig_B2)

        v1_rows = []
        for s_idx, sm_name in enumerate(smoothers):
            for d_idx, D in enumerate(dims_v1):
                t_tda_eff = T_tda if D <= 5000 else max(35, T_tda // 2)
                seeds_tda = [
                    np.random.SeedSequence([MASTER_SEED, 210, s_idx, d_idx, t])
                    for t in range(t_tda_eff)
                ]
                gaps = np.array(
                    Parallel(n_jobs=-1)(
                        delayed(_val1_tda_single_trial)(N_grp, D, d_idx, sm_name, s)
                        for s in seeds_tda
                    )
                )

                umap_res = []
                for t in range(T_umap):
                    su = np.random.SeedSequence([MASTER_SEED, 211, s_idx, d_idx, t])
                    umap_res.append(_val1_umap_single_trial(N_grp, D, d_idx, sm_name, su, MASTER_SEED + t))
                umap_res = np.array(umap_res)

                gap_m, gap_sd, gap_mcse, gap_lo, gap_hi, _ = summarize_mc(gaps)
                vd_m, _, vd_mcse, _, _, _ = summarize_mc(umap_res[:, 0])
                ari_m, _, ari_mcse, _, _, _ = summarize_mc(umap_res[:, 1])

                v1_rows.append({
                    "Smoothing_Pipeline": sm_name,
                    "Dimensions_D": D,
                    "T_TDA": t_tda_eff,
                    "T_UMAP": T_umap,
                    "UMAP_Centroid_Dist_Mean": vd_m,
                    "UMAP_Centroid_Dist_MCSE": vd_mcse,
                    "UMAP_KMeans_ARI_Mean": ari_m,
                    "UMAP_KMeans_ARI_MCSE": ari_mcse,
                    "TDA_Chimera_Gap_Mean": gap_m,
                    "TDA_Chimera_Gap_SD": gap_sd,
                    "TDA_Chimera_Gap_MCSE": gap_mcse,
                    "TDA_Chimera_Gap_CI95_Low": gap_lo,
                    "TDA_Chimera_Gap_CI95_High": gap_hi,
                    "ClosedForm_Unsmoothed_Theory": c_asymp * np.sqrt(D),
                    "Normalized_Gap_Over_SqrtD": gap_m / np.sqrt(D),
                })
            print(f"     Smoother [{sm_name:15s}] completed up to D={dims_v1[-1]}.")

        df_v1 = pd.DataFrame(v1_rows)
        df_v1.to_csv(f_v1, index=False)

    # --- Plot Figure S1_1: H4 Fractal Truncation & Smoothing Failure ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Listing S1: Fractal Ineffectiveness of Top-p Cutoff (H4) & Smoothing Heuristics (Val. 1)",
        fontsize=13,
        fontweight="bold",
    )

    ax = axes[0, 0]
    sub_a05 = df_h4[df_h4["Zipf_Alpha"] == 0.5]
    for p_cut, col, mk in zip(cutoffs, ["#D55E00", "#0072B2", "#009E73", "#CC79A7"], ["o", "s", "^", "D"]):
        sp = sub_a05[sub_a05["Cutoff_Ratio_p"] == p_cut]
        ax.errorbar(
            sp["Original_Dim_D"], sp["Residual_Hubness_Skew_Mean"],
            yerr=1.96 * sp["Residual_Hubness_Skew_MCSE"],
            fmt=f"{mk}-", color=col, lw=2.0, capsize=3,
            label=f"Top-{int(p_cut*100)}% Cut ($p^{{-0.5}}={p_cut**(-0.5):.2f}\\times$)"
        )
    ax.set_xscale("log")
    ax.set_xlabel("Original Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("Residual Hubness Skewness ($k=15$)")
    ax.set_title("(a) H4: Persistent Residual Hubness Across Cutoff Ratios $p$")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    sub_p05 = df_h4[df_h4["Cutoff_Ratio_p"] == 0.05]
    for alpha, col, mk in zip(alphas, ["#0072B2", "#E69F00", "#D55E00"], ["o", "s", "^"]):
        sa = sub_p05[sub_p05["Zipf_Alpha"] == alpha]
        ax.errorbar(
            sa["Original_Dim_D"], sa["PostCutoff_WH0_Mean"],
            yerr=1.96 * sa["PostCutoff_WH0_MCSE"],
            fmt=f"{mk}-", color=col, lw=2.0, capsize=3,
            label=f"Zipf $\\alpha={alpha}$ (Lead Ratio $20^{{{alpha}}}={20**alpha:.2f}\\times$)"
        )
    ax.set_xscale("log")
    ax.set_xlabel("Original Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("Post-Cutoff Topological Deviation $W_{H_0}$")
    ax.set_title("(b) H4: Post-Cutoff Topological Collapse (Top-5% Removed)")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    for sm, col, mk in zip(smoothers, ["#D55E00", "#0072B2", "#009E73", "#CC79A7"], ["o", "s", "^", "D"]):
        ss = df_v1[df_v1["Smoothing_Pipeline"] == sm]
        ax.errorbar(
            ss["Dimensions_D"], ss["UMAP_Centroid_Dist_Mean"],
            yerr=1.96 * ss["UMAP_Centroid_Dist_MCSE"],
            fmt=f"{mk}-", color=col, lw=2.0, capsize=3, label=sm
        )
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("UMAP Visual Centroid Distance")
    ax.set_title("(c) Val. 1: Chimera Centroid Collapse Across Smoothers")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    for sm, col, mk in zip(smoothers, ["#D55E00", "#0072B2", "#009E73", "#CC79A7"], ["o", "s", "^", "D"]):
        ss = df_v1[df_v1["Smoothing_Pipeline"] == sm]
        ax.errorbar(
            ss["Dimensions_D"], ss["TDA_Chimera_Gap_Mean"],
            yerr=1.96 * ss["TDA_Chimera_Gap_MCSE"],
            fmt=f"{mk}-", color=col, lw=2.0, capsize=3, label=f"TDA $\\Gamma_C$: {sm}"
        )
    s_ref = df_v1[df_v1["Smoothing_Pipeline"] == "Unsmoothed"]
    ax.plot(
        s_ref["Dimensions_D"], s_ref["ClosedForm_Unsmoothed_Theory"],
        "k--", lw=1.6, label="Prop. 4 Theory $0.7128\\sqrt{D}$"
    )
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("Aitchison TDA Chimera Gap ($\\Gamma_C$)")
    ax.set_title("(d) Val. 1: Monotonic Divergence of TDA Chimera Gap")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s1_truncation_smoothing_mcse.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s1_truncation_smoothing_mcse.pdf")
    plt.close(fig)

    return df_h4, df_v1
