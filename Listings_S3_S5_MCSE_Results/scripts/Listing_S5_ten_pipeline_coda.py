"""
Listing_S5_ten_pipeline_coda.py
  Part A: 10-Pipeline NLP & Compositional Comparative Benchmark under Moderate
          (D=1,000) and Drastic (D=6,000) Sparse Discrete Count Dilution with
          Correlated Boilerplate Nuisance Hubs.
  Part B: 5-Method CoDA Zero-Imputation Benchmark across D in [100, 25,000]
          (resolving Challenge 1: High-D Uniform Pseudocount Inflation).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, cdist
from scipy.special import rel_entr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import adjusted_rand_score
from joblib import Parallel, delayed

from core_compositional_tda_ext import (
    MASTER_SEED,
    coda_clr_transform,
    exact_h0_deaths_from_pdist,
    exact_h0_wasserstein,
    summarize_mc,
)

N_WORKERS = min(4, max(1, (os.cpu_count() or 2)))


def _generate_discrete_sparse_corpus(N, D, K_topics, rng, include_boilerplate_confounder=True):
    """
    Generates discrete multinomial word-count matrices (95%-99.4% zeros)
    with Zipfian background frequencies, 5 true semantic topics (10 terms/topic),
    and correlated institutional boilerplate hubs orthogonal to true topics.
    """
    ranks = np.arange(1, D + 1, dtype=np.float64)
    base_w = 1.0 / (ranks ** 0.80)
    y_true = np.repeat(np.arange(K_topics, dtype=np.int32), N // K_topics)
    if len(y_true) < N:
        y_true = np.concatenate([y_true, np.zeros(N - len(y_true), dtype=np.int32)])

    Counts = np.zeros((N, D), dtype=np.int32)
    boiler_group = rng.integers(0, 2, size=N)
    doc_lens = rng.integers(160, 380, size=N)

    for i in range(N):
        w = base_w.copy()
        t = y_true[i]
        s_start = 30 + t * 10
        w[s_start : s_start + 10] *= 18.0
        w[:15] *= 25.0
        if include_boilerplate_confounder and boiler_group[i] == 1:
            w[15:30] *= 42.0
        p_doc = w / np.sum(w)
        Counts[i] = rng.multinomial(int(doc_lens[i]), p_doc)

    return Counts, y_true


def _fit_kmedians_l1(X, n_clusters, max_iter=35, seed=42):
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(X.shape[0], size=n_clusters, replace=False)
    centers = X[init_idx].astype(np.float64).copy()
    labels = np.zeros(X.shape[0], dtype=np.int32)
    for _ in range(max_iter):
        dists = cdist(X, centers, metric="cityblock")
        new_lbl = np.argmin(dists, axis=1)
        if np.array_equal(labels, new_lbl):
            break
        labels = new_lbl
        for k in range(n_clusters):
            mask = labels == k
            if np.any(mask):
                centers[k] = np.median(X[mask], axis=0)
    return labels


def _fit_jsd_kmeans(Counts, n_clusters=5, max_iter=25, seed=42):
    rng = np.random.default_rng(seed)
    P_s = np.asarray(Counts, dtype=np.float64) + 1e-12
    P_s /= np.sum(P_s, axis=1, keepdims=True)
    N, D = P_s.shape

    centers = np.empty((n_clusters, D), dtype=np.float64)
    centers[0] = P_s[int(rng.integers(0, N))]
    min_d2 = np.full(N, np.inf, dtype=np.float64)
    for k in range(1, n_clusters):
        m = 0.5 * (P_s + centers[k - 1][None, :])
        d2 = 0.5 * (np.sum(rel_entr(P_s, m), axis=1) + np.sum(rel_entr(centers[k - 1][None, :], m), axis=1))
        min_d2 = np.minimum(min_d2, np.maximum(0.0, d2))
        tot = float(np.sum(min_d2))
        probs = (min_d2 / tot) if tot > 1e-20 else np.full(N, 1.0 / N)
        centers[k] = P_s[int(rng.choice(N, p=probs))]

    labels = np.zeros(N, dtype=np.int32)
    dists = np.empty((N, n_clusters), dtype=np.float64)
    for _ in range(max_iter):
        for k in range(n_clusters):
            m = 0.5 * (P_s + centers[k][None, :])
            dists[:, k] = 0.5 * (np.sum(rel_entr(P_s, m), axis=1) + np.sum(rel_entr(centers[k][None, :], m), axis=1))
        new_lbl = np.argmin(dists, axis=1)
        if np.array_equal(labels, new_lbl):
            break
        labels = new_lbl
        for k in range(n_clusters):
            mask = labels == k
            if np.any(mask):
                centers[k] = np.mean(P_s[mask], axis=0)
    return labels


def _ten_pipeline_single_trial(N, D, K_topics, trial_seed, run_umap=True):
    import umap

    rng = np.random.default_rng(trial_seed)
    Counts, y_true = _generate_discrete_sparse_corpus(N, D, K_topics, rng, True)
    C_f = Counts.astype(np.float64)
    row_tot = np.maximum(np.sum(C_f, axis=1, keepdims=True), 1.0)
    P_rel = C_f / row_tot
    res = {}

    X_bow_l2 = C_f / np.maximum(np.linalg.norm(C_f, axis=1, keepdims=True), 1e-12)
    res["1. Raw BoW + Cosine"] = float(
        adjusted_rand_score(y_true, KMeans(K_topics, n_init=8, random_state=trial_seed).fit_predict(X_bow_l2))
    )

    X_log = np.log1p(C_f)
    X_log_l2 = X_log / np.maximum(np.linalg.norm(X_log, axis=1, keepdims=True), 1e-12)
    res["2. Log1p-TF + Cosine"] = float(
        adjusted_rand_score(y_true, KMeans(K_topics, n_init=8, random_state=trial_seed).fit_predict(X_log_l2))
    )

    df_c = np.sum(Counts > 0, axis=0, keepdims=True)
    idf = np.log((1.0 + N) / (1.0 + df_c)) + 1.0
    X_tfidf = X_log * idf + 1e-12
    X_tfidf_l2 = X_tfidf / np.maximum(np.linalg.norm(X_tfidf, axis=1, keepdims=True), 1e-12)
    res["3. Full TF-IDF + Cosine"] = float(
        adjusted_rand_score(y_true, KMeans(K_topics, n_init=8, random_state=trial_seed).fit_predict(X_tfidf_l2))
    )

    k1, b_bm = 1.5, 0.75
    avgdl = float(np.mean(row_tot))
    idf_bm = np.log((N - df_c + 0.5) / (df_c + 0.5) + 1.0)
    X_bm25 = ((C_f * (k1 + 1.0)) / (C_f + k1 * (1.0 - b_bm + b_bm * (row_tot / avgdl)))) * idf_bm
    X_bm25_l2 = X_bm25 / np.maximum(np.linalg.norm(X_bm25, axis=1, keepdims=True), 1e-12)
    res["4. Okapi BM25 + Cosine"] = float(
        adjusted_rand_score(y_true, KMeans(K_topics, n_init=8, random_state=trial_seed).fit_predict(X_bm25_l2))
    )

    res["5. L1 Simplex k-medians"] = float(
        adjusted_rand_score(y_true, _fit_kmedians_l1(P_rel, K_topics, seed=trial_seed))
    )

    X_hel = np.sqrt(P_rel)
    res["6. Hellinger + k-means++"] = float(
        adjusted_rand_score(y_true, KMeans(K_topics, n_init=8, random_state=trial_seed).fit_predict(X_hel))
    )

    res["7. Jensen-Shannon (JSD)"] = float(
        adjusted_rand_score(y_true, _fit_jsd_kmeans(Counts, K_topics, seed=trial_seed))
    )

    if run_umap:
        emb_u = umap.UMAP(n_components=2, metric="cosine", random_state=trial_seed).fit_transform(X_tfidf_l2)
        res["8. TF-IDF Cosine UMAP"] = float(
            adjusted_rand_score(y_true, KMeans(K_topics, n_init=8, random_state=trial_seed).fit_predict(emb_u))
        )
    else:
        res["8. TF-IDF Cosine UMAP"] = np.nan

    X_lsa = TruncatedSVD(n_components=K_topics, random_state=trial_seed).fit_transform(C_f)
    X_lsa_l2 = X_lsa / np.maximum(np.linalg.norm(X_lsa, axis=1, keepdims=True), 1e-12)
    res["9. Blind LSA (SVD, Unscreened)"] = float(
        adjusted_rand_score(y_true, KMeans(K_topics, n_init=8, random_state=trial_seed).fit_predict(X_lsa_l2))
    )

    doc_freq = np.mean(Counts > 0, axis=0)
    scr_mask = doc_freq < 0.35
    C_scr = Counts[:, scr_mask] if np.sum(scr_mask) >= K_topics * 3 else Counts
    clr_gbm = coda_clr_transform(C_scr, method="gbm_bayes")
    Z_coda = PCA(n_components=K_topics, svd_solver="randomized", random_state=trial_seed).fit_transform(clr_gbm)
    res["10. Screened CoDA GBM-CLR"] = float(
        adjusted_rand_score(y_true, KMeans(K_topics, n_init=8, random_state=trial_seed).fit_predict(Z_coda))
    )

    return res


def _coda_zero_imputation_trial(N, D, K_topics, seed_seq):
    """Evaluates W_H0 hub-drift stability and sparse count topic ARI across 5 CoDA zero methods."""
    rng = np.random.default_rng(seed_seq)
    ranks = np.arange(1, D + 1, dtype=np.float64)
    base_w = 1.0 / (ranks ** 0.85)
    p0 = base_w / np.sum(base_w)
    pm = base_w.copy()
    pm[: max(2, int(D * 0.05))] *= 30.0
    pm /= np.sum(pm)

    doc_lens = rng.integers(100, 220, size=N)
    C0 = np.vstack([rng.multinomial(int(L_i), p0) for L_i in doc_lens])
    Cm = np.vstack([rng.multinomial(int(L_i), pm) for L_i in doc_lens])
    zero_pct = float(np.mean(Cm == 0) * 100.0)

    C_top, y_top = _generate_discrete_sparse_corpus(N, D, K_topics, rng, include_boilerplate_confounder=False)

    methods = ["uniform_1e10", "adaptive_eps", "mult_uniform", "rclr", "gbm_bayes"]
    out = []
    for mth in methods:
        clr0 = coda_clr_transform(C0, method=mth)
        clrm = coda_clr_transform(Cm, method=mth)
        h0_0 = exact_h0_deaths_from_pdist(pdist(clr0, metric="euclidean"))
        h0_m = exact_h0_deaths_from_pdist(pdist(clrm, metric="euclidean"))
        w_h0_raw = exact_h0_wasserstein(h0_0, h0_m)
        rel_drift = w_h0_raw / max(float(np.sum(h0_0)), 1e-12)

        clr_t = coda_clr_transform(C_top, method=mth)
        Z_t = PCA(n_components=K_topics, svd_solver="randomized", random_state=MASTER_SEED).fit_transform(clr_t)
        ari_t = float(adjusted_rand_score(y_top, KMeans(K_topics, n_init=8, random_state=MASTER_SEED).fit_predict(Z_t)))
        out.append((mth, zero_pct, w_h0_raw, rel_drift, ari_t))
    return out


def run_listing_s5(csv_dir, fig_dir, N_bench=300, T_bench=40, T_umap_sub=15, T_coda=30, resume=True):
    f_s5a = f"{csv_dir}/table_s5a_ten_pipeline_nlp_benchmark.csv"
    f_s5b = f"{csv_dir}/table_s5b_coda_zero_imputation_benchmark.csv"

    if resume and os.path.exists(f_s5a):
        print("  -> [Listing S5 Part A] Found cached table_s5a_ten_pipeline_nlp_benchmark.csv; reusing.")
        df_s5a = pd.read_csv(f_s5a)
    else:
        print("  -> [Listing S5 Part A] Running 10-Pipeline NLP Benchmark (D=1,000 Moderate & D=6,000 Drastic)...")
        regimes = [("Moderate_D1000", 1000), ("Drastic_D6000", 6000)]
        store = {}
        for reg_name, D_val in regimes:
            t_eff = T_bench if D_val <= 1000 else max(20, T_bench // 2)
            non_umap_recs = Parallel(n_jobs=N_WORKERS)(
                delayed(_ten_pipeline_single_trial)(N_bench, D_val, 5, MASTER_SEED + D_val + t, False)
                for t in range(t_eff)
            )
            df_nu = pd.DataFrame(non_umap_recs)

            umap_vals = []
            for t in range(min(T_umap_sub, t_eff)):
                r_u = _ten_pipeline_single_trial(N_bench, D_val, 5, MASTER_SEED + D_val + t, True)
                umap_vals.append(r_u["8. TF-IDF Cosine UMAP"])
            store[reg_name] = (df_nu, np.array(umap_vals))
            print(f"     Completed 10-Pipeline Benchmark for {reg_name} (t={t_eff}).")

        pipeline_order = [
            "1. Raw BoW + Cosine",
            "2. Log1p-TF + Cosine",
            "3. Full TF-IDF + Cosine",
            "4. Okapi BM25 + Cosine",
            "5. L1 Simplex k-medians",
            "6. Hellinger + k-means++",
            "7. Jensen-Shannon (JSD)",
            "8. TF-IDF Cosine UMAP",
            "9. Blind LSA (SVD, Unscreened)",
            "10. Screened CoDA GBM-CLR",
        ]
        s5a_rows = []
        for p_name in pipeline_order:
            df_m, u_m = store["Moderate_D1000"]
            df_d, u_d = store["Drastic_D6000"]
            vals_m = u_m if "UMAP" in p_name else df_m[p_name].to_numpy()
            vals_d = u_d if "UMAP" in p_name else df_d[p_name].to_numpy()
            mm, _, mm_mcse, _, _, tm = summarize_mc(vals_m)
            md, _, md_mcse, _, _, td = summarize_mc(vals_d)
            s5a_rows.append({
                "Pipeline": p_name,
                "Moderate_D1000_ARI_Mean": mm,
                "Moderate_D1000_MCSE": mm_mcse,
                "Moderate_T": tm,
                "Drastic_D6000_ARI_Mean": md,
                "Drastic_D6000_MCSE": md_mcse,
                "Drastic_T": td,
            })
        df_s5a = pd.DataFrame(s5a_rows)
        df_s5a.to_csv(f_s5a, index=False)

    if resume and os.path.exists(f_s5b):
        print("  -> [Listing S5 Part B] Found cached table_s5b_coda_zero_imputation_benchmark.csv; reusing.")
        df_s5b = pd.read_csv(f_s5b)
    else:
        print("  -> [Listing S5 Part B] Running 5-Method CoDA Zero-Imputation Benchmark (Challenge 1)...")
        dims_coda = [100, 500, 2000, 10000, 25000]
        s5b_rows = []
        for d_idx, D_c in enumerate(dims_coda):
            t_eff = T_coda if D_c <= 2000 else max(15, T_coda // 2)
            n_jobs_eff = N_WORKERS if D_c <= 2000 else min(2, N_WORKERS)
            seeds_c = [
                np.random.SeedSequence([MASTER_SEED, 5002, d_idx, int(D_c), t])
                for t in range(t_eff)
            ]
            trial_outs = Parallel(n_jobs=n_jobs_eff)(
                delayed(_coda_zero_imputation_trial)(150, D_c, 5, s) for s in seeds_c
            )
            by_mth = {}
            for t_list in trial_outs:
                for mth, z_pct, w_raw, r_dr, ari_v in t_list:
                    by_mth.setdefault(mth, []).append([z_pct, w_raw, r_dr, ari_v])

            for mth, mat in by_mth.items():
                arr = np.array(mat, dtype=np.float64)
                wm, _, w_mcse, _, _, _ = summarize_mc(arr[:, 1])
                rm, _, r_mcse, _, _, _ = summarize_mc(arr[:, 2])
                am, _, a_mcse, _, _, _ = summarize_mc(arr[:, 3])
                s5b_rows.append({
                    "Dimensions_D": D_c,
                    "Zero_Imputation_Method": mth,
                    "Mean_Zero_Sparsity_Pct": float(np.mean(arr[:, 0])),
                    "Replications_T": t_eff,
                    "W_H0_Raw_Drift_Mean": wm,
                    "W_H0_Raw_Drift_MCSE": w_mcse,
                    "Relative_H0_Drift_Mean": rm,
                    "Relative_H0_Drift_MCSE": r_mcse,
                    "Subspace_Topic_ARI_Mean": am,
                    "Subspace_Topic_ARI_MCSE": a_mcse,
                })
            print(f"     Completed CoDA Zero-Imputation at D={D_c:5d} (zeros ~{np.mean(arr[:,0]):.1f}%).")

        df_s5b = pd.DataFrame(s5b_rows)
        df_s5b.to_csv(f_s5b, index=False)

    # --- Plot Figure S5 ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))
    fig.suptitle(
        "Listing S5: 10-Pipeline NLP Comparative Benchmark & CoDA Zero-Imputation Resolution of Challenge 1",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0]
    y_pos = np.arange(len(df_s5a))
    h = 0.36
    ax.barh(
        y_pos + h / 2, df_s5a["Moderate_D1000_ARI_Mean"], height=h,
        xerr=1.96 * df_s5a["Moderate_D1000_MCSE"], color="#0072B2", capsize=2, label="Moderate ($D=1,000$)"
    )
    ax.barh(
        y_pos - h / 2, df_s5a["Drastic_D6000_ARI_Mean"], height=h,
        xerr=1.96 * df_s5a["Drastic_D6000_MCSE"], color="#D55E00", capsize=2, label="Drastic ($D=6,000$)"
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_s5a["Pipeline"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.05, 1.08)
    ax.set_xlabel("Topic Recovery (Mean ARI $\\pm 1.96$ MCSE)")
    ax.set_title("(a) 10-Pipeline Benchmark Under Correlated Hubs")
    ax.grid(True, axis="x", ls="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    m_styles = [
        ("uniform_1e10", "#D55E00", "o", "Uniform $\\epsilon=10^{-10}$ (Inflated)"),
        ("adaptive_eps", "#E69F00", "s", "Adaptive $\\epsilon=1/(10D)$"),
        ("mult_uniform", "#CC79A7", "^", "Multiplicative Replacement"),
        ("rclr", "#009E73", "D", "Robust CLR (Non-Zero Support)"),
        ("gbm_bayes", "#0072B2", "*", "Empirical-Bayes GBM-CLR"),
    ]
    for mth, col, mk, lbl in m_styles:
        sm = df_s5b[df_s5b["Zero_Imputation_Method"] == mth]
        ax.errorbar(
            sm["Dimensions_D"], sm["Relative_H0_Drift_Mean"], yerr=1.96 * sm["Relative_H0_Drift_MCSE"],
            fmt=f"{mk}-", color=col, lw=2.0, capsize=3, label=lbl
        )
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary Dimensionality $D$ (up to 99.4% Zeros)")
    ax.set_ylabel("Normalized $H_0$ Scale Drift ($W_{H_0} / \\sum d_{\\mathrm{MST}}$)")
    ax.set_title("(b) Resolution of High-$D$ Pseudocount Drift")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=7.8)

    ax = axes[2]
    for mth, col, mk, lbl in m_styles:
        sm = df_s5b[df_s5b["Zero_Imputation_Method"] == mth]
        ax.errorbar(
            sm["Dimensions_D"], sm["Subspace_Topic_ARI_Mean"], yerr=1.96 * sm["Subspace_Topic_ARI_MCSE"],
            fmt=f"{mk}-", color=col, lw=2.0, capsize=3, label=lbl
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("5-Topic Recovery in Discrete Sparse Counts (ARI)")
    ax.set_title("(c) Sparse Count Topic Recovery by Zero Protocol")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="lower left")

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s5_ten_pipeline_coda_benchmark.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s5_ten_pipeline_coda_benchmark.pdf")
    plt.close(fig)

    return df_s5a, df_s5b
