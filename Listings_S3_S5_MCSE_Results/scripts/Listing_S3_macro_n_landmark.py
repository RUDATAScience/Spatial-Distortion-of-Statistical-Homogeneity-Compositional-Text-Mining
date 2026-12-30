"""
Listing_S3_macro_n_landmark.py
  Part A: Macroscopic Sample-Size N Scaling (N in [200, 50,000]) with Sequential
          MCSE <= 0.015 Stopping Protocol (proving Cosine Chimera Invariance to N).
  Part B: Scalable Voronoi-Refined MaxMin Landmark TDA vs. Random Subsampling vs.
          Exact Dense Kruskal MST across N in [400, 25,000] (resolving Challenge 2).
"""

import os
import gc
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from core_compositional_tda_ext import (
    MASTER_SEED,
    subsampled_cosine_contrast,
    fast_maxmin_tda_gap,
    summarize_mc,
)


def _generate_macro_topic_corpus(N, D, K_topics, rng):
    """Generates sparse Zipfian topic compositions with shared high-variance hubs."""
    y_true = rng.integers(0, K_topics, size=N, dtype=np.int32)
    hub_dims = max(5, int(D * 0.03))
    sig_per_topic = 10

    X = rng.uniform(0.01, 0.20, size=(N, D)).astype(np.float32)
    for k in range(K_topics):
        mask = y_true == k
        if np.any(mask):
            c_start = hub_dims + k * sig_per_topic
            X[mask, c_start : c_start + sig_per_topic] *= 10.0

    ranks_h = np.arange(1, hub_dims + 1, dtype=np.float32)
    X[:, :hub_dims] *= (120.0 / (ranks_h ** 0.5))[None, :]
    X /= np.maximum(np.sum(X, axis=1, keepdims=True), 1e-20)
    return X, y_true


def run_listing_s3(
    csv_dir,
    fig_dir,
    sample_sizes=(200, 1000, 5000, 20000, 50000),
    n_scales_b=(400, 1000, 2500, 5000, 10000, 25000),
    min_trials=20,
    max_trials=40,
    T_landmark=20,
    resume=True,
):
    f_s3a = f"{csv_dir}/table_s3a_macro_n_invariance_mcse.csv"
    f_s3b = f"{csv_dir}/table_s3b_landmark_tda_scalability.csv"

    if resume and os.path.exists(f_s3a):
        print("  -> [Listing S3 Part A] Found cached table_s3a_macro_n_invariance_mcse.csv; reusing.")
        df_s3a = pd.read_csv(f_s3a)
    else:
        print("  -> [Listing S3 Part A] Running Macroscopic Sample-Size N Scaling (up to N=50,000)...")
        D_fixed = 1500
        topic_counts = [5, 10]
        mcse_target = 0.015
        s3a_rows = []

        for K_top in topic_counts:
            for N_samp in sample_sizes:
                cos_aris, coda_aris, contrasts = [], [], []
                t = 0
                while t < max_trials:
                    ss = np.random.SeedSequence([MASTER_SEED, 3001, K_top, int(N_samp), t])
                    rng = np.random.default_rng(ss)
                    X_simp, y_true = _generate_macro_topic_corpus(int(N_samp), D_fixed, K_top, rng)

                    if t < min(10, min_trials):
                        contrasts.append(subsampled_cosine_contrast(X_simp, max_sub=1200, seed=MASTER_SEED + t))

                    norms = np.maximum(np.linalg.norm(X_simp, axis=1, keepdims=True), 1e-12)
                    X_l2 = X_simp / norms
                    km_cos = MiniBatchKMeans(
                        n_clusters=K_top,
                        batch_size=min(2048, int(N_samp)),
                        n_init=3,
                        random_state=MASTER_SEED + t,
                    )
                    cos_aris.append(float(adjusted_rand_score(y_true, km_cos.fit_predict(X_l2))))
                    del X_l2

                    L_clr = np.log(X_simp.astype(np.float64) + 1e-9)
                    L_clr -= np.mean(L_clr, axis=1, keepdims=True)
                    Z_pca = PCA(
                        n_components=K_top, svd_solver="randomized", random_state=MASTER_SEED + t
                    ).fit_transform(L_clr)
                    km_coda = MiniBatchKMeans(
                        n_clusters=K_top,
                        batch_size=min(2048, int(N_samp)),
                        n_init=3,
                        random_state=MASTER_SEED + t,
                    )
                    coda_aris.append(float(adjusted_rand_score(y_true, km_coda.fit_predict(Z_pca))))

                    del X_simp, L_clr, Z_pca
                    gc.collect()
                    t += 1

                    if t >= min_trials:
                        cur_mcse = float(np.std(cos_aris, ddof=1) / np.sqrt(t))
                        if cur_mcse <= mcse_target:
                            break

                ca_m, _, ca_mcse, _, _, _ = summarize_mc(cos_aris)
                aa_m, _, aa_mcse, _, _, _ = summarize_mc(coda_aris)
                cc_m = float(np.mean(contrasts))
                s3a_rows.append({
                    "Topics_K": K_top,
                    "Sample_Size_N": int(N_samp),
                    "Dimensions_D": D_fixed,
                    "Cosine_Contrast_Mean": cc_m,
                    "Cosine_ARI_Mean": ca_m,
                    "Cosine_ARI_MCSE": ca_mcse,
                    "CoDA_Subspace_ARI_Mean": aa_m,
                    "CoDA_Subspace_ARI_MCSE": aa_mcse,
                    "Replications_Executed": t,
                    "MCSE_Target_Met": bool(ca_mcse <= mcse_target),
                })
                print(
                    f"     K={K_top:2d}, N={int(N_samp):5d} (t={t:2d}): Contrast={cc_m:.3f} | "
                    f"Cos_ARI={ca_m:.4f}±{ca_mcse:.4f} | CoDA_ARI={aa_m:.4f}±{aa_mcse:.4f}"
                )

        df_s3a = pd.DataFrame(s3a_rows)
        df_s3a.to_csv(f_s3a, index=False)

    if resume and os.path.exists(f_s3b):
        print("  -> [Listing S3 Part B] Found cached table_s3b_landmark_tda_scalability.csv; reusing.")
        df_s3b = pd.read_csv(f_s3b)
    else:
        print("  -> [Listing S3 Part B] Running Scalable Voronoi-MaxMin Landmark TDA Benchmark...")
        D_b = 500
        L_sub = 120
        s3b_rows = []

        for N_b in n_scales_b:
            N_b = int(N_b)
            n_min = max(4, int(N_b * 0.005))
            n_maj = N_b - n_min
            hub_d = int(D_b * 0.05)
            sig_d = int(D_b * 0.15)

            ex_gaps, ex_times = [], []
            rnd_gaps, rnd_caps, rnd_errs = [], [], []
            mm_raw_gaps, mm_vor_gaps, mm_caps, mm_errs, mm_times = [], [], [], [], []

            t_eff = T_landmark if N_b <= 10000 else max(10, T_landmark // 2)
            for t in range(t_eff):
                ss = np.random.SeedSequence([MASTER_SEED, 3002, N_b, t])
                rng = np.random.default_rng(ss)

                X_maj = rng.uniform(0.01, 0.20, size=(n_maj, D_b))
                X_min = rng.uniform(0.01, 0.20, size=(n_min, D_b))
                X_min[:, hub_d : hub_d + sig_d] *= np.exp(3.5)
                X_all = np.vstack([X_maj, X_min])
                X_all[:, :hub_d] *= 150.0
                X_all /= np.sum(X_all, axis=1, keepdims=True)
                L_log = np.log(X_all + 1e-10)
                CLR = L_log - np.mean(L_log, axis=1, keepdims=True)
                del X_maj, X_min, X_all, L_log

                if N_b <= 5000 and (N_b <= 2500 or t < 5):
                    t0 = time.perf_counter()
                    g_ex = float(np.max(linkage(pdist(CLR, metric="euclidean"), method="single")[:, 2]))
                    ex_times.append((time.perf_counter() - t0) * 1000.0)
                    ex_gaps.append(g_ex)
                else:
                    g_ex = float(np.mean(ex_gaps)) if len(ex_gaps) > 0 else np.nan

                r_idx = rng.choice(N_b, size=min(L_sub, N_b), replace=False)
                rnd_caps.append(int(np.any(r_idx >= n_maj)))
                g_rnd = float(np.max(linkage(pdist(CLR[r_idx], metric="euclidean"), method="single")[:, 2]))
                rnd_gaps.append(g_rnd)
                if np.isfinite(g_ex) and g_ex > 0:
                    rnd_errs.append(abs(g_rnd - g_ex) / g_ex * 100.0)

                _, g_raw = fast_maxmin_tda_gap(CLR, L=L_sub, seed=MASTER_SEED + t, refine_bridge=False)
                t0 = time.perf_counter()
                lm_idx, g_vor = fast_maxmin_tda_gap(CLR, L=L_sub, seed=MASTER_SEED + t, refine_bridge=True)
                mm_times.append((time.perf_counter() - t0) * 1000.0)

                mm_raw_gaps.append(g_raw)
                mm_vor_gaps.append(g_vor)
                mm_caps.append(int(np.any(lm_idx >= n_maj)))
                if np.isfinite(g_ex) and g_ex > 0:
                    mm_errs.append(abs(g_vor - g_ex) / g_ex * 100.0)

                del CLR
                gc.collect()

            exact_mem_mb = (N_b * (N_b - 1) / 2.0 * 8.0) / (1024.0 ** 2)
            mm_mem_mb = (N_b * 3.0 * 8.0 + L_sub * D_b * 8.0) / (1024.0 ** 2)
            gv_m, _, gv_mcse, _, _, _ = summarize_mc(mm_vor_gaps)

            s3b_rows.append({
                "Sample_Size_N": N_b,
                "Dimensions_D": D_b,
                "Minority_Count_0.5pct": n_min,
                "Landmarks_L": L_sub,
                "Exact_Gap_Mean": float(np.mean(ex_gaps)) if len(ex_gaps) > 0 else np.nan,
                "Exact_Time_ms": float(np.mean(ex_times)) if len(ex_times) > 0 else np.nan,
                "Exact_Condensed_Mem_MB": exact_mem_mb,
                "Random_Gap_Mean": float(np.mean(rnd_gaps)),
                "Random_Minority_Capture_Pct": float(np.mean(rnd_caps) * 100.0),
                "Random_RelErr_Pct": float(np.mean(rnd_errs)) if len(rnd_errs) > 0 else np.nan,
                "MaxMin_Raw_Gap_Mean": float(np.mean(mm_raw_gaps)),
                "MaxMin_Voronoi_Gap_Mean": gv_m,
                "MaxMin_Voronoi_MCSE": gv_mcse,
                "MaxMin_Minority_Capture_Pct": float(np.mean(mm_caps) * 100.0),
                "MaxMin_RelErr_Pct": float(np.mean(mm_errs)) if len(mm_errs) > 0 else np.nan,
                "MaxMin_Time_ms": float(np.mean(mm_times)),
                "MaxMin_Buffer_Mem_MB": mm_mem_mb,
            })
            print(
                f"     Landmark N={N_b:5d} (0.5% min={n_min:3d}): "
                f"Voronoi-MaxMin={gv_m:.3f} ({np.mean(mm_times):.1f} ms, Cap={np.mean(mm_caps)*100:.0f}%) vs "
                f"Random Cap={np.mean(rnd_caps)*100:.0f}%"
            )

        df_s3b = pd.DataFrame(s3b_rows)
        df_s3b.to_csv(f_s3b, index=False)

    # --- Plot Figure S3: Macroscopic N Invariance & Landmark TDA Scalability ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Listing S3: Macroscopic Sample-Size N Invariance & Voronoi-MaxMin Landmark TDA (Challenge 2)",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    for K_top, col, mk in zip([5, 10], ["#D55E00", "#0072B2"], ["o", "s"]):
        sk = df_s3a[df_s3a["Topics_K"] == K_top]
        ax.errorbar(
            sk["Sample_Size_N"], sk["Cosine_ARI_Mean"], yerr=1.96 * sk["Cosine_ARI_MCSE"],
            fmt=f"{mk}--", color=col, lw=2.0, capsize=3, label=f"Full Cosine k-means ($K={K_top}$)"
        )
        ax.errorbar(
            sk["Sample_Size_N"], sk["CoDA_Subspace_ARI_Mean"], yerr=1.96 * sk["CoDA_Subspace_ARI_MCSE"],
            fmt=f"{mk}-", color=col, lw=2.2, capsize=3, alpha=0.75, label=f"CoDA CLR Subspace ($K={K_top}$)"
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Document Sample Size $N$ (log scale)")
    ax.set_ylabel("Subpopulation Recovery (ARI)")
    ax.set_title("(a) Invariance of Cosine Failure Across Sample Size $N$")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8, loc="center right")

    ax = axes[0, 1]
    for K_top, col, mk in zip([5, 10], ["#D55E00", "#0072B2"], ["o", "s"]):
        sk = df_s3a[df_s3a["Topics_K"] == K_top]
        ax.plot(sk["Sample_Size_N"], sk["Cosine_ARI_MCSE"], f"{mk}-", color=col, lw=2.0,
                label=f"Cosine ARI MCSE ($K={K_top}$)")
    ax.axhline(0.015, color="#cc0000", ls="--", lw=1.6, label="Sequential Stopping Bound ($\\leq 0.015$)")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 0.025)
    ax.set_xlabel("Document Sample Size $N$ (log scale)")
    ax.set_ylabel("Monte Carlo Standard Error (MCSE)")
    ax.set_title("(b) Sequential MCSE Stopping Precision Verification")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(df_s3b["Sample_Size_N"], df_s3b["MaxMin_Minority_Capture_Pct"], "o-", color="#009E73", lw=2.4,
            label="Voronoi-MaxMin Landmarks ($L=120$)")
    ax.plot(df_s3b["Sample_Size_N"], df_s3b["Random_Minority_Capture_Pct"], "s--", color="#D55E00", lw=2.0,
            label="Uniform Random Subsample ($L=120$)")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 108.0)
    ax.set_xlabel("Corpus Sample Size $N$ (0.5% Hidden Minority)")
    ax.set_ylabel("0.5% Rare Minority Capture Rate (%)")
    ax.set_title("(c) Rare Minority Capture: MaxMin vs. Random Subsample")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    valid_ex = df_s3b.dropna(subset=["Exact_Time_ms"])
    ax.plot(valid_ex["Sample_Size_N"], valid_ex["Exact_Time_ms"], "s--", color="#D55E00", lw=2.0,
            label="Exact Dense Kruskal MST ($O(N^2 D)$)")
    ax.plot(df_s3b["Sample_Size_N"], df_s3b["MaxMin_Time_ms"], "o-", color="#0072B2", lw=2.4,
            label="Voronoi-MaxMin Landmark TDA ($O(N L D)$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Corpus Sample Size $N$ (log scale)")
    ax.set_ylabel("Execution Wall-Clock Time (ms, log scale)")
    ax.set_title("(d) Sub-Quadratic Runtime Scaling of Landmark TDA")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s3_macro_n_landmark_scalability.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s3_macro_n_landmark_scalability.pdf")
    plt.close(fig)

    return df_s3a, df_s3b
