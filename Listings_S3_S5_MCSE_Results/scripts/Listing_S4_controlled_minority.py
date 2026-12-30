"""
Listing_S4_controlled_minority.py
Controlled Subpopulation Mixture Recovery & Diversity Protection Benchmark:
  Part A: Sensitivity across Separation (Delta_sep in {0.0, 1.5, 3.0, 4.5}),
          Vocabulary Dimensionality (D in {100, 500, 2500, 10000}), and
          Within-Topic Gaussian Copula Correlation (rho in {0.0, 0.3}).
  Part B: Minority Population Fraction Scan (pi_min in {1%, 2%, 5%, 10%, 25%}).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from joblib import Parallel, delayed

from core_compositional_tda_ext import (
    MASTER_SEED,
    simplex_closure,
    chord_cosine_pdist,
    coda_clr_transform,
    exact_h0_deaths_from_pdist,
    minority_cluster_f1,
    summarize_mc,
)

N_WORKERS = min(4, max(1, (os.cpu_count() or 2)))


def _draw_copula_uniform(n_rows, D, low, high, rho, rng):
    if rho > 0.0:
        z_com = rng.standard_normal((n_rows, 1))
        z_idi = rng.standard_normal((n_rows, D))
        u = norm.cdf(np.sqrt(rho) * z_com + np.sqrt(1.0 - rho) * z_idi)
    else:
        u = rng.uniform(0.0, 1.0, size=(n_rows, D))
    return low + (high - low) * u


def _controlled_minority_single_trial(N_tot, pi_min, D, D_sig_frac, delta_sep, rho, m_hub, seed_seq):
    rng = np.random.default_rng(seed_seq)
    n_min = max(2, int(round(N_tot * pi_min)))
    n_maj = N_tot - n_min
    y_true = np.array([0] * n_maj + [1] * n_min, dtype=np.int32)

    hub_dims = max(2, int(D * 0.05))
    sig_dims = max(2, min(int(D * D_sig_frac), D - hub_dims))

    X_ref = _draw_copula_uniform(N_tot, D, 0.01, 0.20, rho, rng)
    X_ref[:, :hub_dims] *= m_hub
    clr_ref = coda_clr_transform(simplex_closure(X_ref), method="uniform_1e10")
    gap_null = float(exact_h0_deaths_from_pdist(pdist(clr_ref, metric="euclidean"))[-1])

    X_maj = _draw_copula_uniform(n_maj, D, 0.01, 0.20, rho, rng)
    if delta_sep == 0.0:
        X_min = _draw_copula_uniform(n_min, D, 0.70, 0.90, rho, rng)
    else:
        X_min = _draw_copula_uniform(n_min, D, 0.01, 0.20, rho, rng)
        X_min[:, hub_dims : hub_dims + sig_dims] *= np.exp(delta_sep)

    X_obs = np.vstack([X_maj, X_min])
    X_obs[:, :hub_dims] *= m_hub
    X_simp = simplex_closure(X_obs)

    d_cos = chord_cosine_pdist(X_simp)
    clr_obs = coda_clr_transform(X_simp, method="uniform_1e10")
    d_ait = pdist(clr_obs, metric="euclidean")

    gap_obs = float(exact_h0_deaths_from_pdist(d_ait)[-1])
    snr_topo = gap_obs / max(gap_null, 1e-12)

    lbl_cos = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average").fit_predict(
        squareform(d_cos)
    )
    lbl_ait = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average").fit_predict(
        squareform(d_ait)
    )

    ari_cos = float(adjusted_rand_score(y_true, lbl_cos))
    ari_ait = float(adjusted_rand_score(y_true, lbl_ait))
    f1_cos = minority_cluster_f1(y_true, lbl_cos)
    f1_ait = minority_cluster_f1(y_true, lbl_ait)

    return [snr_topo, ari_cos, ari_ait, f1_cos, f1_ait]


def run_listing_s4(csv_dir, fig_dir, N_tot=200, T_grid=50, T_frac=60, resume=True):
    f_s4a = f"{csv_dir}/table_s4a_controlled_minority_power_ari.csv"
    f_s4b = f"{csv_dir}/table_s4b_minority_fraction_scan.csv"

    dims = [100, 500, 2500, 10000]
    deltas = [0.0, 1.5, 3.0, 4.5]
    rhos = [0.0, 0.3]

    if resume and os.path.exists(f_s4a):
        print("  -> [Listing S4 Part A] Found cached table_s4a_controlled_minority_power_ari.csv; reusing.")
        df_s4a = pd.read_csv(f_s4a)
    else:
        print("  -> [Listing S4 Part A] Running Controlled Minority Grid (D x Delta_sep x Copula rho)...")
        rows_a = []
        for d_idx, D in enumerate(dims):
            t_eff = T_grid if D <= 2500 else max(25, T_grid // 2)
            n_jobs_eff = N_WORKERS if D <= 2500 else min(2, N_WORKERS)
            for s_idx, d_sep in enumerate(deltas):
                for r_idx, rho in enumerate(rhos):
                    if rho != 0.0 and d_sep not in (0.0, 3.0):
                        continue
                    seeds = [
                        np.random.SeedSequence([MASTER_SEED, 4001, d_idx, s_idx, r_idx, t])
                        for t in range(t_eff)
                    ]
                    res = np.array(
                        Parallel(n_jobs=n_jobs_eff)(
                            delayed(_controlled_minority_single_trial)(
                                N_tot, 0.05, D, 0.15, d_sep, rho, 200.0, s
                            )
                            for s in seeds
                        )
                    )
                    snr_m, _, snr_mcse, _, _, _ = summarize_mc(res[:, 0])
                    acos_m, _, acos_mcse, _, _, _ = summarize_mc(res[:, 1])
                    aait_m, _, aait_mcse, _, _, _ = summarize_mc(res[:, 2])
                    fcos_m, _, fcos_mcse, _, _, _ = summarize_mc(res[:, 3])
                    fait_m, _, fait_mcse, _, _, _ = summarize_mc(res[:, 4])

                    rows_a.append({
                        "Dimensions_D": D,
                        "Delta_Sep": d_sep,
                        "Copula_Rho": rho,
                        "Minority_Fraction": 0.05,
                        "Replications_T": t_eff,
                        "SNR_Topo_Mean": snr_m,
                        "SNR_Topo_MCSE": snr_mcse,
                        "Detect_Rate_tau1.15": float(np.mean(res[:, 0] > 1.15)),
                        "Detect_Rate_tau1.50": float(np.mean(res[:, 0] > 1.50)),
                        "Cosine_ARI_Mean": acos_m,
                        "Cosine_ARI_MCSE": acos_mcse,
                        "Aitchison_ARI_Mean": aait_m,
                        "Aitchison_ARI_MCSE": aait_mcse,
                        "Cosine_Minority_F1_Mean": fcos_m,
                        "Aitchison_Minority_F1_Mean": fait_m,
                        "Aitchison_Minority_F1_MCSE": fait_mcse,
                    })
            print(f"     Completed Controlled Mixture D={D:5d}.")

        df_s4a = pd.DataFrame(rows_a)
        df_s4a.to_csv(f_s4a, index=False)

    if resume and os.path.exists(f_s4b):
        print("  -> [Listing S4 Part B] Found cached table_s4b_minority_fraction_scan.csv; reusing.")
        df_s4b = pd.read_csv(f_s4b)
    else:
        print("  -> [Listing S4 Part B] Running Minority Fraction Scan (pi_min in [1%, 25%])...")
        pi_grid = [0.01, 0.02, 0.05, 0.10, 0.25]
        rows_b = []
        for p_idx, pi_val in enumerate(pi_grid):
            seeds_b = [
                np.random.SeedSequence([MASTER_SEED, 4002, p_idx, t])
                for t in range(T_frac)
            ]
            res_b = np.array(
                Parallel(n_jobs=N_WORKERS)(
                    delayed(_controlled_minority_single_trial)(
                        300, pi_val, 1500, 0.15, 3.2, 0.0, 220.0, s
                    )
                    for s in seeds_b
                )
            )
            snr_m, _, snr_mcse, _, _, _ = summarize_mc(res_b[:, 0])
            acos_m, _, acos_mcse, _, _, _ = summarize_mc(res_b[:, 1])
            aait_m, _, aait_mcse, _, _, _ = summarize_mc(res_b[:, 2])
            fcos_m, _, fcos_mcse, _, _, _ = summarize_mc(res_b[:, 3])
            fait_m, _, fait_mcse, _, _, _ = summarize_mc(res_b[:, 4])

            rows_b.append({
                "Sample_Size_N": 300,
                "Dimensions_D": 1500,
                "Minority_Fraction_Pi": pi_val,
                "Minority_Docs_Count": max(2, int(round(300 * pi_val))),
                "Replications_T": T_frac,
                "SNR_Topo_Mean": snr_m,
                "SNR_Topo_MCSE": snr_mcse,
                "Cosine_ARI_Mean": acos_m,
                "Cosine_ARI_MCSE": acos_mcse,
                "Aitchison_ARI_Mean": aait_m,
                "Aitchison_ARI_MCSE": aait_mcse,
                "Cosine_Minority_F1_Mean": fcos_m,
                "Aitchison_Minority_F1_Mean": fait_m,
            })
        df_s4b = pd.DataFrame(rows_b)
        df_s4b.to_csv(f_s4b, index=False)

    # --- Plot Figure S4 ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Listing S4: Controlled Subpopulation Mixture Recovery - Specificity, True Power, ARI & Copula Dependence",
        fontsize=12.5,
        fontweight="bold",
    )

    sub_r0 = df_s4a[df_s4a["Copula_Rho"] == 0.0]

    ax = axes[0, 0]
    for d_sep, col, mk in zip([1.5, 3.0, 4.5], ["#E69F00", "#0072B2", "#009E73"], ["o", "s", "^"]):
        sd = sub_r0[sub_r0["Delta_Sep"] == d_sep]
        ax.errorbar(sd["Dimensions_D"], sd["Cosine_ARI_Mean"], yerr=1.96 * sd["Cosine_ARI_MCSE"],
                    fmt=f"{mk}--", color=col, lw=1.8, capsize=3, label=f"Cosine ARI ($\\Delta={d_sep}$)")
        ax.errorbar(sd["Dimensions_D"], sd["Aitchison_ARI_Mean"], yerr=1.96 * sd["Aitchison_ARI_MCSE"],
                    fmt=f"{mk}-", color=col, lw=2.2, capsize=3, label=f"Aitchison ARI ($\\Delta={d_sep}$)")
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("5% Minority Partition Recovery (ARI)")
    ax.set_title("(a) Cosine Masking vs. Aitchison Subpopulation Recovery")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=7.5, ncol=2)

    ax = axes[0, 1]
    for d_sep, col, mk in zip([0.0, 1.5, 3.0, 4.5], ["#222222", "#E69F00", "#0072B2", "#D55E00"], ["D", "o", "s", "^"]):
        sd = sub_r0[sub_r0["Delta_Sep"] == d_sep]
        lbl_txt = "Verbose Null ($\\Delta=0.0$)" if d_sep == 0.0 else f"Topic Shift ($\\Delta={d_sep}$)"
        ax.errorbar(sd["Dimensions_D"], sd["SNR_Topo_Mean"], yerr=1.96 * sd["SNR_Topo_MCSE"],
                    fmt=f"{mk}-", color=col, lw=2.0, capsize=3, label=lbl_txt)
    ax.axhline(1.0, color="gray", ls=":", lw=1.3, label="Homogeneous Null Unity ($1.0$)")
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("Topological SNR ($\\Gamma_C / \\Gamma_{\\mathrm{null}}$)")
    ax.set_title("(b) Specificity ($\\Delta=0$) vs. Sensitivity ($\\Delta>0$) Across $D$")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for rho_v, ls_st, mk in zip([0.0, 0.3], ["-", "--"], ["o", "s"]):
        sr = df_s4a[(df_s4a["Delta_Sep"] == 3.0) & (df_s4a["Copula_Rho"] == rho_v)]
        ax.plot(sr["Dimensions_D"], sr["Aitchison_Minority_F1_Mean"], f"{mk}{ls_st}", color="#0072B2", lw=2.1,
                label=f"Aitchison Minority F1 ($\\rho={rho_v}$)")
        ax.plot(sr["Dimensions_D"], sr["Cosine_Minority_F1_Mean"], f"{mk}{ls_st}", color="#D55E00", lw=2.0,
                label=f"Cosine Minority F1 ($\\rho={rho_v}$)")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("5% Minority Cluster F1-Score")
    ax.set_title("(c) Robustness Under Within-Topic Copula Correlation ($\\rho$)")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    pct_x = df_s4b["Minority_Fraction_Pi"] * 100.0
    ax.plot(pct_x, df_s4b["Aitchison_Minority_F1_Mean"], "o-", color="#0072B2", lw=2.3,
            label="Aitchison Minority F1")
    ax.plot(pct_x, df_s4b["Aitchison_ARI_Mean"], "s-", color="#009E73", lw=2.1,
            label="Aitchison Global ARI")
    ax.plot(pct_x, df_s4b["Cosine_Minority_F1_Mean"], "^--", color="#D55E00", lw=2.0,
            label="Cosine Minority F1 (Assimilated)")
    ax.plot(pct_x, df_s4b["Cosine_ARI_Mean"], "v:", color="#CC79A7", lw=1.9,
            label="Cosine Global ARI")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("True Minority Population Share $\\pi_{\\mathrm{min}}$ (%)")
    ax.set_ylabel("Recovery Score (ARI / Minority F1)")
    ax.set_title("(d) Minority Rescue Down to 1% Population Share ($D=1,500$)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s4_controlled_minority_power_ari.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s4_controlled_minority_power_ari.pdf")
    plt.close(fig)

    return df_s4a, df_s4b
