"""
Listing_S2_illusion_calibration.py
Multi-Trial MCSE Evaluation of:
  (Part A) Validation 3: The Evaluation Illusion (Silhouette Score Hijacking vs.
           True Semantic ARI Collapse across Dimensions, Outlier Fractions, and Spikes).
  (Part B) Validation 2 & tau_safe Calibration: Closed-Form Scale-Invariance Check,
           Multi-Threshold Operational Sweep (tau_safe in [1.05, 2.50]), and
           Non-Parametric Feature-Permutation Null Calibration (B_perm = 99).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from joblib import Parallel, delayed

from core_compositional_tda import (
    MASTER_SEED,
    simplex_closure,
    chord_cosine_pdist,
    clr_aitchison_pdist,
    exact_h0_deaths_from_pdist,
    closed_form_log_uniform_var,
    summarize_mc,
)


def _eval_clustering_from_pdist(d_vec, y_true):
    D_mat = squareform(d_vec)
    hc = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average")
    labels = hc.fit_predict(D_mat)
    if len(np.unique(labels)) < 2:
        sil = 0.0
    else:
        sil = float(silhouette_score(D_mat, labels, metric="precomputed"))
    ari = float(adjusted_rand_score(y_true, labels))
    return sil, ari


def _val3_illusion_single_trial(N_per_grp, D, step_idx, delta_anom, spike_M, seed_seq):
    rng = np.random.default_rng(seed_seq)
    N = N_per_grp * 2
    y_true = np.array([0] * N_per_grp + [1] * N_per_grp)

    X_A = rng.uniform(0.10, 0.30, size=(N_per_grp, D))
    X_B = rng.uniform(0.70, 0.90, size=(N_per_grp, D))
    X_norm = np.vstack([X_A, X_B])

    X_anom = X_norm.copy()
    n_anom = max(1, int(N * delta_anom))
    anom_idx = rng.choice(N, size=n_anom, replace=False)
    for idx in anom_idx:
        adim = int(rng.integers(0, D))
        X_anom[idx, adim] *= spike_M

    X_skew = X_norm.copy()
    hub_dims = max(1, int(D * 0.05))
    skew_mult = 10.0 + (step_idx + 1) * 5.0
    X_skew[:, :hub_dims] *= skew_mult

    sil_n, ari_n = _eval_clustering_from_pdist(chord_cosine_pdist(simplex_closure(X_norm)), y_true)
    sil_a, ari_a = _eval_clustering_from_pdist(chord_cosine_pdist(simplex_closure(X_anom)), y_true)
    sil_s, ari_s = _eval_clustering_from_pdist(chord_cosine_pdist(simplex_closure(X_skew)), y_true)

    return [sil_n, ari_n, sil_a, ari_a, sil_s, ari_s]


def _val2_scale_invariance_trial(N_maj, N_min, D, step_idx, seed_seq):
    rng = np.random.default_rng(seed_seq)
    N_tot = N_maj + N_min
    hub_dims = max(1, int(D * 0.05))
    skew_mult = 10.0 + (step_idx + 1) * 5.0

    X_maj = rng.uniform(0.01, 0.20, size=(N_maj, D))
    X_min = rng.uniform(0.70, 0.90, size=(N_min, D))
    X_obs = np.vstack([X_maj, X_min])
    X_nul = rng.uniform(0.01, 0.20, size=(N_tot, D))

    X_obs[:, :hub_dims] *= skew_mult
    X_nul[:, :hub_dims] *= skew_mult

    g_obs = float(exact_h0_deaths_from_pdist(clr_aitchison_pdist(simplex_closure(X_obs)))[-1])
    g_nul = float(exact_h0_deaths_from_pdist(clr_aitchison_pdist(simplex_closure(X_nul)))[-1])
    return [g_nul, g_obs, g_obs / max(g_nul, 1e-12)]


def _tau_calibration_single_trial(N_maj, N_min, D, regime_code, delta_sep, B_perm, seed_seq):
    rng = np.random.default_rng(seed_seq)
    N = N_maj + N_min
    y_true = np.array([0] * N_maj + [1] * N_min)
    hub_dims = max(1, int(D * 0.05))
    sig_dims = max(2, int(D * 0.15))
    m_hub = 220.0

    X_ref = rng.uniform(0.01, 0.20, size=(N, D))
    X_ref[:, :hub_dims] *= m_hub
    g_ref = float(exact_h0_deaths_from_pdist(clr_aitchison_pdist(simplex_closure(X_ref)))[-1])

    if regime_code == "homog_null":
        X_obs = rng.uniform(0.01, 0.20, size=(N, D))
    elif regime_code == "scalar_null":
        X_maj = rng.uniform(0.01, 0.20, size=(N_maj, D))
        X_min = rng.uniform(0.70, 0.90, size=(N_min, D))
        X_obs = np.vstack([X_maj, X_min])
    elif regime_code == "topic_shift":
        X_maj = rng.uniform(0.01, 0.20, size=(N_maj, D))
        X_min = rng.uniform(0.01, 0.20, size=(N_min, D))
        X_min[:, hub_dims : hub_dims + sig_dims] *= np.exp(delta_sep)
        X_obs = np.vstack([X_maj, X_min])
    elif regime_code == "disjoint_swap":
        m_hub = 250.0
        X_maj = rng.uniform(0.01, 0.05, size=(N_maj, D))
        X_min = rng.uniform(0.01, 0.05, size=(N_min, D))
        X_maj[:, hub_dims : hub_dims + sig_dims] = rng.uniform(0.60, 0.90, size=(N_maj, sig_dims))
        X_min[:, hub_dims + sig_dims : hub_dims + 2 * sig_dims] = rng.uniform(0.60, 0.90, size=(N_min, sig_dims))
        X_obs = np.vstack([X_maj, X_min])
        X_ref_sw = rng.uniform(0.01, 0.05, size=(N, D))
        X_ref_sw[:, hub_dims : hub_dims + sig_dims] = rng.uniform(0.60, 0.90, size=(N, sig_dims))
        X_ref_sw[:, :hub_dims] *= m_hub
        g_ref = float(exact_h0_deaths_from_pdist(clr_aitchison_pdist(simplex_closure(X_ref_sw)))[-1])
    else:
        raise ValueError(regime_code)

    X_obs[:, :hub_dims] *= m_hub
    X_simp = simplex_closure(X_obs)

    d_cos = chord_cosine_pdist(X_simp)
    d_ait = clr_aitchison_pdist(X_simp)
    g_obs = float(exact_h0_deaths_from_pdist(d_ait)[-1])
    snr_param = g_obs / max(g_ref, 1e-12)

    _, ari_cos = _eval_clustering_from_pdist(d_cos, y_true)
    _, ari_ait = _eval_clustering_from_pdist(d_ait, y_true)

    perm_gaps = np.empty(B_perm, dtype=np.float64)
    for b in range(B_perm):
        X_perm = X_simp.copy()
        for j in range(D):
            X_perm[:, j] = X_perm[rng.permutation(N), j]
        X_perm = simplex_closure(X_perm)
        perm_gaps[b] = float(exact_h0_deaths_from_pdist(clr_aitchison_pdist(X_perm))[-1])

    p_perm = (1.0 + float(np.sum(perm_gaps >= g_obs - 1e-12))) / (B_perm + 1.0)
    snr_perm = g_obs / max(float(np.median(perm_gaps)), 1e-12)

    return [snr_param, snr_perm, p_perm, ari_cos, ari_ait]


def run_listing_s2(csv_dir, fig_dir, T_val3=80, T_val2=120, T_cal=80, B_perm=99):
    print("  -> [Listing S2] Running Validation 3 (Silhouette Hijacking vs. True Semantic ARI)...")
    dims_v3 = [10, 50, 500, 5000, 25000, 50000]
    v3_rows = []

    for step_idx, D in enumerate(dims_v3):
        t_eff = T_val3 if D <= 5000 else max(30, T_val3 // 2)
        seeds = [
            np.random.SeedSequence([MASTER_SEED, 300, step_idx, int(D), t])
            for t in range(t_eff)
        ]
        res = np.array(
            Parallel(n_jobs=-1)(
                delayed(_val3_illusion_single_trial)(100, D, step_idx, 0.05, 50.0, s)
                for s in seeds
            )
        )
        sn_m, _, sn_mcse, _, _, _ = summarize_mc(res[:, 0])
        an_m, _, an_mcse, _, _, _ = summarize_mc(res[:, 1])
        sa_m, _, sa_mcse, sa_lo, sa_hi, _ = summarize_mc(res[:, 2])
        aa_m, _, aa_mcse, _, _, _ = summarize_mc(res[:, 3])
        ss_m, _, ss_mcse, _, _, _ = summarize_mc(res[:, 4])
        as_m, _, as_mcse, _, _, _ = summarize_mc(res[:, 5])

        v3_rows.append({
            "Step": step_idx + 1,
            "Dimensions_D": D,
            "Replications_T": t_eff,
            "Sil_Normal_Mean": sn_m,
            "Sil_Normal_MCSE": sn_mcse,
            "ARI_Normal_Mean": an_m,
            "ARI_Normal_MCSE": an_mcse,
            "Sil_Anomaly5pct_Mean": sa_m,
            "Sil_Anomaly5pct_MCSE": sa_mcse,
            "Sil_Anomaly_CI95_Low": sa_lo,
            "Sil_Anomaly_CI95_High": sa_hi,
            "ARI_Anomaly5pct_Mean": aa_m,
            "ARI_Anomaly5pct_MCSE": aa_mcse,
            "Sil_Skewed_Mean": ss_m,
            "Sil_Skewed_MCSE": ss_mcse,
            "ARI_Skewed_Mean": as_m,
            "Inflation_Ratio_Anom_Over_Norm": sa_m / max(sn_m, 1e-12),
        })
        print(
            f"     Val.3 D={D:5d}: Sil_Clean={sn_m:.3f} (ARI={an_m:.3f}) vs "
            f"Sil_Anom={sa_m:.3f}±{sa_mcse:.3f} (ARI={aa_m:.3f}, {sa_m/sn_m:.2f}x illusion)"
        )

    df_v3 = pd.DataFrame(v3_rows)
    df_v3.to_csv(f"{csv_dir}/table_s2a_val3_silhouette_illusion_mcse.csv", index=False)

    print("  -> [Listing S2] Running Outlier Fraction (delta) x Spike Multiplier (M) Grid at D=5000...")
    grid_rows = []
    for d_idx, delta in enumerate([0.01, 0.05, 0.10]):
        for m_idx, M_val in enumerate([2.0, 5.0, 10.0, 25.0, 50.0, 100.0]):
            seeds_g = [
                np.random.SeedSequence([MASTER_SEED, 305, d_idx, m_idx, t])
                for t in range(40)
            ]
            rg = np.array(
                Parallel(n_jobs=-1)(
                    delayed(_val3_illusion_single_trial)(100, 5000, 3, delta, M_val, s)
                    for s in seeds_g
                )
            )
            grid_rows.append({
                "Dimensions_D": 5000,
                "Outlier_Fraction_Delta": delta,
                "Spike_Multiplier_M": M_val,
                "Replications_T": 40,
                "Sil_Clean_Baseline": float(np.mean(rg[:, 0])),
                "Sil_Corrupted_Mean": float(np.mean(rg[:, 2])),
                "Sil_Corrupted_MCSE": summarize_mc(rg[:, 2])[2],
                "True_Semantic_ARI_Mean": float(np.mean(rg[:, 3])),
                "True_Semantic_ARI_MCSE": summarize_mc(rg[:, 3])[2],
            })
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(f"{csv_dir}/table_s2b_val3_spike_sensitivity_grid.csv", index=False)

    print("  -> [Listing S2] Running Validation 2 Scale-Invariance Audit vs. Closed-Form Proposition 4...")
    dims_v2 = [10, 25, 250, 2500, 12500, 25000]
    sig_A2 = closed_form_log_uniform_var(0.01, 0.20)
    sig_B2 = closed_form_log_uniform_var(0.70, 0.90)
    c_null_th = np.sqrt(2.0 * sig_A2)
    c_obs_th = np.sqrt(sig_A2 + sig_B2)
    snr_asymp_th = c_obs_th / c_null_th

    v2_rows = []
    for step_idx, D in enumerate(dims_v2):
        t_eff = T_val2 if D <= 2500 else max(40, T_val2 // 3)
        seeds_v2 = [
            np.random.SeedSequence([MASTER_SEED, 310, step_idx, int(D), t])
            for t in range(t_eff)
        ]
        rv2 = np.array(
            Parallel(n_jobs=-1)(
                delayed(_val2_scale_invariance_trial)(380, 20, D, step_idx, s)
                for s in seeds_v2
            )
        )
        gn_m, _, gn_mcse, _, _, _ = summarize_mc(rv2[:, 0])
        go_m, _, go_mcse, _, _, _ = summarize_mc(rv2[:, 1])
        snr_m, snr_sd, snr_mcse, snr_lo, snr_hi, _ = summarize_mc(rv2[:, 2])

        v2_rows.append({
            "Step": step_idx + 1,
            "Dimensions_D": D,
            "Replications_T": t_eff,
            "Gap_Null_Mean": gn_m,
            "Gap_Null_MCSE": gn_mcse,
            "Theory_Null_1.0028_SqrtD": c_null_th * np.sqrt(D),
            "Gap_Observed_Mean": go_m,
            "Gap_Observed_MCSE": go_mcse,
            "Theory_Obs_0.7128_SqrtD": c_obs_th * np.sqrt(D),
            "SNR_Topo_Mean": snr_m,
            "SNR_Topo_SD": snr_sd,
            "SNR_Topo_MCSE": snr_mcse,
            "SNR_Topo_CI95_Low": snr_lo,
            "SNR_Topo_CI95_High": snr_hi,
            "Asymptotic_Limit_0.7108": snr_asymp_th,
            "False_Positive_Rate_at_2.0": float(np.mean(rv2[:, 2] > 2.0)),
        })
    df_v2 = pd.DataFrame(v2_rows)
    df_v2.to_csv(f"{csv_dir}/table_s2c_val2_scale_invariance_mcse.csv", index=False)

    print("  -> [Listing S2] Running tau_safe Multi-Threshold Sweep & Permutation Null Calibration...")
    D_cal = 1000
    N_maj_c, N_min_c = 190, 10
    tau_grid = [1.05, 1.15, 1.25, 1.50, 1.75, 2.00, 2.50]

    scenarios = [
        ("H0_Homogeneous_Null", "homog_null", 0.0),
        ("H0_Verbose_Scalar_Disparity", "scalar_null", 0.0),
        ("H1_Subtle_Topic_Minority_d1.5", "topic_shift", 1.5),
        ("H1_Moderate_Topic_Minority_d3.0", "topic_shift", 3.0),
        ("H1_Strong_Topic_Minority_d4.5", "topic_shift", 4.5),
        ("H1_Extreme_Topic_Minority_d6.0", "topic_shift", 6.0),
        ("H1_Disjoint_Topic_Swap_m250", "disjoint_swap", 5.5),
    ]

    cal_rows = []
    for sc_idx, (sc_label, reg_code, d_sep) in enumerate(scenarios):
        seeds_c = [
            np.random.SeedSequence([MASTER_SEED, 320, sc_idx, t])
            for t in range(T_cal)
        ]
        rc = np.array(
            Parallel(n_jobs=-1)(
                delayed(_tau_calibration_single_trial)(
                    N_maj_c, N_min_c, D_cal, reg_code, d_sep, B_perm, s
                )
                for s in seeds_c
            )
        )
        snr_p_m, _, snr_p_mcse, _, _, _ = summarize_mc(rc[:, 0])
        snr_perm_m, _, snr_perm_mcse, _, _, _ = summarize_mc(rc[:, 1])
        perm_rej = float(np.mean(rc[:, 2] <= 0.05))
        perm_mcse = float(np.sqrt(perm_rej * (1.0 - perm_rej) / T_cal))
        ari_cos_m, _, ari_cos_mcse, _, _, _ = summarize_mc(rc[:, 3])
        ari_ait_m, _, ari_ait_mcse, _, _, _ = summarize_mc(rc[:, 4])

        row_dict = {
            "Scenario": sc_label,
            "Delta_Sep": d_sep,
            "Dimensions_D": D_cal,
            "Replications_T": T_cal,
            "Permutations_B": B_perm,
            "Cosine_ARI_Mean": ari_cos_m,
            "Cosine_ARI_MCSE": ari_cos_mcse,
            "Aitchison_ARI_Mean": ari_ait_m,
            "Aitchison_ARI_MCSE": ari_ait_mcse,
            "SNR_Topo_Mean": snr_p_m,
            "SNR_Topo_MCSE": snr_p_mcse,
            "SNR_Perm_MedianNorm_Mean": snr_perm_m,
            "Perm_Test_Reject_Rate_a0.05": perm_rej,
            "Perm_Test_MCSE": perm_mcse,
        }
        for tau in tau_grid:
            row_dict[f"Reject_Rate_tau_{tau:.2f}"] = float(np.mean(rc[:, 0] > tau))
        cal_rows.append(row_dict)
        print(
            f"     [{sc_label:32s}] SNR={snr_p_m:.3f}±{snr_p_mcse:.3f} | "
            f"PermRej={perm_rej:.3f} | Rej(2.0)={row_dict['Reject_Rate_tau_2.00']:.3f} | "
            f"CosARI={ari_cos_m:.3f} vs AitARI={ari_ait_m:.3f}"
        )

    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(f"{csv_dir}/table_s2d_tau_safe_threshold_calibration.csv", index=False)

    # --- Plot Figure S2_1: Silhouette Hijacking vs True Semantic ARI ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    fig.suptitle(
        "Listing S2 (Part A): The Evaluation Illusion - Silhouette Score Inflation vs. True Semantic ARI Collapse",
        fontsize=12.5,
        fontweight="bold",
    )

    xd = df_v3["Dimensions_D"].to_numpy()
    ax = axes[0]
    ax.errorbar(xd, df_v3["Sil_Anomaly5pct_Mean"], yerr=1.96 * df_v3["Sil_Anomaly5pct_MCSE"],
                fmt="^-", color="#009E73", lw=2.2, capsize=3, label="5% Anomaly Injected (Illusion)")
    ax.errorbar(xd, df_v3["Sil_Skewed_Mean"], yerr=1.96 * df_v3["Sil_Skewed_MCSE"],
                fmt="s--", color="#D55E00", lw=2.0, capsize=3, label="Zipfian Hubs (Skewed)")
    ax.errorbar(xd, df_v3["Sil_Normal_Mean"], yerr=1.96 * df_v3["Sil_Normal_MCSE"],
                fmt="o-", color="#0072B2", lw=2.0, capsize=3, label="Normal (Clean Baseline)")
    ax.set_xscale("log")
    ax.set_ylim(0.20, 0.95)
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("Cosine Silhouette Score")
    ax.set_title("(a) Illusory Silhouette Score Inflation")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.errorbar(xd, df_v3["ARI_Normal_Mean"], yerr=1.96 * df_v3["ARI_Normal_MCSE"],
                fmt="o-", color="#0072B2", lw=2.2, capsize=3, label="Normal Clean Partition ARI")
    ax.errorbar(xd, df_v3["ARI_Anomaly5pct_Mean"], yerr=1.96 * df_v3["ARI_Anomaly5pct_MCSE"],
                fmt="^-", color="#009E73", lw=2.2, capsize=3, label="5% Anomaly Partition ARI ($\\rightarrow 0$)")
    ax.plot(xd, df_v3["ARI_Skewed_Mean"], "s--", color="#D55E00", lw=1.8, label="Skewed Hub Partition ARI")
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("True Subpopulation Recovery (ARI)")
    ax.set_title("(b) Collapse of True Semantic Recovery (ARI)")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    ax = axes[2]
    for delta, col, mk in zip([0.01, 0.05, 0.10], ["#0072B2", "#009E73", "#D55E00"], ["o", "^", "s"]):
        sg = df_grid[df_grid["Outlier_Fraction_Delta"] == delta]
        ax.plot(sg["Spike_Multiplier_M"], sg["Sil_Corrupted_Mean"], f"{mk}-", color=col, lw=2.0,
                label=f"Silhouette ($\\delta={int(delta*100)}\\%$)")
        ax.plot(sg["Spike_Multiplier_M"], sg["True_Semantic_ARI_Mean"], f"{mk}:", color=col, lw=1.8,
                label=f"True ARI ($\\delta={int(delta*100)}\\%$)")
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Outlier Spike Multiplier $M$ at $D=5,000$ (log scale)")
    ax.set_ylabel("Metric Value (Solid = Silhouette, Dotted = ARI)")
    ax.set_title("(c) Scissor Crossover: Silhouette $\\uparrow$ vs. ARI $\\downarrow$")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=7.5, ncol=2, loc="center right")

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s2a_evaluation_illusion_ari_mcse.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s2a_evaluation_illusion_ari_mcse.pdf")
    plt.close(fig)

    # --- Plot Figure S2_2: Scale Invariance & tau_safe Calibration ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    fig.suptitle(
        "Listing S2 (Part B): Scale Invariance (Prop. 4) & Threshold / Permutation Calibration of TDA Sanity Check",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0]
    xd2 = df_v2["Dimensions_D"].to_numpy()
    ax.axhspan(0.0, 2.0, color="#009E73", alpha=0.10, label="Safe Zone ($< \\tau_{\\mathrm{safe}}=2.0$)")
    ax.axhline(2.0, color="#009E73", ls="--", lw=1.8, label="Operational Threshold $\\tau_{\\mathrm{safe}}=2.0$")
    ax.axhline(snr_asymp_th, color="#222222", ls=":", lw=1.8, label=f"Prop. 4 Limit = {snr_asymp_th:.4f}")
    ax.errorbar(xd2, df_v2["SNR_Topo_Mean"], yerr=1.96 * df_v2["SNR_Topo_MCSE"],
                fmt="D-", color="#E69F00", lw=2.2, capsize=3, label="Empirical $\\mathrm{SNR}_{\\mathrm{topo}}$ (5% vs 95%)")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 2.35)
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("Topological SNR ($\\Gamma_C / \\Gamma_{\\mathrm{null}}$)")
    ax.set_title("(a) Scale Invariance Under Volume Disparity")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    ax = axes[1]
    shift_sub = df_cal[df_cal["Scenario"].str.contains("Homogeneous|Topic_Minority")]
    for tau_plot, col, mk in zip([1.15, 1.50, 2.00, 2.50], ["#0072B2", "#009E73", "#E69F00", "#D55E00"], ["o", "s", "^", "D"]):
        ax.plot(shift_sub["Delta_Sep"], shift_sub[f"Reject_Rate_tau_{tau_plot:.2f}"],
                f"{mk}--", color=col, lw=1.8, label=f"Fixed $\\tau={tau_plot:.2f}$")
    ax.plot(shift_sub["Delta_Sep"], shift_sub["Perm_Test_Reject_Rate_a0.05"],
            "*-", color="#222222", lw=2.5, ms=9, label="Column-Permutation ($\\alpha=0.05$)")
    ax.axhline(0.05, color="gray", ls=":", lw=1.2)
    ax.set_ylim(-0.04, 1.05)
    ax.set_xlabel("5% Minority Semantic Log-Separation ($\\Delta_{\\mathrm{sep}}$)")
    ax.set_ylabel("Chimera Detection Rate (Power / Type I Error)")
    ax.set_title("(b) Detection Power Across $\\tau_{\\mathrm{safe}}$ & Permutation")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    ax = axes[2]
    x_idx = np.arange(len(df_cal))
    short_lbls = ["Homog\nNull", "Verbose\nNull", "Topic\nd=1.5", "Topic\nd=3.0", "Topic\nd=4.5", "Topic\nd=6.0", "Disjoint\nSwap"]
    w = 0.27
    ax.bar(x_idx - w, df_cal["Cosine_ARI_Mean"], width=w, color="#D55E00", label="Cosine ARI")
    ax.bar(x_idx, df_cal["Aitchison_ARI_Mean"], width=w, color="#0072B2", label="Aitchison ARI")
    ax.bar(x_idx + w, df_cal["Perm_Test_Reject_Rate_a0.05"], width=w, color="#009E73", label="TDA Perm. Power")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_lbls, fontsize=8)
    ax.set_ylim(-0.05, 1.12)
    ax.set_ylabel("ARI / TDA Detection Probability")
    ax.set_title("(c) Minority Rescue Under Strong Hub Domination")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s2b_tau_calibration_power_mcse.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s2b_tau_calibration_power_mcse.pdf")
    plt.close(fig)

    return df_v3, df_grid, df_v2, df_cal
