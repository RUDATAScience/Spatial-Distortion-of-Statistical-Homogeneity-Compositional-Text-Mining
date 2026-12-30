"""
Listing_S0_simplex_collapse.py
Multi-Trial MCSE Evaluation of Hypotheses 1-3 (Topological Collapse W_H0 & W_H1,
Spearman Rank Decoupling, Hubness Skewness, Local Trustworthiness, Cosine Contrast C)
and Reverse-Sigmoid Phase-Transition Fitting across Zipf Exponents.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform, pdist as _pdist
from scipy.stats import spearmanr
from scipy.optimize import curve_fit
from sklearn.manifold import trustworthiness
from joblib import Parallel, delayed

from core_compositional_tda import (
    MASTER_SEED,
    simplex_closure,
    chord_cosine_pdist,
    exact_h0_deaths_from_pdist,
    exact_h0_wasserstein,
    hubness_skewness_from_dist,
    relative_distance_contrast,
    summarize_mc,
)


def _h1_h3_ambient_single_trial(N, D, skew_mult, seed_seq):
    """Fast exact float64 ambient trial for W_H0, Hubness Skewness, and Contrast C."""
    rng = np.random.default_rng(seed_seq)
    X_base = rng.uniform(0.0, 0.2, size=(N, D))
    X_skew = X_base.copy()
    hub_dims = max(1, int(D * 0.05))
    X_skew[:, :hub_dims] *= skew_mult

    X_base_s = simplex_closure(X_base)
    X_skew_s = simplex_closure(X_skew)

    d_base = chord_cosine_pdist(X_base_s)
    d_skew = chord_cosine_pdist(X_skew_s)

    h0_base = exact_h0_deaths_from_pdist(d_base)
    h0_skew = exact_h0_deaths_from_pdist(d_skew)
    w_h0 = exact_h0_wasserstein(h0_base, h0_skew)

    c_base = relative_distance_contrast(d_base)
    c_skew = relative_distance_contrast(d_skew)

    D_base_mat = squareform(d_base)
    D_skew_mat = squareform(d_skew)
    hub_base = hubness_skewness_from_dist(D_base_mat, k=15)
    hub_skew = hubness_skewness_from_dist(D_skew_mat, k=15)

    return [w_h0, c_base, c_skew, hub_base, hub_skew]


def _umap_h1_single_trial(N, D, skew_mult, seed_seq, umap_seed):
    """Evaluates H1 loop Wasserstein (ripser maxdim=1), Spearman rho, and Trustworthiness."""
    import umap
    from ripser import ripser
    from persim import wasserstein

    rng = np.random.default_rng(seed_seq)
    X_base = rng.uniform(0.0, 0.2, size=(N, D))
    X_skew = X_base.copy()
    hub_dims = max(1, int(D * 0.05))
    X_skew[:, :hub_dims] *= skew_mult

    X_base_s = simplex_closure(X_base)
    X_skew_s = simplex_closure(X_skew)

    d_base = chord_cosine_pdist(X_base_s)
    d_skew = chord_cosine_pdist(X_skew_s)
    D_base_mat = squareform(d_base)
    D_skew_mat = squareform(d_skew)

    ph_base = ripser(D_base_mat, distance_matrix=True, maxdim=1)["dgms"]
    ph_skew = ripser(D_skew_mat, distance_matrix=True, maxdim=1)["dgms"]
    if len(ph_base) > 1 and len(ph_skew) > 1 and (len(ph_base[1]) > 0 or len(ph_skew[1]) > 0):
        dgm1_b = ph_base[1] if len(ph_base[1]) > 0 else np.empty((0, 2))
        dgm1_s = ph_skew[1] if len(ph_skew[1]) > 0 else np.empty((0, 2))
        w_h1 = float(wasserstein(dgm1_b, dgm1_s, matching=False))
    else:
        w_h1 = 0.0

    red_b = umap.UMAP(n_components=2, metric="precomputed", random_state=umap_seed)
    emb_b = red_b.fit_transform(D_base_mat)
    red_s = umap.UMAP(n_components=2, metric="precomputed", random_state=umap_seed)
    emb_s = red_s.fit_transform(D_skew_mat)

    d_low_b = _pdist(emb_b, metric="euclidean")
    d_low_s = _pdist(emb_s, metric="euclidean")

    rho_b = float(spearmanr(d_base, d_low_b).statistic)
    rho_s = float(spearmanr(d_skew, d_low_s).statistic)
    if not np.isfinite(rho_b):
        rho_b = 0.0
    if not np.isfinite(rho_s):
        rho_s = 0.0

    k_eff = min(15, (N - 1) // 2)
    tr_b = float(trustworthiness(D_base_mat, emb_b, n_neighbors=k_eff, metric="precomputed"))
    tr_s = float(trustworthiness(D_skew_mat, emb_s, n_neighbors=k_eff, metric="precomputed"))

    return [w_h1, rho_b, rho_s, tr_b, tr_s]


def reverse_sigmoid(x, kappa, x50):
    z = np.clip(kappa * (x - x50), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(z))


def _phase_viability_trial(N, D, alpha_zipf, seed_seq, contrast_cutoff=0.15):
    """Evaluates structural contrast viability under heterogeneous Zipfian burstiness."""
    rng = np.random.default_rng(seed_seq)
    X_raw = rng.uniform(0.01, 0.20, size=(N, D))
    beta_burst = 10.0 ** rng.uniform(0.6, 2.0)
    ranks = np.arange(1, D + 1, dtype=np.float64)
    weights = 1.0 + beta_burst / (ranks ** alpha_zipf)
    X_skew = simplex_closure(X_raw * weights)
    c_val = relative_distance_contrast(chord_cosine_pdist(X_skew))
    return [c_val, int(c_val >= contrast_cutoff)]


def run_listing_s0(csv_dir, fig_dir, N=200, T_ambient=100, T_umap=20, T_phase=120, resume=True):
    f_h13 = f"{csv_dir}/table_s0a_h1_h3_mcse.csv"
    if resume and os.path.exists(f_h13):
        print("  -> [Listing S0] Found cached table_s0a_h1_h3_mcse.csv; reusing completed Part A results!")
        df_h13 = pd.read_csv(f_h13)
    else:
        print("  -> [Listing S0] Running Multi-Trial H1-H3 Scaling & MCSE Evaluation...")
        dims = [2, 25, 250, 2500, 12500, 25000]
        rows = []

        for step_idx, D in enumerate(dims):
            step = step_idx + 1
            skew_mult = 10.0 + step * 5.0
            t_amb_eff = T_ambient if D <= 5000 else max(40, T_ambient // 2)

            seeds_amb = [
                np.random.SeedSequence([MASTER_SEED, 100, step, int(D), t])
                for t in range(t_amb_eff)
            ]
            res_amb = np.array(
                Parallel(n_jobs=-1)(
                    delayed(_h1_h3_ambient_single_trial)(N, D, skew_mult, s) for s in seeds_amb
                )
            )

            res_umap = []
            for t in range(T_umap):
                s_u = np.random.SeedSequence([MASTER_SEED, 101, step, int(D), t])
                res_umap.append(_umap_h1_single_trial(N, D, skew_mult, s_u, MASTER_SEED + t))
            res_umap = np.array(res_umap)

            wh0_m, wh0_sd, wh0_mcse, wh0_lo, wh0_hi, _ = summarize_mc(res_amb[:, 0])
            cb_m, _, cb_mcse, _, _, _ = summarize_mc(res_amb[:, 1])
            cs_m, _, cs_mcse, _, _, _ = summarize_mc(res_amb[:, 2])
            hb_m, _, hb_mcse, _, _, _ = summarize_mc(res_amb[:, 3])
            hs_m, _, hs_mcse, _, _, _ = summarize_mc(res_amb[:, 4])

            wh1_m, _, wh1_mcse, _, _, _ = summarize_mc(res_umap[:, 0])
            rhob_m, _, rhob_mcse, _, _, _ = summarize_mc(res_umap[:, 1])
            rhos_m, _, rhos_mcse, _, _, _ = summarize_mc(res_umap[:, 2])
            trb_m, _, trb_mcse, _, _, _ = summarize_mc(res_umap[:, 3])
            trs_m, _, trs_mcse, _, _, _ = summarize_mc(res_umap[:, 4])

            rows.append({
                "Step": step,
                "Sample_Size_N": N,
                "Dimensions_D": D,
                "Skew_Multiplier_m": skew_mult,
                "T_Ambient": t_amb_eff,
                "T_UMAP_H1": T_umap,
                "W_H0_Mean": wh0_m,
                "W_H0_SD": wh0_sd,
                "W_H0_MCSE": wh0_mcse,
                "W_H0_CI95_Low": wh0_lo,
                "W_H0_CI95_High": wh0_hi,
                "W_H1_Mean": wh1_m,
                "W_H1_MCSE": wh1_mcse,
                "Ratio_WH1_WH0": (wh1_m / wh0_m) if wh0_m > 1e-9 else 0.0,
                "Contrast_Base_Mean": cb_m,
                "Contrast_Skew_Mean": cs_m,
                "Contrast_Skew_MCSE": cs_mcse,
                "Spearman_Base_Mean": rhob_m,
                "Spearman_Base_MCSE": rhob_mcse,
                "Spearman_Skew_Mean": rhos_m,
                "Spearman_Skew_MCSE": rhos_mcse,
                "Hubness_Base_Mean": hb_m,
                "Hubness_Skew_Mean": hs_m,
                "Hubness_Skew_MCSE": hs_mcse,
                "Trust_Base_Mean": trb_m,
                "Trust_Skew_Mean": trs_m,
                "Trust_Skew_MCSE": trs_mcse,
            })
            print(
                f"     Step {step}/6 (D={D:5d}): W_H0={wh0_m:7.3f}±{wh0_mcse:.3f}, "
                f"rho_skew={rhos_m:.3f}±{rhos_mcse:.3f}, Trust_skew={trs_m:.3f}±{trs_mcse:.3f}"
            )

        df_h13 = pd.DataFrame(rows)
        df_h13.to_csv(f_h13, index=False)

    # --- Part B: Reverse-Sigmoid Phase-Transition Scan Across Zipf Exponents ---
    print("  -> [Listing S0] Running Granular Sigmoid Phase-Transition Fit Across Zipf Exponents...")
    d_grid = np.unique(np.logspace(0.7, 3.7, num=14, dtype=int))
    alphas = [0.5, 0.8, 1.0, 1.2]
    phase_rows = []
    curve_rows = []
    curve_store = {}

    for a_idx, alpha in enumerate(alphas):
        x_vals, v_rates, v_mcses = [], [], []
        for D_p in d_grid:
            seeds_p = [
                np.random.SeedSequence([MASTER_SEED, 102, a_idx, int(D_p), t])
                for t in range(T_phase)
            ]
            res_p = np.array(
                Parallel(n_jobs=-1)(
                    delayed(_phase_viability_trial)(120, int(D_p), alpha, s, 0.15)
                    for s in seeds_p
                )
            )
            v_rate = float(np.mean(res_p[:, 1]))
            v_mcse = float(np.sqrt(v_rate * (1.0 - v_rate) / T_phase))
            x_vals.append(np.log10(D_p))
            v_rates.append(v_rate)
            v_mcses.append(v_mcse)
            curve_rows.append({
                "Zipf_Alpha": alpha,
                "Dimensions_D": int(D_p),
                "Log10_D": float(np.log10(D_p)),
                "Mean_Contrast_C": float(np.mean(res_p[:, 0])),
                "Viability_Rate": v_rate,
                "Viability_MCSE": v_mcse,
            })

        x_arr = np.array(x_vals)
        y_arr = np.array(v_rates)
        try:
            popt, _ = curve_fit(
                reverse_sigmoid,
                x_arr,
                y_arr,
                p0=[4.0, float(np.median(x_arr))],
                bounds=([0.2, 0.3], [60.0, 4.5]),
                maxfev=5000,
            )
            kappa, x50 = float(popt[0]), float(popt[1])
        except Exception:
            kappa, x50 = np.nan, np.nan

        delta_x = (2.0 * np.log(19.0)) / kappa if (np.isfinite(kappa) and kappa > 0) else np.nan
        dim_mult = 10.0 ** delta_x if np.isfinite(delta_x) else np.nan
        curve_store[alpha] = (x_arr, y_arr, np.array(v_mcses), kappa, x50)

        phase_rows.append({
            "Zipf_Exponent_Alpha": alpha,
            "Replications_Per_Grid_T": T_phase,
            "Contrast_Threshold_C": 0.15,
            "Acceleration_Kappa": kappa,
            "Inflection_Log10_D50": x50,
            "Critical_Dim_D50": (10.0 ** x50) if np.isfinite(x50) else np.nan,
            "Transition_Width_Log10D": delta_x,
            "Transition_Dim_Multiplier": dim_mult,
            "Max_Grid_MCSE": float(np.max(v_mcses)),
        })

    df_phase = pd.DataFrame(phase_rows)
    df_phase.to_csv(f"{csv_dir}/table_s0b_sigmoid_phase_transition.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(f"{csv_dir}/table_s0b_phase_grid_points.csv", index=False)

    # --- Plot Figure S0_1: H1-H3 Multi-Trial Trajectories + MCSE Verification ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        f"Listing S0: Multi-Trial H1-H3 Spatial Distortion with 95% CIs & MCSE (N={N}, Seed={MASTER_SEED})",
        fontsize=13,
        fontweight="bold",
    )

    x_d = df_h13["Dimensions_D"].to_numpy()
    ax = axes[0, 0]
    ax.plot(x_d, df_h13["W_H0_Mean"], "o-", color="#D55E00", lw=2.2, label="H1: Cosine $W_{H_0}$ (Components)")
    ax.fill_between(x_d, df_h13["W_H0_CI95_Low"], df_h13["W_H0_CI95_High"], color="#D55E00", alpha=0.2)
    ax.plot(x_d, df_h13["W_H1_Mean"], "s--", color="#0072B2", lw=2.0, label="H1: Cosine $W_{H_1}$ (1D Loops)")
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("1-Wasserstein Topological Deviation")
    ax.set_title("(a) H1: Phase Transition of Topological Collapse")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    ax.errorbar(
        x_d, df_h13["Spearman_Base_Mean"], yerr=1.96 * df_h13["Spearman_Base_MCSE"],
        fmt="o--", color="#0072B2", lw=1.8, capsize=3, label="Base Uniform $\\rho$"
    )
    ax.errorbar(
        x_d, df_h13["Spearman_Skew_Mean"], yerr=1.96 * df_h13["Spearman_Skew_MCSE"],
        fmt="s-", color="#D55E00", lw=2.2, capsize=3, label="Skewed Hub $\\rho$ (Pseudo-Order $\\rightarrow$ 0)"
    )
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("Spearman's Rank Correlation ($\\rho$)")
    ax.set_title("(b) H2: Global Distance Rank Decoupling")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    ax2 = ax.twinx()
    l1 = ax.errorbar(
        x_d, df_h13["Trust_Skew_Mean"], yerr=1.96 * df_h13["Trust_Skew_MCSE"],
        fmt="o-", color="#0072B2", lw=2.2, capsize=3, label="Local Trustworthiness (left)"
    )
    l2 = ax2.errorbar(
        x_d, df_h13["Hubness_Skew_Mean"], yerr=1.96 * df_h13["Hubness_Skew_MCSE"],
        fmt="^-", color="#CC79A7", lw=2.0, capsize=3, label="Hubness Skewness $N_{15}$ (right)"
    )
    ax.set_xscale("log")
    ax.set_ylim(0.45, 1.03)
    ax.set_xlabel("Vocabulary Dimensionality $D$ (log scale)")
    ax.set_ylabel("Trustworthiness ($k=15$)", color="#0072B2")
    ax2.set_ylabel("Hubness Skewness", color="#CC79A7")
    ax.set_title("(c) H3: Emergence of Black-Hole Hubs vs. Local Trust")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend([l1, l2], ["Trustworthiness (Skewed)", "Hubness Skewness (Skewed)"], loc="center right", fontsize=9)

    ax = axes[1, 1]
    x_dense = np.linspace(0.6, 3.8, 200)
    palette = ["#0072B2", "#009E73", "#E69F00", "#D55E00"]
    for col, alpha in zip(palette, alphas):
        xa, ya, ma, kap, x50 = curve_store[alpha]
        ax.errorbar(xa, ya, yerr=1.96 * ma, fmt="o", color=col, alpha=0.75, capsize=2)
        if np.isfinite(kap):
            ax.plot(x_dense, reverse_sigmoid(x_dense, kap, x50), "-", color=col, lw=2.0,
                    label=f"$\\alpha={alpha}$ ($\\kappa={kap:.2f}, D_{{50}}={10**x50:.0f}$)")
    ax.axhline(0.05, color="gray", ls="--", lw=1.2, label="5% Viability Threshold")
    ax.set_xlabel("$\\log_{10}(D)$")
    ax.set_ylabel("Contrast Viability Probability $P(C_{\\cos} \\geq 0.15)$")
    ax.set_title("(d) Reverse-Sigmoid Phase-Transition Fit by Zipf $\\alpha$")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s0_h1_h3_phase_mcse.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s0_h1_h3_phase_mcse.pdf")
    plt.close(fig)

    return df_h13, df_phase
