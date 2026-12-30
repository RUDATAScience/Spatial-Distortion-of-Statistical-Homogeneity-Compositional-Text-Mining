"""
Listing_S6B_protocol_AB_validation.py
Protocol B Controlled Semi-Synthetic Filler Generator, Side-by-Side Protocol A vs. B
Paired Bootstrap Evaluation (B=200), Order-Permutation & K_clus Sensitivity Checks,
Real-Corpus Outlier Silhouette Illusion Audit, and Split-Half 5% Minority TDA Audit.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from joblib import Parallel, delayed

from core_compositional_tda_s6 import (
    MASTER_SEED,
    simplex_closure,
    chord_cosine_pdist,
    coda_gbm_clr,
    scale_invariant_eb_clr,
    fast_blas_svd_scores,
    exact_h0_chimera_gap,
    summarize_boot,
)

N_WORKERS = min(4, max(1, (os.cpu_count() or 2)))


def generate_protocolB_synthetic_fillers(C_auxA, seed=MASTER_SEED):
    """
    Generates synthetically independent orthogonal Poisson neutral filler counts
    matched to the mean auxiliary token density of Protocol A (PCG64 seed = 42 + 9001).
    """
    rng = np.random.default_rng(seed + 9001)
    N, D_aux = C_auxA.shape
    mean_rate = max(0.5, float(np.mean(C_auxA)))
    return rng.poisson(lam=mean_rate, size=(N, D_aux)).astype(np.int32)


def _single_bootstrap_eval(
    X_cnt_full, y_true_full, core_mask_cols, b_idx, boot_idx, sub_idx, K_clus=5, M_latent=5, seed=MASTER_SEED
):
    Xb = X_cnt_full[boot_idx].astype(np.float64)
    yb = y_true_full[boot_idx]
    r_seed = seed + b_idx

    # 1. Unreduced Full-Space Cosine (L2)
    norms = np.maximum(np.linalg.norm(Xb + 1e-12, axis=1, keepdims=True), 1e-12)
    U = (Xb + 1e-12) / norms
    d_cos_sub = 0.5 * pdist(U[sub_idx], metric="sqeuclidean")
    mu_c = float(np.mean(d_cos_sub))
    c_full = float(np.std(d_cos_sub, ddof=1) / mu_c) if mu_c > 0 else 0.0

    lbl_full = KMeans(n_clusters=K_clus, init="k-means++", n_init=5, max_iter=80, random_state=r_seed).fit_predict(U)
    ari_full = float(adjusted_rand_score(yb, lbl_full))
    if len(np.unique(lbl_full[sub_idx])) >= 2:
        sil_full = float(silhouette_score(squareform(d_cos_sub), lbl_full[sub_idx], metric="precomputed"))
    else:
        sil_full = 0.0

    # 2. Blind Unscreened Standardized PCA (M_latent = 5)
    Z_std = StandardScaler().fit_transform(Xb)
    Z_pca_blind = fast_blas_svd_scores(Z_std, n_components=M_latent, center=False, n_iter=3, seed=r_seed)
    lbl_pca_blind = KMeans(
        n_clusters=K_clus, init="k-means++", n_init=5, max_iter=80, random_state=r_seed
    ).fit_predict(Z_pca_blind)
    ari_pca_blind = float(adjusted_rand_score(yb, lbl_pca_blind))

    # 3. Domain-Screened CoDA GBM-CLR Subspace
    doc_freq = np.mean(Xb > 0, axis=0)
    scr_mask = core_mask_cols & (doc_freq < 0.40)
    if np.sum(scr_mask) < M_latent * 3:
        scr_mask = doc_freq < 0.40
    Xs = Xb[:, scr_mask] if np.sum(scr_mask) >= M_latent * 2 else Xb

    L_clr = coda_gbm_clr(Xs)
    Z_coda = fast_blas_svd_scores(L_clr, n_components=M_latent, center=True, n_iter=3, seed=r_seed)
    d_sub = pdist(Z_coda[sub_idx], metric="euclidean")
    c_coda = float(np.std(d_sub, ddof=1) / max(float(np.mean(d_sub)), 1e-12))

    lbl_coda = KMeans(
        n_clusters=K_clus, init="k-means++", n_init=5, max_iter=80, random_state=r_seed
    ).fit_predict(Z_coda)
    ari_coda = float(adjusted_rand_score(yb, lbl_coda))

    return [c_full, sil_full, ari_full, ari_pca_blind, c_coda, ari_coda]


def _evaluate_subset_paired_bootstrap(
    protocol_label, subset_label, X_cnt, y_true, core_mask_cols, boot_indices, sub_indices, K_clus=5, M_latent=5
):
    N, D = X_cnt.shape
    std_col = np.std(X_cnt.astype(np.float64), axis=0)
    valid_c = std_col > 1e-9
    D_eff = int(np.sum(valid_c))
    R_corr = np.corrcoef(X_cnt[:, valid_c].astype(np.float64), rowvar=False)
    eigs = np.linalg.eigvalsh(R_corr)[::-1]
    mp_bound = float((1.0 + np.sqrt(D_eff / float(N))) ** 2)
    eigs_above_mp = int(np.sum(eigs > mp_bound))
    top1_eig = float(eigs[0]) if len(eigs) > 0 else np.nan

    B_boot = len(boot_indices)
    res = np.array(
        Parallel(n_jobs=N_WORKERS)(
            delayed(_single_bootstrap_eval)(
                X_cnt, y_true, core_mask_cols, b, boot_indices[b], sub_indices[b], K_clus, M_latent, MASTER_SEED
            )
            for b in range(B_boot)
        )
    )

    cf_pt, _, cf_se, _, _ = summarize_boot(res[:, 0])
    sf_pt, _, sf_se, _, _ = summarize_boot(res[:, 1])
    af_pt, _, af_se, _, _ = summarize_boot(res[:, 2])
    ap_pt, _, ap_se, _, _ = summarize_boot(res[:, 3])
    cc_pt, _, cc_se, _, _ = summarize_boot(res[:, 4])
    ac_pt, _, ac_se, _, _ = summarize_boot(res[:, 5])

    return {
        "Protocol": protocol_label,
        "Subset_Label": subset_label,
        "Dimensions_D": D,
        "Bootstrap_B": B_boot,
        "MP_Noise_Bound_LambdaPlus": mp_bound,
        "Eigs_Above_MP": eigs_above_mp,
        "Leading_Eigenvalue_Lambda1": top1_eig,
        "Full_Cos_Contrast_Pt": cf_pt,
        "Full_Cos_Contrast_SE": cf_se,
        "Full_Cos_Silhouette_Pt": sf_pt,
        "Full_Cos_Silhouette_SE": sf_se,
        "Full_Cos_ARI_Pt": af_pt,
        "Full_Cos_ARI_SE": af_se,
        "Blind_StdPCA_ARI_Pt": ap_pt,
        "Blind_StdPCA_ARI_SE": ap_se,
        "Screened_CoDA_Contrast_Pt": cc_pt,
        "Screened_CoDA_Contrast_SE": cc_se,
        "Screened_CoDA_ARI_Pt": ac_pt,
        "Screened_CoDA_ARI_SE": ac_se,
    }


def _real_outlier_illusion_single_boot(X_clean_sub, y_clean_sub, X_out_sub, b_idx, seed=MASTER_SEED):
    rng = np.random.default_rng(seed + 700 + b_idx)
    N_cl = X_clean_sub.shape[0]
    idx_c = np.arange(N_cl) if b_idx == 0 else rng.choice(N_cl, size=N_cl, replace=True)
    Xc = X_clean_sub[idx_c]
    yc = y_clean_sub[idx_c]

    Uc = (Xc + 1e-12) / np.maximum(np.linalg.norm(Xc + 1e-12, axis=1, keepdims=True), 1e-12)
    Dc_mat = squareform(np.maximum(0.0, 0.5 * pdist(Uc, metric="sqeuclidean")))
    lbl_clean = KMeans(n_clusters=2, init="k-means++", n_init=5, random_state=seed + b_idx).fit_predict(Uc)
    sil_clean = float(silhouette_score(Dc_mat, lbl_clean, metric="precomputed")) if len(np.unique(lbl_clean)) > 1 else 0.0
    ari_clean = float(adjusted_rand_score(yc, lbl_clean))

    n_out = max(2, int(round(N_cl * 0.05)))
    out_pick = rng.choice(X_out_sub.shape[0], size=n_out, replace=(X_out_sub.shape[0] < n_out))
    Xa = np.vstack([Xc, X_out_sub[out_pick]])
    Ua = (Xa + 1e-12) / np.maximum(np.linalg.norm(Xa + 1e-12, axis=1, keepdims=True), 1e-12)
    Da_mat = squareform(np.maximum(0.0, 0.5 * pdist(Ua, metric="sqeuclidean")))

    lbl_anom = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average").fit_predict(Da_mat)
    sil_anom = float(silhouette_score(Da_mat, lbl_anom, metric="precomputed")) if len(np.unique(lbl_anom)) > 1 else 0.0
    ari_anom = float(adjusted_rand_score(yc, lbl_anom[:N_cl]))
    gap_anom = exact_h0_chimera_gap(scale_invariant_eb_clr(Xa, lam_shrink=0.15))

    return [sil_clean, ari_clean, sil_anom, ari_anom, gap_anom]


def run_listings_s6a_s6b(
    data_bundle,
    csv_dir,
    fig_dir,
    B_boot=200,
    n_order_perms=100,
    B_illusion=200,
    T_minority=60,
    B_ref_null=199,
):
    N = data_bundle["N"]
    C_core = data_bundle["C_core"]
    C_auxA = data_bundle["C_auxA"]
    y_true = data_bundle["y_true"]
    C_auxB = generate_protocolB_synthetic_fillers(C_auxA, seed=MASTER_SEED)

    C_auxB_f = C_auxB.astype(np.float64)
    valid_b = np.std(C_auxB_f, axis=0) > 1e-9
    R_b = np.corrcoef(C_auxB_f[:, valid_b], rowvar=False)
    mean_abs_r_auxB = float(np.mean(np.abs(R_b[np.triu_indices(R_b.shape[0], 1)])))

    prov_rows = list(data_bundle["provenance_rows"]) + [
        {
            "Feature_Group": f"Protocol B Auxiliary Fillers (AuxB1-AuxB{C_auxB.shape[1]})",
            "Provenance_Class": "Synthetically generated (controlled semi-synthetic benchmark)",
            "Exact_Source_Layer": f"PCG64 RNG (seed {MASTER_SEED}+9001) matched to mean AuxA token density",
            "Preprocessing_Rule": "Drawn i.i.d. from Poisson(lambda_bar) on identical N documents; orthogonal noise control",
            "Mean_Token_Count_Per_Doc": float(np.mean(np.sum(C_auxB, axis=1))),
            "Zero_Sparsity_Pct": float(np.mean(C_auxB == 0) * 100.0),
            "Internal_Mean_Abs_Corr": mean_abs_r_auxB,
        }
    ]
    df_prov = pd.DataFrame(prov_rows)
    df_prov.to_csv(f"{csv_dir}/table_s6a_provenance_summary.csv", index=False)

    # Identical paired bootstrap index sets across all subsets and protocols
    rng_boot = np.random.default_rng(MASTER_SEED)
    boot_indices = [
        np.arange(N) if b == 0 else rng_boot.choice(N, size=N, replace=True)
        for b in range(B_boot)
    ]
    sub_size = min(450, N)
    sub_indices = [rng_boot.choice(N, size=sub_size, replace=False) for _ in range(B_boot)]

    D_core = C_core.shape[1]
    D_aux = C_auxA.shape[1]
    d1, d2, a1 = min(100, D_core), min(200, D_core), min(100, D_aux)

    subset_specs = [
        ("Shared_Core_Baseline", f"D={d1} (Core Content Only)", C_core[:, :d1], np.ones(d1, dtype=bool)),
        ("Shared_Core_Baseline", f"D={d2} (Core Content Only)", C_core[:, :d2], np.ones(d2, dtype=bool)),
        (
            "Protocol_A_Observed_Boilerplate",
            f"D={D_core+a1} ({D_core} Core + {a1} Obs. Header/Stopwords)",
            np.hstack([C_core, C_auxA[:, :a1]]),
            np.array([True] * D_core + [False] * a1, dtype=bool),
        ),
        (
            "Protocol_A_Observed_Boilerplate",
            f"D={D_core+D_aux} ({D_core} Core + {D_aux} Obs. Header/Stopwords)",
            np.hstack([C_core, C_auxA]),
            np.array([True] * D_core + [False] * D_aux, dtype=bool),
        ),
        (
            "Protocol_B_Synthetic_Fillers",
                        f"D={D_core+a1} ({D_core} Core + {a1} Synth. Neutral Fillers)",
            np.hstack([C_core, C_auxB[:, :a1]]),
            np.array([True] * D_core + [False] * a1, dtype=bool),
        ),
        (
            "Protocol_B_Synthetic_Fillers",
            f"D={D_core+D_aux} ({D_core} Core + {D_aux} Synth. Neutral Fillers)",
            np.hstack([C_core, C_auxB]),
            np.array([True] * D_core + [False] * D_aux, dtype=bool),
        ),
    ]

    print(f"  -> [Listing S6B] Running B={B_boot} Paired Bootstraps Across Protocol A & Protocol B...")
    ab_rows = []
    for p_lbl, s_lbl, X_mat, c_msk in subset_specs:
        r_ab = _evaluate_subset_paired_bootstrap(
            p_lbl, s_lbl, X_mat, y_true, c_msk, boot_indices, sub_indices, K_clus=5, M_latent=5
        )
        ab_rows.append(r_ab)
        print(
            f"     [{p_lbl:31s} | D={r_ab['Dimensions_D']:3d}] MP>{r_ab['Eigs_Above_MP']:2d} | "
            f"CosARI={r_ab['Full_Cos_ARI_Pt']:.3f}+/-{r_ab['Full_Cos_ARI_SE']:.3f} | "
            f"BlindPCA={r_ab['Blind_StdPCA_ARI_Pt']:.3f} | "
            f"ScreenedCoDA={r_ab['Screened_CoDA_ARI_Pt']:.3f}+/-{r_ab['Screened_CoDA_ARI_SE']:.3f}"
        )
    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(f"{csv_dir}/table_s6b_protocol_AB_split_validation.csv", index=False)

    print(f"  -> [Listing S6B] Running {n_order_perms} Auxiliary Order Permutations & K_clus in {{4, 6}}...")
    sens_rows = []
    for p_lbl, C_aux_m in [("Protocol_A", C_auxA), ("Protocol_B", C_auxB)]:
        prng = np.random.default_rng(MASTER_SEED + 555)
        cmsk = np.array([True] * D_core + [False] * a1, dtype=bool)
        p_draws = [prng.permutation(D_aux)[:a1] for _ in range(n_order_perms)]
        rp = np.array(
            Parallel(n_jobs=N_WORKERS)(
                delayed(_single_bootstrap_eval)(
                    np.hstack([C_core, C_aux_m[:, pc]]), y_true, cmsk, i, np.arange(N), sub_indices[0], 5, 5, MASTER_SEED
                )
                for i, pc in enumerate(p_draws)
            )
        )
        sens_rows.append({
            "Protocol": p_lbl,
            "Sensitivity_Check": f"Order_Permutations_{n_order_perms}_at_D{D_core+a1}",
            "Full_Cos_ARI_Mean": float(np.mean(rp[:, 2])),
            "Full_Cos_ARI_SD": float(np.std(rp[:, 2], ddof=1)),
            "Blind_StdPCA_ARI_Mean": float(np.mean(rp[:, 3])),
            "Blind_StdPCA_ARI_SD": float(np.std(rp[:, 3], ddof=1)),
            "Screened_CoDA_ARI_Mean": float(np.mean(rp[:, 5])),
            "Screened_CoDA_ARI_SD": float(np.std(rp[:, 5], ddof=1)),
        })

        X_fd = np.hstack([C_core, C_aux_m])
        cmf = np.array([True] * D_core + [False] * D_aux, dtype=bool)
        for k_alt in [4, 6]:
            rk = np.array(
                Parallel(n_jobs=N_WORKERS)(
                    delayed(_single_bootstrap_eval)(
                        X_fd, y_true, cmf, b, boot_indices[b], sub_indices[b], k_alt, 5, MASTER_SEED
                    )
                    for b in range(min(40, B_boot))
                )
            )
            sens_rows.append({
                "Protocol": p_lbl,
                "Sensitivity_Check": f"Alt_Cluster_Count_K{k_alt}_at_D{D_core+D_aux}",
                "Full_Cos_ARI_Mean": float(rk[0, 2]),
                "Full_Cos_ARI_SD": float(np.std(rk[:, 2], ddof=1)),
                "Blind_StdPCA_ARI_Mean": float(rk[0, 3]),
                "Blind_StdPCA_ARI_SD": float(np.std(rk[:, 3], ddof=1)),
                "Screened_CoDA_ARI_Mean": float(rk[0, 5]),
                "Screened_CoDA_ARI_SD": float(np.std(rk[:, 5], ddof=1)),
            })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(f"{csv_dir}/table_s6c_protocol_AB_sensitivity.csv", index=False)

    print(f"  -> [Listing S6B] Running Real-Corpus Outlier Silhouette Illusion Audit (B={B_illusion})...")
    C_pr = data_bundle["C_pair_raw"].astype(np.float64)
    y_pr = data_bundle["y_pair_raw"]
    U_pr = (C_pr + 1e-12) / np.maximum(np.linalg.norm(C_pr + 1e-12, axis=1, keepdims=True), 1e-12)
    p_ct = np.mean(U_pr, axis=0, keepdims=True)
    p_ct /= np.maximum(np.linalg.norm(p_ct), 1e-12)
    d_pr = 0.5 * np.sum((U_pr - p_ct) ** 2, axis=1)

    cl_c = np.where(d_pr <= np.percentile(d_pr, 75))[0]
    ou_c = np.argsort(-d_pr)[: max(15, int(len(C_pr) * 0.06))]
    c0_i, c1_i = cl_c[y_pr[cl_c] == 0][:95], cl_c[y_pr[cl_c] == 1][:95]
    X_cl_b = C_pr[np.concatenate([c0_i, c1_i])]
    y_cl_b = np.concatenate([np.zeros(len(c0_i), dtype=np.int32), np.ones(len(c1_i), dtype=np.int32)])
    X_ou_b = C_pr[ou_c]

    ill_rows, max_dp = [], C_pr.shape[1]
    for d_ev in sorted(list(set([min(120, max_dp), min(250, max_dp), min(380, max_dp), max_dp]))):
        ri = np.array(
            Parallel(n_jobs=N_WORKERS)(
                delayed(_real_outlier_illusion_single_boot)(X_cl_b[:, :d_ev], y_cl_b, X_ou_b[:, :d_ev], b, MASTER_SEED)
                for b in range(B_illusion)
            )
        )
        sc_m, sa_m = float(np.mean(ri[:, 0])), float(np.mean(ri[:, 2]))
        ill_rows.append({
            "Vocabulary_Dim_D": d_ev,
            "Bootstrap_B": B_illusion,
            "Clean_Cos_Silhouette_Mean": sc_m,
            "Clean_Cos_Silhouette_SE": float(np.std(ri[:, 0], ddof=1)),
            "Clean_True_Topic_ARI_Mean": float(np.mean(ri[:, 1])),
            "Clean_True_Topic_ARI_SE": float(np.std(ri[:, 1], ddof=1)),
            "RealOutlier5pct_Cos_Silhouette_Mean": sa_m,
            "RealOutlier5pct_Cos_Silhouette_SE": float(np.std(ri[:, 2], ddof=1)),
            "RealOutlier5pct_True_Topic_ARI_Mean": float(np.mean(ri[:, 3])),
            "RealOutlier5pct_True_Topic_ARI_SE": float(np.std(ri[:, 3], ddof=1)),
            "RealOutlier5pct_TDA_Gap_Mean": float(np.mean(ri[:, 4])),
            "Silhouette_Inflation_Ratio": sa_m / max(sc_m, 1e-9),
        })
    df_ill = pd.DataFrame(ill_rows)
    df_ill.to_csv(f"{csv_dir}/table_s6d_real_outlier_illusion_audit.csv", index=False)

    print(f"  -> [Listing S6B] Running Split-Half 5% Hidden Minority TDA Audit (T={T_minority})...")
    C_jt, y_jt = data_bundle["C_all_joint"], data_bundle["y_all_joint"]
    sp_all, md_all, pl_all = C_jt[y_jt == 3], C_jt[y_jt == 2], C_jt[y_jt == 4]

    sp_ord = np.argsort(np.sum(sp_all[:, :D_core], axis=1))
    cut80 = max(20, int(len(sp_ord) * 0.80))
    sp_terse, sp_verb = sp_all[sp_ord[:cut80]], sp_all[sp_ord[cut80:]]
    eval_sp, ref_sp = sp_terse[: len(sp_terse) // 2], sp_terse[len(sp_terse) // 2 :]

    N_mj, N_mn = 114, 6
    rng_rf = np.random.default_rng(MASTER_SEED + 777)
    ref_gaps = np.empty(B_ref_null, dtype=np.float64)
    for b in range(B_ref_null):
        Xbr = ref_sp[rng_rf.choice(len(ref_sp), size=N_mj + N_mn, replace=True), :D_core]
        Zr = PCA(n_components=5, random_state=MASTER_SEED).fit_transform(scale_invariant_eb_clr(Xbr, 0.15))
        ref_gaps[b] = exact_h0_chimera_gap(Zr)
    med_rg = float(np.median(ref_gaps))
    tau95 = float(np.percentile(ref_gaps, 95) / max(med_rg, 1e-12))

    min_cfgs = [
        ("H0_Verbose_SameTopic_Control (95% Terse + 5% Verbose sci.space)", sp_verb),
        ("H1_Hidden_Minority_Med (95% sci.space + 5% sci.med)", md_all),
        ("H1_Hidden_Minority_Politics (95% sci.space + 5% talk.politics.mideast)", pl_all),
    ]
    min_rows = []
    for ci, (cname, mpool) in enumerate(min_cfgs):
        c_ar, a_ar, o_gp, snrs, rejs = [], [], [], [], []
        for t in range(T_minority):
            rt = np.random.default_rng(MASTER_SEED + 2000 + ci * 200 + t)
            Xo = np.vstack([
                eval_sp[rt.choice(len(eval_sp), size=N_mj, replace=True)],
                mpool[rt.choice(len(mpool), size=N_mn, replace=True)],
            ]).astype(np.float64)
            yb = np.array([0] * N_mj + [1] * N_mn, dtype=np.int32)

            Dcm = squareform(chord_cosine_pdist(simplex_closure(Xo)))
            c_ar.append(float(adjusted_rand_score(yb, AgglomerativeClustering(2, metric="precomputed", linkage="average").fit_predict(Dcm))))

            Zo = PCA(n_components=5, random_state=MASTER_SEED).fit_transform(scale_invariant_eb_clr(Xo[:, :D_core], 0.15))
            Dam = squareform(pdist(Zo, metric="euclidean"))
            a_ar.append(float(adjusted_rand_score(yb, AgglomerativeClustering(2, metric="precomputed", linkage="average").fit_predict(Dam))))

            go = exact_h0_chimera_gap(Zo)
            o_gp.append(go)
            snrs.append(go / max(med_rg, 1e-12))
            rejs.append(int(((1.0 + float(np.sum(ref_gaps >= go - 1e-12))) / (B_ref_null + 1.0)) <= 0.05))

        rr = float(np.mean(rejs))
        min_rows.append({
            "Real_Corpus_Audit_Condition": cname,
            "Sample_Composition": f"{N_mj} Majority (95%) + {N_mn} Minority (5%)",
            "Vocabulary_Dim_D": D_core + D_aux,
            "Replications_T": T_minority,
            "HeldOut_Null_Calib_Tau95": tau95,
            "Full_Cosine_ARI_Mean": float(np.mean(c_ar)),
            "Full_Cosine_ARI_MCSE": float(np.std(c_ar, ddof=1) / np.sqrt(T_minority)),
            "Screened_CoDA_ARI_Mean": float(np.mean(a_ar)),
            "Screened_CoDA_ARI_MCSE": float(np.std(a_ar, ddof=1) / np.sqrt(T_minority)),
            "TDA_Obs_Gap_Mean": float(np.mean(o_gp)),
            "TDA_HeldOut_Null_Median": med_rg,
            "SNR_Topo_Mean": float(np.mean(snrs)),
            "SNR_Topo_MCSE": float(np.std(snrs, ddof=1) / np.sqrt(T_minority)),
            "SplitHalf_Detection_Rate_a0.05": rr,
            "SplitHalf_Detection_MCSE": float(np.sqrt(rr * (1.0 - rr) / T_minority)),
        })
        print(f"     [{cname[:40]:40s}] CosARI={np.mean(c_ar):.3f} | CoDA_ARI={np.mean(a_ar):.3f} | SNR={np.mean(snrs):.3f} | Detect={rr:.3f}")

    df_min = pd.DataFrame(min_rows)
    df_min.to_csv(f"{csv_dir}/table_s6e_real_minority_tda_audit.csv", index=False)

    # --- Figure S6a: Protocol A vs. Protocol B ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    fig.suptitle(f"Listings S6A-S6B: 20 Newsgroups Validation - Protocol A vs. Protocol B (B={B_boot})", fontsize=12, fontweight="bold")
    cdf = df_ab[df_ab["Protocol"] == "Shared_Core_Baseline"]
    pa = pd.concat([cdf, df_ab[df_ab["Protocol"] == "Protocol_A_Observed_Boilerplate"]])
    pb = pd.concat([cdf, df_ab[df_ab["Protocol"] == "Protocol_B_Synthetic_Fillers"]])

    ax = axes[0, 0]
    ax.errorbar(pa["Dimensions_D"], pa["Full_Cos_Contrast_Pt"], yerr=1.96 * pa["Full_Cos_Contrast_SE"], fmt="o-", color="#D55E00", lw=2, capsize=3, label="Protocol A: Cosine $C_{\\cos}$")
    ax.errorbar(pb["Dimensions_D"], pb["Full_Cos_Contrast_Pt"], yerr=1.96 * pb["Full_Cos_Contrast_SE"], fmt="s--", color="#0072B2", lw=2, capsize=3, label="Protocol B: Cosine $C_{\\cos}$")
    ax.errorbar(pa["Dimensions_D"], pa["Screened_CoDA_Contrast_Pt"], yerr=1.96 * pa["Screened_CoDA_Contrast_SE"], fmt="^-", color="#009E73", lw=2, capsize=3, label="Screened CoDA $C_{\\mathrm{sub}}$")
    ax.set_xlabel("Vocabulary Size $D$"); ax.set_ylabel("Distance Contrast ($\\sigma_d/\\mu_d$)"); ax.set_title("(a) Distance Contrast Decay vs. CoDA Restoration")
    ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(pa["Dimensions_D"], pa["Eigs_Above_MP"], "o-", color="#D55E00", lw=2.2, label="Protocol A: Eigs $> \\lambda_+$ (Confounded)")
    ax.plot(pb["Dimensions_D"], pb["Eigs_Above_MP"], "s--", color="#0072B2", lw=2.2, label="Protocol B: Eigs $> \\lambda_+$ (Orthogonal)")
    ax.axhline(5.0, color="#009E73", ls=":", lw=1.5, label="True Topic Rank ($K=5$)")
    ax.set_xlabel("Vocabulary Size $D$"); ax.set_ylabel("Eigenvalues $> \\lambda_+$"); ax.set_title("(b) Marchenko-Pastur Spectral Audit")
    ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=8)

    for ax, dsub, ttl, pcol in [(axes[1, 0], pa, "(c) Protocol A: Observed Paradata Dilution", "#CC79A7"),
                                (axes[1, 1], pb, "(d) Protocol B: Synthetic Neutral Fillers", "#0072B2")]:
        ax.errorbar(dsub["Dimensions_D"], dsub["Full_Cos_ARI_Pt"], yerr=1.96 * dsub["Full_Cos_ARI_SE"], fmt="o--", color="#D55E00", lw=2, capsize=3, label="Full Cosine k-means++")
        ax.errorbar(dsub["Dimensions_D"], dsub["Blind_StdPCA_ARI_Pt"], yerr=1.96 * dsub["Blind_StdPCA_ARI_SE"], fmt="s-.", color=pcol, lw=2, capsize=3, label="Blind Standardized PCA ($M=5$)")
        ax.errorbar(dsub["Dimensions_D"], dsub["Screened_CoDA_ARI_Pt"], yerr=1.96 * dsub["Screened_CoDA_ARI_SE"], fmt="^-", color="#009E73", lw=2.3, capsize=3, label="Screened CoDA GBM-CLR")
        ax.set_xlabel("Vocabulary Size $D$"); ax.set_ylabel("5-Topic ARI ($\\pm 1.96$ SE)"); ax.set_title(ttl)
        ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s6a_protocol_AB_20newsgroups_validation.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s6a_protocol_AB_20newsgroups_validation.pdf")
    plt.close(fig)

    # --- Figure S6b: Real Outlier Illusion & 5% Minority TDA Audit ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle("Listings S6A-S6B: Real-Corpus Silhouette Illusion & Split-Half 5% Minority TDA Audit", fontsize=12, fontweight="bold")

    ax = axes[0]
    xd = df_ill["Vocabulary_Dim_D"].to_numpy()
    ax.errorbar(xd, df_ill["RealOutlier5pct_Cos_Silhouette_Mean"], yerr=1.96 * df_ill["RealOutlier5pct_Cos_Silhouette_SE"], fmt="^-", color="#009E73", lw=2.2, capsize=3, label="5% Burst Posts: Silhouette (Illusion)")
    ax.errorbar(xd, df_ill["Clean_Cos_Silhouette_Mean"], yerr=1.96 * df_ill["Clean_Cos_Silhouette_SE"], fmt="o-", color="#0072B2", lw=2, capsize=3, label="Clean Posts: Silhouette")
    ax.errorbar(xd, df_ill["Clean_True_Topic_ARI_Mean"], yerr=1.96 * df_ill["Clean_True_Topic_ARI_SE"], fmt="o--", color="#0072B2", lw=1.8, capsize=3, label="Clean Posts: True Topic ARI")
    ax.errorbar(xd, df_ill["RealOutlier5pct_True_Topic_ARI_Mean"], yerr=1.96 * df_ill["RealOutlier5pct_True_Topic_ARI_SE"], fmt="^:", color="#D55E00", lw=2.2, capsize=3, label="5% Burst Posts: True ARI ($\\rightarrow 0$)")
    ax.set_xlabel("Vocabulary Size $D$ (sci.med vs. sci.space)"); ax.set_ylabel("Silhouette / True Topic ARI"); ax.set_title("(a) Real-Corpus Evaluation Illusion")
    ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=8)

    ax = axes[1]
    xp = np.arange(len(df_min)); w = 0.25
    ax.bar(xp - w, df_min["Full_Cosine_ARI_Mean"], width=w, color="#D55E00", label="Full Cosine ARI")
    ax.bar(xp, df_min["Screened_CoDA_ARI_Mean"], width=w, color="#0072B2", label="Screened CoDA ARI")
    ax.bar(xp + w, df_min["SplitHalf_Detection_Rate_a0.05"], width=w, color="#009E73", label="TDA Split-Half Power ($\\alpha=0.05$)")
    ax.axhline(0.05, color="gray", ls=":", lw=1.3, label="Nominal $\\alpha=0.05$")
    ax.set_xticks(xp); ax.set_xticklabels(["Verbose Same-Topic\n(Null Control)", "95% Space +\n5% Med Minority", "95% Space +\n5% Politics Minority"], fontsize=8.5)
    ax.set_ylim(-0.05, 1.12); ax.set_ylabel("ARI / TDA Detection Rate"); ax.set_title("(b) Real-Corpus 5% Minority Specificity & Power")
    ax.grid(True, axis="y", ls="--", alpha=0.4); ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/fig_s6b_real_illusion_and_minority_audit.png", dpi=300)
    fig.savefig(f"{fig_dir}/fig_s6b_real_illusion_and_minority_audit.pdf")
    plt.close(fig)

    return df_prov, df_ab, df_sens, df_ill, df_min
