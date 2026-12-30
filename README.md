# Spatial Distortion of Statistical Homogeneity: $L_2$ Norm Domination, Metric Illusions, and the Ineffectiveness of Smoothing in Compositional Text Mining

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Precision](https://img.shields.io/badge/Arithmetic-IEEE--754%20float64-teal.svg)](#numerical-precision--algorithmic-design)
[![Methodology](https://img.shields.io/badge/Protocol-ADEMP%20%26%20MCSE-success.svg)](#reproducibility-mapping-listings-s0s6b)
[![RNG](https://img.shields.io/badge/RNG-NumPy%20PCG64%20(Seed%2042)-orange.svg)](#reproducibility-mapping-listings-s0s6b)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Official verification code, Monte Carlo simulation suites, real-world corpus validation pipelines, tabular outputs (`.csv`), and publication figures (`.png` / `.pdf`) accompanying the manuscript:

> **Spatial Distortion of Statistical Homogeneity: $L_2$ Norm Domination, Metric Illusions, and the Ineffectiveness of Smoothing in Compositional Text Mining**  
> Yasuko Kawahata (Faculty of Sociology, Rikkyo University, Tokyo, Japan)

---

## 1. Overview and Epistemological Scope

Standard unsupervised text mining workflows routinely map heavy-tailed document frequency vectors into similarity matrices using the cosine metric, project them onto low-dimensional manifolds via Uniform Manifold Approximation and Projection (UMAP), and evaluate partition quality using relative internal indices such as the Silhouette Score. This repository provides a three-part computational and mathematical verification suite demonstrating how Zipfian overdispersion distorts the $L_2$-normalized cosine geometry on the probability simplex ($\mathcal{S}^D$), and evaluates an auditing framework grounded in **Compositional Data Analysis (CoDA; Aitchison geometry)** and **Topological Data Analysis (TDA; $0$-dimensional Persistent Homology)**.

Building on the simulation reporting architecture established for high-dimensional ordinal survey spaces in Kawahata (*Appl. Sci.* 2026, *16*, 11988; `10.3390/app162311988`), all experiments follow the **ADEMP** (*Aims, Data-generating mechanisms, Estimands, Methods, Performance measures*) standard with explicit **Monte Carlo Standard Error (MCSE)** bounds and maintain a strict distinction among three epistemic categories:

1. **Analytical Asymptotic Laws (Propositions 1–5):** Formally derived properties on $\mathcal{S}^D$, including quadratic $\mathcal{O}(m^{-2})$ suppression of orthogonal non-hub variance under cosine normalization, dimension-invariant $p^{-\alpha}$ leading dominance after Top-$p$ frequency truncation, invariance of Centered Log-Ratio (CLR) pairwise distances to shared multiplicative bursts, closed-form $\sqrt{D}$ scaling of the Aitchison Chimera Gap ($\Gamma_C$) and scale-free convergence of the Topological Signal-to-Noise Ratio ($\mathrm{SNR}_{\mathrm{topo}}$), and outlier-driven Silhouette inflation.
2. **Context-Dependent Operational Diagnostics:** Calibrated auditing indicators—including Relative Distance Contrast ($C_{\cos} = \sigma_d / \mu_d$), fixed $\mathrm{SNR}_{\mathrm{topo}}$ cutoffs ($\tau_{\mathrm{safe}}$), non-parametric column-permutation $p$-values, and split-half homogeneous reference quantiles—evaluated across sensitivity grids as data-dependent diagnostics rather than universal constants.
3. **Empirical Benchmark Observations:** Multi-trial synthetic evaluations ($D \in [2, 50000]$, $N \in [200, 50000]$) and disjoint split-half real-world validations on the public `20 Newsgroups` corpus comparing strictly observed Usenet header/quote/stopword paradata (**Protocol A**) against controlled semi-synthetic orthogonal neutral fillers (**Protocol B**).

---

## 2. Numerical Precision & Algorithmic Design

To prevent numerical truncation artifacts from confounding geometric and topological measurements, the verification kernels implement three safeguards:

* **Cancellation-Free `float64` Chord Cosine Metric:** Standard inner-product implementations $1 - \langle \mathbf{u}, \mathbf{v}\rangle / (\Vert{}\mathbf{u}\Vert{}_2 \Vert{}\mathbf{v}\Vert{}_2)$ suffer from catastrophic floating-point cancellation at large hub multipliers ($m \ge 10^8$, collapsing to exact `0.0`). Our kernels evaluate cosine distances in IEEE-754 `float64` via the exact unit-sphere chord identity:
  $$d_{\cos}(\mathbf{u}, \mathbf{v}) = \frac{1}{2}\left\Vert{}\frac{\mathbf{u}}{\Vert{}\mathbf{u}\Vert{}_2} - \frac{\mathbf{v}}{\Vert{}\mathbf{v}\Vert{}_2}\right\Vert{}_2^2$$
  preserving machine-epsilon relative accuracy ($\approx 10^{-16}$), as audited in `table_s0_precision_audit.csv`.
* **Exact `float64` $H_0$ Kruskal MST & Prefix-Minimum Wasserstein Solver:** Rather than casting distance matrices to `float32` or dropping zero-length edges in sparse graph wrappers, $0$-dimensional Vietoris–Rips death times are extracted in `float64` directly from Kruskal's Minimum Spanning Tree (`scipy.cluster.hierarchy.linkage(..., method="single")`), and $H_0$ $1$-Wasserstein deviations ($W_{H_0}$) are computed via a vectorized prefix-minimum dynamic programming solver verified against Hungarian bipartite matching (`linear_sum_assignment`) to $\sim 10^{-13}$. Higher-dimensional loop persistence ($W_{H_1}$) is evaluated via `ripser(maxdim=1)`.
* **Deterministic Parallel Seeding (`PCG64` / `SeedSequence`):** Every Monte Carlo trial and bootstrap draw is generated from independent `numpy.random.SeedSequence` streams anchored at `MASTER_SEED = 42`, ensuring bit-reproducible parallel execution across `joblib` workers.

---

## 3. Repository Structure

The verification pipeline is organized into three modular Google Colab runner suites (**Part 1: `Listings S0–S2`**, **Part 2: `Listings S3–S5`**, **Part 3: `Listings S6A–S6B`**), which automatically merge into a unified master archive (`All_Listings_S0_S6B_Master_Results/`):

```text
Spatial-Distortion-of-Statistical-Homogeneity/
├── README.md
├── colab_runners/
│   ├── run_part1_listings_s0_s2.py               # Part 1 Colab Runner (Listings S0-S2)
│   ├── run_part2_listings_s3_s5.py               # Part 2 Colab Runner (Listings S3-S5)
│   └── run_part3_listings_s6a_s6b_and_merge.py   # Part 3 Colab Runner (Listings S6A-S6B + Merger)
├── scripts/
│   ├── core_compositional_tda.py                 # Core float64 Simplex, Chord Cosine & H0 TDA Kernel
│   ├── core_compositional_tda_ext.py             # CoDA Zero-Imputation & Voronoi-MaxMin Landmark Kernel
│   ├── core_compositional_tda_s6.py              # Scale-Invariant EB-CLR & Fast BLAS SVD Kernel
│   ├── Listing_S0_simplex_collapse.py            # H1-H3 Multi-Trial MCSE & Reverse-Sigmoid Phase Fit
│   ├── Listing_S1_truncation_smoothing.py        # H4 Fractal Cutoff Grid & Val. 1 Smoothing Benchmark
│   ├── Listing_S2_illusion_calibration.py        # Val. 3 Silhouette Illusion & Val. 2 / tau_safe Calibration
│   ├── Listing_S3_macro_n_landmark.py            # Macroscopic Sample-Size N Scaling & Landmark TDA
│   ├── Listing_S4_controlled_minority.py         # Controlled Minority Specificity, Power, ARI & Copula rho
│   ├── Listing_S5_ten_pipeline_coda.py           # 10-Pipeline NLP Benchmark & 5-Method CoDA Zero Handling
│   ├── Listing_S6A_real_corpus_routeA.py         # 20 Newsgroups Provenance & Disjoint Layer Extraction
│   └── Listing_S6B_protocol_AB_validation.py     # Protocol A vs. B Paired Bootstraps & Real-Corpus Audits
├── csv/
│   ├── table_s0_precision_audit.csv
│   ├── table_s0a_h1_h3_mcse.csv
│   ├── table_s0b_sigmoid_phase_transition.csv
│   ├── table_s0b_phase_grid_points.csv
│   ├── table_s1a_h4_fractal_truncation_mcse.csv
│   ├── table_s1b_val1_smoothing_chimera_mcse.csv
│   ├── table_s2a_val3_silhouette_illusion_mcse.csv
│   ├── table_s2b_val3_spike_sensitivity_grid.csv
│   ├── table_s2c_val2_scale_invariance_mcse.csv
│   ├── table_s2d_tau_safe_threshold_calibration.csv
│   ├── table_s3a_macro_n_invariance_mcse.csv
│   ├── table_s3b_landmark_tda_scalability.csv
│   ├── table_s4a_controlled_minority_power_ari.csv
│   ├── table_s4b_minority_fraction_scan.csv
│   ├── table_s5a_ten_pipeline_nlp_benchmark.csv
│   ├── table_s5b_coda_zero_imputation_benchmark.csv
│   ├── table_s6a_provenance_summary.csv
│   ├── table_s6b_protocol_AB_split_validation.csv
│   ├── table_s6c_protocol_AB_sensitivity.csv
│   ├── table_s6d_real_outlier_illusion_audit.csv
│   ├── table_s6e_real_minority_tda_audit.csv
│   ├── table_c1_reproducibility_manifest.csv
│   ├── table_c2_s3_s5_reproducibility_manifest.csv
│   ├── table_c3_s6_reproducibility_manifest.csv
│   └── table_c_master_reproducibility_manifest.csv
└── figures/
    ├── fig_s0_h1_h3_phase_mcse.[png|pdf]
    ├── fig_s1_truncation_smoothing_mcse.[png|pdf]
    ├── fig_s2a_evaluation_illusion_ari_mcse.[png|pdf]
    ├── fig_s2b_tau_calibration_power_mcse.[png|pdf]
    ├── fig_s0_s2_ademp_mcse_verification.[png|pdf]
    ├── fig_s3_macro_n_landmark_scalability.[png|pdf]
    ├── fig_s4_controlled_minority_power_ari.[png|pdf]
    ├── fig_s5_ten_pipeline_coda_benchmark.[png|pdf]
    ├── fig_s3_s5_ademp_mcse_verification.[png|pdf]
    ├── fig_s6a_protocol_AB_20newsgroups_validation.[png|pdf]
    └── fig_s6b_real_illusion_and_minority_audit.[png|pdf]
```

---

## 4. Reproducibility Mapping (`Listings S0–S6B`)

The table below maps every script and supplementary listing to its target hypotheses, output CSV tables, figures, replication counts ($T$ or bootstrap resamples $B$), and deterministic seeding scheme (values reflect the calibrated simulation settings; empirical thresholds shift systematically with signal-to-noise ratio, correlation structure, and corpus sparsity):

| Suite / Listing | Target Hypothesis / Audit | Executable Module | Principal Output CSVs | Output Figures (`.png` & `.pdf`) | Replications ($T$ / $B$) & RNG Scheme |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core Audit** | IEEE-754 cancellation, DP vs. Hungarian $W_{H_0}$, Prop. 3 & Prop. 4 checks | `core_compositional_tda.py` | `table_s0_precision_audit.csv` | — | Exact algebraic + $2\times 10^6$ MC draw (`PCG64(42)`) |
| **Listing S0** *(Part 1)* | **H1–H3**: Topological collapse ($W_{H_0}, W_{H_1}$), rank decoupling ($\rho$), hubness, trustworthiness & sigmoid phase fit | `Listing_S0_simplex_collapse.py` | `table_s0a_h1_h3_mcse.csv`<br>`table_s0b_sigmoid_phase_transition.csv`<br>`table_s0b_phase_grid_points.csv` | `fig_s0_h1_h3_phase_mcse` | $T=50\text{--}100$ (ambient), $T=20$ (UMAP/$H_1$), $T=120$ (phase grid); `SeedSequence([42, 100..102, ...])` |
| **Listing S1** *(Part 1)* | **H4 & Val. 1**: Top-$p$ fractal truncation ($p \in [1\%, 20\%]$) & 4-smoother Chimera audit | `Listing_S1_truncation_smoothing.py` | `table_s1a_h4_fractal_truncation_mcse.csv`<br>`table_s1b_val1_smoothing_chimera_mcse.csv` | `fig_s1_truncation_smoothing_mcse` | $T=30\text{--}60$ (H4), $T=40\text{--}80$ (TDA), $T=20$ (UMAP); `SeedSequence([42, 200..211, ...])` |
| **Listing S2** *(Part 1)* | **Val. 2, Val. 3 & $\tau_{\mathrm{safe}}$**: Silhouette illusion vs. true ARI, scale invariance & permutation null calibration | `Listing_S2_illusion_calibration.py` | `table_s2a_val3_silhouette_illusion_mcse.csv`<br>`table_s2b_val3_spike_sensitivity_grid.csv`<br>`table_s2c_val2_scale_invariance_mcse.csv`<br>`table_s2d_tau_safe_threshold_calibration.csv` | `fig_s2a_evaluation_illusion_ari_mcse`<br>`fig_s2b_tau_calibration_power_mcse`<br>`fig_s0_s2_ademp_mcse_verification` | $T=40\text{--}120$; $T=80 \times B_{\mathrm{perm}}=99$ (calibration); `SeedSequence([42, 300..320, ...])` |
| **Listing S3** *(Part 2)* | **Macro-$N$ & Challenge 2**: Sample-size invariance ($N \le 50,000$) & $O(N L D)$ Voronoi-MaxMin Landmark TDA | `Listing_S3_macro_n_landmark.py` | `table_s3a_macro_n_invariance_mcse.csv`<br>`table_s3b_landmark_tda_scalability.csv` | `fig_s3_macro_n_landmark_scalability` | Sequential $t=20\text{--}40$ ($\mathrm{MCSE} \le 0.015$); $T=10\text{--}20$ ($L=120$ landmarks); `SeedSequence([42, 3001..3002, ...])` |
| **Listing S4** *(Part 2)* | **Controlled Minority**: Specificity ($\Delta_{\mathrm{sep}}=0$) vs. Power ($\Delta_{\mathrm{sep}}>0$), Minority F1, ARI & copula $\rho$ | `Listing_S4_controlled_minority.py` | `table_s4a_controlled_minority_power_ari.csv`<br>`table_s4b_minority_fraction_scan.csv` | `fig_s4_controlled_minority_power_ari` | $T=25\text{--}50$ ($D \times \Delta_{\mathrm{sep}} \times \rho$); $T=60$ ($\pi_{\min} \in [1\%, 25\%]$); `SeedSequence([42, 4001..4002, ...])` |
| **Listing S5** *(Part 2)* | **H5 & Challenge 1**: 10-pipeline NLP benchmark under boilerplate confounders & 5 CoDA zero-handling methods | `Listing_S5_ten_pipeline_coda.py` | `table_s5a_ten_pipeline_nlp_benchmark.csv`<br>`table_s5b_coda_zero_imputation_benchmark.csv` | `fig_s5_ten_pipeline_coda_benchmark`<br>`fig_s3_s5_ademp_mcse_verification` | $T=20\text{--}40$ (10 pipelines), $T=15\text{--}30$ (5 CoDA zero methods up to $D=25,000$); `Seed 42` |
| **Listings S6A–S6B** *(Part 3)* | **Empirical Validation**: `20 Newsgroups` Protocol A (observed paradata) vs. Protocol B (synthetic fillers), real burst illusion & $5\%$ minority audit | `Listing_S6A_real_corpus_routeA.py`<br>`Listing_S6B_protocol_AB_validation.py` | `table_s6a_provenance_summary.csv`<br>`table_s6b_protocol_AB_split_validation.csv`<br>`table_s6c_protocol_AB_sensitivity.csv`<br>`table_s6d_real_outlier_illusion_audit.csv`<br>`table_s6e_real_minority_tda_audit.csv` | `fig_s6a_protocol_AB_20newsgroups_validation`<br>`fig_s6b_real_illusion_and_minority_audit` | $N=1,000$ posts, $B=200$ paired bootstraps, $100$ order permutations, $T=60$ vs. $B_{\mathrm{ref}}=199$ split-half null (`Seeds 42, 42+9001, 42+777`) |

---

## 5. Summary of the Three Verification Suites

### Part 1: `Listings S0–S2` (Core Hypotheses H1–H4, Smoothing Failure, Evaluation Illusion & Threshold Calibration)
* **Phase Transition of Topological Collapse & Rank Decoupling (`Listing S0`):** Tracks 1-Wasserstein homological deviations ($W_{H_0}, W_{H_1}$), Spearman's rank correlation ($\rho$), $k$-NN Hubness Skewness, and local Trustworthiness across $D \in [2, 25000]$, fitting reverse-sigmoid curves $V(x) = [1 + \exp(\kappa(x - x_{50}))]^{-1}$ over $x = \log_{10}(D)$ across Zipf exponents $\alpha \in \{0.5, 0.8, 1.0, 1.2\}$.
* **Fractal Ineffectiveness of Top-$p$ Truncation & Univariate Smoothers (`Listing S1`):** Verifies Proposition 2 ($w_{\mathrm{new}}/w_D \to p^{-\alpha}$) across $p \in \{1\%, 5\%, 10\%, 20\%\}$ and benchmarks four univariate transformations (`Unsmoothed`, `Log1p`, `Sqrt_Hellinger`, `Sublinear_TFIDF`), showing that UMAP centroid separation degrades at high $D$ while the Aitchison TDA Chimera Gap ($\Gamma_C$) tracks $\sqrt{D(\sigma_A^2+\sigma_B^2)} = 0.7128\sqrt{D}$.
* **Evaluation Illusion & Non-Parametric $\tau_{\mathrm{safe}}$ Calibration (`Listing S2`):** Demonstrates the scissor crossover in which $5\%$ single-feature outlier spikes inflate Cosine Silhouette Scores ($>0.83$) while driving true subpopulation recovery ($\mathrm{ARI}$) toward zero, and calibrates $\mathrm{SNR}_{\mathrm{topo}}$ across $\tau_{\mathrm{safe}} \in [1.05, 2.50]$ alongside column-wise simplex permutation tests ($B_{\mathrm{perm}}=99$).

### Part 2: `Listings S3–S5` (Macroscopic $N$-Invariance, Landmark TDA, Controlled Mixtures & CoDA Zero Handling)
* **Sample-Size Invariance & Sub-Quadratic Landmark TDA (`Listing S3`):** Confirms under sequential $\mathrm{MCSE} \le 0.015$ stopping that scaling corpus size up to $N = 50,000$ does not restore full-space cosine clustering, and benchmarks an $O(N L D)$ BLAS-accelerated **Voronoi-Refined MaxMin Landmark TDA** ($L=120$) that captures $0.5\%$ rare semantic minorities without allocating dense $N \times N$ matrices (addressing Challenge 2).
* **Controlled Subpopulation Mixtures (`Listing S4`):** Evaluates both specificity ($\Delta_{\mathrm{sep}}=0$, document-volume disparity without compositional divergence) and statistical power ($\Delta_{\mathrm{sep}} \in \{1.5, 3.0, 4.5\}$) across $D \in [100, 10000]$, Gaussian copula feature correlation $\rho \in \{0.0, 0.3\}$, and minority shares down to $\pi_{\min} = 1\%$.
* **10-Pipeline NLP Benchmark & 5-Method CoDA Zero Imputation (`Listing S5`):** Benchmarks Raw BoW, Log1p-TF, Full TF-IDF, Okapi BM25, $L_1$ Simplex $k$-medians, Hellinger, Jensen–Shannon Divergence (JSD), TF-IDF Cosine UMAP, unscreened Blind LSA (TruncatedSVD), and domain-screened CoDA GBM-CLR on discrete multinomial word counts ($95\%\text{--}99.4\%$ zeros) with correlated boilerplate confounders. Evaluates five CoDA zero protocols (`uniform_1e10`, `adaptive_eps`, `mult_uniform`, `rclr`, `gbm_bayes`) up to $D = 25,000$ to mitigate high-dimensional uniform pseudocount drift (addressing Challenge 1).

### Part 3: `Listings S6A–S6B` (Real-World `20 Newsgroups` Protocol A vs. Protocol B Split Validation)
* **Provenance & Zero-Leakage Layer Separation (`Listing S6A`):** Decomposes raw posts from five `20 Newsgroups` categories (`comp.graphics`, `rec.sport.baseball`, `sci.med`, `sci.space`, `talk.politics.mideast`; $N=1,000$) into clean message bodies versus observed RFC-822 headers (`From`, `Organization`, `Lines`, `NNTP-Posting-Host`), quoted reply blocks (`>`), and functional stopwords without label access.
* **Protocol A vs. Protocol B Paired Bootstraps (`Listing S6B`):** Contrasts strictly observed paradata dilution (**Protocol A**, containing no synthetic features) against controlled i.i.d. Poisson neutral fillers (**Protocol B**, `seed = 42 + 9001`) across $B=200$ paired bootstrap resamples, $100$ auxiliary inclusion-order permutations, and $K_{\mathrm{clus}} \in \{4, 5, 6\}$. Under Protocol A, correlated institutional/header paradata generate extra correlation eigenvalues above the Marchenko–Pastur bound $\lambda_+ = (1+\sqrt{D/N})^2$ that degrade blind standardized PCA, whereas domain-screened CoDA log-ratio subspace projection restores topic congruence.
* **Real-Corpus Silhouette Illusion & Split-Half $5\%$ Minority Audit (`Listing S6B`):** Verifies Silhouette inflation under $5\%$ observed high-burst posts (`sci.med` vs. `sci.space`) and audits $5\%$ hidden semantic minorities against a disjoint split-half homogeneous reference distribution ($B_{\mathrm{ref}}=199$) using scale-invariant empirical-Bayes simplex shrinkage CLR.

---

## 6. Reproduction Instructions

### Option A: Google Colab (Recommended)
1. Open a new Python 3 Google Colab notebook.
2. Paste and run **Part 1** (`run_part1_listings_s0_s2.py`), **Part 2** (`run_part2_listings_s3_s5.py`), and **Part 3** (`run_part3_listings_s6a_s6b_and_merge.py`) in three sequential cells.
3. Each cell installs required packages automatically, caches intermediate CSVs for resume safety, exports its individual `.zip` archive, and **Part 3 automatically merges all three suites** into `All_Listings_S0_S6B_Master_Results.zip` together with `table_c_master_reproducibility_manifest.csv`.

### Option B: Local Command-Line Execution (Linux / macOS / Windows)
```bash
# 1. Create and activate a clean virtual environment (Python 3.10 - 3.12 recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install scientific dependencies
pip install --upgrade pip
pip install "numpy>=1.26.0" "scipy>=1.12.0" "pandas>=2.2.0" \
            "scikit-learn>=1.4.0" "umap-learn>=0.5.5" \
            "ripser>=0.6.8" "persim>=0.3.5" "joblib>=1.3.2" "matplotlib>=3.8.0"

# 3. Execute the three verification suites sequentially
python3 colab_runners/run_part1_listings_s0_s2.py
python3 colab_runners/run_part2_listings_s3_s5.py
python3 colab_runners/run_part3_listings_s6a_s6b_and_merge.py
```

---

## 7. Data Provenance

* **Synthetic Benchmarks (`Listings S0–S5`):** Generated programmatically on the fly from `numpy.random.default_rng` (`PCG64`) using `SeedSequence` hierarchies anchored at `MASTER_SEED = 42`.
* **Empirical Text Corpus (`Listings S6A–S6B`):** Publicly archived **20 Newsgroups** dataset (`scikit-learn` `fetch_20newsgroups(subset="all", remove=())`, originally curated by Ken Lang). If an execution environment blocks outbound network access, `Listing_S6A_real_corpus_routeA.py` includes a deterministic structural Usenet fallback mirror and records the active provenance class explicitly in `table_s6a_provenance_summary.csv`.

---

## 8. Citation

If you use these verification scripts, mathematical diagnostics, or benchmark protocols in your research, please cite:

```bibtex
@article{Kawahata2026SpatialDistortion,
  author  = {Kawahata, Yasuko},
  title   = {Spatial Distortion of Statistical Homogeneity: {$L_2$} Norm Domination, Metric Illusions, and the Ineffectiveness of Smoothing in Compositional Text Mining},
  year    = {2026},
  note    = {Code and reproducibility archive: \url{[https://github.com/RUDATAScience/Spatial-Distortion-of-Statistical-Homogeneity](https://github.com/RUDATAScience/Spatial-Distortion-of-Statistical-Homogeneity)}}
}

@article{Kawahata2026SpuriousHomogeneity,
  author  = {Kawahata, Yasuko},
  title   = {Identifying Phase Transitions and Empirical Thresholds of Spurious Homogeneity: Structural Collapse of Subpopulations in High-Dimensional Survey Data},
  journal = {Applied Sciences},
  volume  = {16},
  number  = {23},
  pages   = {11988},
  year    = {2026},
  doi     = {10.3390/app162311988}
}
```

---

## 9. License

* **Source Code (`.py`):** Released under the [MIT License](https://opensource.org/licenses/MIT).
* **Tabular Outputs & Figures (`.csv`, `.png`, `.pdf`):** Released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.
