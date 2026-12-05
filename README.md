# Information-Context Complementarity in Digital Platforms

### Spatially Heterogeneous Associations of Amenity Bundles with Short-Term Rental Pricing

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

Technical documentation, code, input data and result files for the study **"Information-Context Complementarity in Digital Platforms: Spatially Heterogeneous Associations of Amenity Bundles with Short-Term Rental Pricing."**

All estimates in this repository are **associations** from a cross-sectional, single-market sample. They should not be read as causal effects.

---

## 1. Overview

The study asks how a platform's standardized information architecture (the amenity list shown on every listing) interacts with local market context to shape the price associated with disclosed information. It formalizes Information-Context Complementarity (ICC) through testable boundary conditions and evaluates them on Inside Airbnb listings for Hong Kong.

| Item | Specification |
|---|---|
| Data source | Inside Airbnb, Hong Kong (listings, reviews) |
| Analytical sample | 2,927 listings (complete on price, coordinates, review score) |
| Outcomes | `log_price` (nightly price in HKD); `review_scores_rating` (descriptive and autocorrelation checks only) |
| Focal regressors | 10 amenity-category counts from an a priori 11-category taxonomy (the 11th, "Other", enters as a control count) |
| Spatial model | Geographically weighted regression (GWR), single adaptive bisquare bandwidth |
| Machine-learning cross-check | XGBoost with TreeSHAP, compared with GWR on a common scale |
| Inference | HC3; clustering on districts, 1-km and 2-km grids; wild cluster bootstrap; Benjamini–Hochberg correction |

### Summary of reported findings

| Question | Result |
|---|---|
| Which bundles are priced? | Essential_Tech and Outdoor_Recreation have positive associations in all specifications. Climate_Control, Safety_Security, Kitchen_Dining, Bedding_Comfort and Business_Work do not show robust positive associations. |
| Is the association spatially heterogeneous? | Local-coefficient variation exceeds chance for Essential_Tech and Outdoor_Recreation (permutation q = .010) and for the binary Accessibility indicator. The remaining seven bundles do not differ from random coordinates. |
| Does centrality (CBD) condition the association? | No business-amenity premium is observed in the central business area. Essential_Tech is suggestive and sensitive to the CBD radius. |
| Does local supply composition condition the association? | Exploratory: the Outdoor_Recreation association is larger where fewer neighboring listings offer it. |
| Do GWR and SHAP agree? | They agree on average effects. Agreement on local deviations is weak to moderate and clearly positive only for Essential_Tech. |

---

## 2. Repository structure

```text
ICC-Digital-Platforms/
│
├── README.md                              # This document
├── .gitignore
├── Code.ipynb                             # Notebook: Stage 1-2 (networks, clustering) and exploratory ESDA/MGWR/SHAP
│
├── listings.csv                           # Inside Airbnb listings (Hong Kong)
├── listings_Add_Amenity.xlsx              # Listings with parsed amenity categories
├── reviews.csv                            # Inside Airbnb reviews
├── calendar.csv.gz                        # Inside Airbnb calendar (not used in the reported estimates)
├── neighbourhoods.csv                     # District list
├── neighbourhoods.geojson                 # District boundary polygons
│
├── STAGE 1&2_outputs/                     # Outputs of Code.ipynb, Stages 1-2
│   ├── amenity_frequencies.csv
│   ├── amenity_communities.csv
│   ├── stage1_amenity_features.csv
│   ├── clustering_model_comparison.csv
│   ├── clustering_bootstrap_ari.csv
│   ├── cluster_profiles.csv
│   ├── fig_amenity_network.png
│   ├── fig_clustering_results.png
│   ├── icc_comprehensive_report.txt
│   └── icc_log.txt
│
├── STAGE 3&4_outputs/                     # Outputs of Code.ipynb, Stages 3-4 (exploratory)
│   ├── ESDA_KDE_Heatmaps.png
│   ├── ESDA_Hotspots.png
│   ├── Interactive_Map_log_price.html
│   ├── Interactive_Map_review_scores_rating.html
│   ├── Interactive_Map_<Category>.html    # one per amenity category (10 files)
│   ├── MGWR_Coeffs_Price_Model.png        # exploratory multiscale GWR maps
│   ├── MGWR_Coeffs_Rating_Model.png
│   ├── SHAP_Importance_log_price.png
│   └── SHAP_Summary_log_price.png
│
└── analysis/                              # Reported spatial-regression and triangulation analysis
    ├── README.md                          # (optional) pointer to this document
    │
    ├── code/
    │   ├── icc_fast.py                    # Main specification: OLS S0-S3, inference, GWR, SHAP, review text
    │   ├── icc_decomp.py                  # GWR-SHAP decomposition + coordinate-permutation test
    │   └── icc_sens.py                    # Sensitivity specification (17 predictors)
    │
    ├── data/                              # Exact input files used for the reported results
    │   ├── listings.csv
    │   ├── listings_Add_Amenity.xlsx
    │   └── reviews.csv
    │
    ├── results/
    │   ├── main_specification/            # Output of icc_fast.py
    │   │   ├── ols_main.csv
    │   │   ├── ols_unified_S0_S3.csv
    │   │   ├── ols_checks_S2.csv
    │   │   ├── ols_S2_withOther_wild.csv
    │   │   ├── oster_fixed.csv
    │   │   ├── moran_ols_S2.csv
    │   │   ├── interaction_grid1km.csv
    │   │   ├── cbd_radius_interactions.csv
    │   │   ├── scarcity_S2_gridcluster.csv
    │   │   ├── gwr_summary.csv
    │   │   ├── gwr_local_coefs_raw.csv
    │   │   ├── gwr_stage2_cbd_test.csv
    │   │   ├── h4_spatial_cv_perf.csv
    │   │   ├── h4_beta_vs_shap.csv
    │   │   └── demand_review_keywords.csv
    │   │
    │   ├── gwr_shap_decomposition/        # Output of icc_decomp.py (999 permutations)
    │   │   ├── h4_decomposition.csv
    │   │   ├── gwr_coef_variability_perm.csv
    │   │   └── phi_no_coords.npy          # SHAP values, main specification (N x 21)
    │   │
    │   └── sensitivity/                   # Output of icc_sens.py
    │       └── sens_h4_perm.csv
    │
    └── logs/
        ├── log_decomp999.txt              # Run log of icc_decomp.py (ill-conditioning warnings removed)
        └── log_sens.txt                   # Run log of icc_sens.py
```

> `STAGE 1&2_outputs/` and `STAGE 3&4_outputs/` come from the exploratory notebook. The spatial-regression and triangulation estimates reported in the paper are those in `analysis/results/`. The multiscale (MGWR) maps in `STAGE 3&4_outputs/` are exploratory and are not used for reported estimates.

---

## 3. Data and variable construction

### 3.1 Sample

The raw listing file is filtered to listings with non-missing price, coordinates and review score, yielding **N = 2,927**. Bedroom counts are missing for 369 listings; `log_bedrooms` is set to 0 for these listings and a `bedrooms_missing` indicator is added. A complete-case analysis (N = 2,558) gives the same pattern of results.

### 3.2 Variables

| Group | Variable | Definition |
|---|---|---|
| Outcome | `log_price` | Natural log of nightly price (HKD) |
| Outcome (checks only) | `review_scores_rating` | Overall rating, 1–5 |
| Focal regressors (10) | `Profile_Category_<Name>_Count` | Number of amenities offered in each category: Accessibility, Bathroom_Personal, Bedding_Comfort, Business_Work, Climate_Control, Essential_Tech, Kitchen_Dining, Outdoor_Recreation, Safety_Security, Transportation |
| Controls | `log_accommodates`, `log_bedrooms`, `host_is_superhost` | Listing size and host status |
| Controls | `room_type_Private_room`, `room_type_Other_room` | Reference: entire home/apartment; "Other" pools shared and hotel rooms |
| Controls | `dist_cbd_km` | Distance to the central business area (km) |
| Controls | `log_density_1km` | Log number of listings within 1 km (competition proxy) |
| Controls | `log_n_reviews`, `log_rev_per_month` | Exposure proxies |
| Controls | `bedrooms_missing` | Missing-bedroom indicator |
| Controls | `Other_amenities_count` | Residual (11th) amenity category |

The main model has **21 predictors**. `Business_Work` and `Accessibility` have maximum 1 and are effectively binary presence indicators.

### 3.3 Spatial setup

Coordinates are projected to metric units (`x_m`, `y_m`). Spatial weights for Moran's I use 8 nearest neighbors, row-standardized. Clustering units are 18 districts, 209 one-kilometer grid cells and 129 two-kilometer grid cells. The central business area (CBD) is defined by distance bands of 1.5, 2 and 3 km and by a Central–Wan Chai core.

---

## 4. Methods (technical specification)

### 4.1 Stage 1: network-based validation of the taxonomy (`Code.ipynb`)

- Nodes are amenities; edges are co-occurrences. Amenities in fewer than 1.5% or more than 95% of listings are removed (156 retained).
- Edge weights combine the Jaccard index and pointwise mutual information.
- Communities are detected with the Louvain algorithm (modularity Q = 0.113, three communities). The groupings are used to validate the a priori taxonomy (NMI = 0.721), not to supply regressors.

### 4.2 Stage 2: listing typologies (`Code.ipynb`)

- K-Means, Agglomerative clustering and latent class analysis for K = 2–10 on standardized features; Silhouette, Calinski–Harabasz and Davies–Bouldin indices combined into a min–max composite.
- Selected solution: K-Means, K = 2 (Standard 1,619; Amenity-Rich 1,308); 100-sample bootstrap, mean ARI = 0.956.
- The typology is descriptive and is not used in any regression.

### 4.3 Stage 3a: nested OLS specifications (`icc_fast.py`)

| Specification | Adds |
|---|---|
| S0 | `log_accommodates`, `log_bedrooms`, `host_is_superhost`, ten bundles, Other-amenities count |
| S1 | Room type, `log_n_reviews`, `log_rev_per_month`, `bedrooms_missing` |
| S2 | `dist_cbd_km`, `log_density_1km` |
| S3 | Log count of listings within 1 km priced within ±0.2 log points (outcome-derived competition proxy; conservative check) |

- **Standard errors:** HC3; clustered on districts, 1-km grids and 2-km grids; wild cluster bootstrap on districts (999 Rademacher draws).
- **Multiplicity:** Benjamini–Hochberg q-values across the ten bundles.
- **Coefficient stability:** Oster (2019) δ with R_max = min(1, 1.3·R̃²) and R_max = 1, using the bivariate coefficient as the baseline.
- **Residual spatial autocorrelation:** Moran's I (999 permutations) on S2 residuals.

### 4.4 Stage 3b: GWR (`icc_fast.py`)

- Single adaptive bisquare kernel on projected coordinates; the bandwidth (407 nearest neighbors) is selected by AICc over the standardized model.
- Local coefficients are converted to raw units (`β_raw = β_std · sd(y) / sd(x)`) so they are comparable with OLS.
- Local matrices are ill-conditioned for sparse binary regressors (`Business_Work`, `room_type_Other_room`, `bedrooms_missing`). Their local coefficients, and those of `dist_cbd_km` and `log_density_1km`, are reported for completeness but not interpreted.
- A multiscale GWR is not estimated in the reported analysis.

### 4.5 Stage 3c: spatial-variation and contextual-alignment tests

| Test | Implementation |
|---|---|
| Coefficient variability | Coordinate-permutation test (`icc_decomp.py`, `NPERM = 999`, bandwidth fixed): the observed SD of each local coefficient is compared with its distribution under random reassignment of coordinates; `p = (1 + count) / (1 + 999)`; BH across ten bundles. This is a Monte Carlo test, not the F-test of Leung et al. (2000). |
| Centrality | OLS bundle × CBD interactions and stratified OLS; regression of each local GWR coefficient on a CBD indicator with 2-km grid-clustered errors; BH across bundles |
| Scarcity (exploratory) | Bundle × standardized share of neighbors within 1 km (self excluded) offering the same amenity; 1-km grid-clustered errors; BH across bundles; repeated with a CBD indicator and interaction |
| Review text | Keyword mention shares in English reviews (outdoor, work, kitchen terms); review-count-weighted regressions with 2-km grid-clustered errors; no multiplicity correction |

### 4.6 Stage 4: XGBoost and SHAP triangulation (`icc_fast.py`, `icc_decomp.py`)

- **Model:** XGBoost regressor, 400 trees, depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, `random_state = 1`.
- **Attribution:** TreeSHAP values `φ_ij` for the 21 predictors.
- **Scale matching:** SHAP values are contributions, whereas GWR coefficients are slopes (`φ_ij ≈ β_j (x_ij − x̄_j)` in a linear model). Agreement is therefore computed between `β_ij (x_ij − x̄_j)` and `φ_ij`.
- **Decomposition**, with `β̄_j` either the OLS coefficient or the mean GWR coefficient (both baselines reported):

```text
r_total  = corr[ β_ij (x_ij − x̄_j),  φ_ij ]
r_main   = corr[ β̄_j (x_ij − x̄_j),  φ_ij ]
r_hetero = corr[ (β_ij − β̄_j)(x_ij − x̄_j),  φ_ij − β̄_j (x_ij − x̄_j) ]
```

  The SHAP residual in `r_hetero` also contains non-linear main effects and interactions, so `r_hetero` is a conservative measure of agreement on heterogeneity.
- **Intervals:** 2-km spatial-block bootstrap (300 draws) with fitted models held fixed.
- **Predictive comparison:** OLS, XGBoost, and XGBoost with coordinates under 2-km spatial-block 5-fold cross-validation.
- **Sensitivity specification** (`icc_sens.py`): drops `Business_Work`, `room_type_Other_room`, `bedrooms_missing` and `dist_cbd_km`, refits GWR (17 predictors) and repeats the decomposition and permutation test (199 permutations).

---

## 5. Output files and their contents

| File | Produced by | Content |
|---|---|---|
| `results/main_specification/ols_unified_S0_S3.csv` | `icc_fast.py` | Bundle coefficients across S0–S3 |
| `results/main_specification/ols_main.csv` | `icc_fast.py` | Main OLS estimates with HC3 and clustered standard errors |
| `results/main_specification/ols_checks_S2.csv` | `icc_fast.py` | S2 standard-error and multiplicity checks |
| `results/main_specification/ols_S2_withOther_wild.csv` | `icc_fast.py` | S2 with Other-amenities control and wild-bootstrap p-values |
| `results/main_specification/oster_fixed.csv` | `icc_fast.py` | Oster δ for both R_max values |
| `results/main_specification/moran_ols_S2.csv` | `icc_fast.py` | Moran's I of S2 residuals |
| `results/main_specification/interaction_grid1km.csv` | `icc_fast.py` | Bundle × CBD interactions |
| `results/main_specification/cbd_radius_interactions.csv` | `icc_fast.py` | CBD interactions by radius (1.5, 2, 3 km) |
| `results/main_specification/scarcity_S2_gridcluster.csv` | `icc_fast.py` | Scarcity interactions |
| `results/main_specification/gwr_summary.csv` | `icc_fast.py` | Median, IQR, share positive, share locally significant of local coefficients |
| `results/main_specification/gwr_local_coefs_raw.csv` | `icc_fast.py` | Local coefficients (raw units) with coordinates and CBD flag, one row per listing |
| `results/main_specification/gwr_stage2_cbd_test.csv` | `icc_fast.py` | Local coefficient ~ CBD indicator tests |
| `results/main_specification/h4_spatial_cv_perf.csv` | `icc_fast.py` | Spatial-block cross-validated R² (OLS, XGBoost, XGBoost + coordinates) |
| `results/main_specification/h4_beta_vs_shap.csv` | `icc_fast.py` | Direct correlation of β and φ (no scale matching) |
| `results/main_specification/demand_review_keywords.csv` | `icc_fast.py` | Review-keyword regressions |
| `results/gwr_shap_decomposition/h4_decomposition.csv` | `icc_decomp.py` | `r_total`, `r_main`, `r_hetero` with intervals, both baselines |
| `results/gwr_shap_decomposition/gwr_coef_variability_perm.csv` | `icc_decomp.py` | Permutation p-values and BH q-values for local-coefficient SD |
| `results/gwr_shap_decomposition/phi_no_coords.npy` | `icc_decomp.py` | SHAP value matrix (N × 21) |
| `results/sensitivity/sens_h4_perm.csv` | `icc_sens.py` | Sensitivity decomposition and permutation results |

---

## 6. Reproducing the analysis

### 6.1 Environment

Python 3.8 or later. Spatial libraries (`esda`, `libpysal`, `mgwr`) have non-trivial dependencies; install them in a clean virtual environment.

```bash
python -m venv venv && source venv/bin/activate
pip install pandas numpy scipy statsmodels scikit-learn matplotlib seaborn \
            geopandas libpysal esda mgwr xgboost shap networkx python-louvain \
            openpyxl folium
```

### 6.2 Notebook (Stages 1–2 and exploratory outputs)

1. Clone the repository and open `Code.ipynb`.
2. Update the `files` and `CONFIG` dictionaries in the first two code cells to the local data paths.
3. Run Cell 1 (writes `STAGE 1&2_outputs/`) and Cell 2 (writes `STAGE 3&4_outputs/`). The exploratory MGWR step is computationally intensive and may take several hours.

### 6.3 Reported spatial-regression analysis

The three scripts read their inputs from the working directory. `icc_decomp.py` and `icc_sens.py` also re-use the data and control definitions at the top of `icc_fast.py` (everything before the line `status = []`), so the three files must sit together.

```bash
mkdir work && cd work
cp ../analysis/code/*.py .
cp ../analysis/data/* .

python icc_fast.py                                   # writes ./main_specification/
NPERM=999 NBOOT=300 NJ=8 python icc_decomp.py        # writes ./gwr_shap_decomposition/
NPERM=199 NJ=8 python icc_sens.py                    # writes ./sensitivity/
```

| Environment variable | Meaning | Value used for reported results |
|---|---|---|
| `NPERM` | Coordinate permutations | 999 (`icc_decomp.py`), 199 (`icc_sens.py`) |
| `NBOOT` | Spatial-block bootstrap draws | 300 |
| `NJ` | Threads for XGBoost | 8 |

Approximate run time on a 24-thread workstation: the main specification and the decomposition with 999 permutations each take on the order of minutes to tens of minutes; run times grow with the number of permutations. Results are deterministic given the fixed seeds, up to library-version differences.

---

## 7. Limitations of the specification

- **Associations only.** Amenity provision is an endogenous host choice; unobserved property quality and algorithmic visibility cannot be separated from guest valuation with public data.
- **Single market, single snapshot.** The analysis uses one cross-section for Hong Kong.
- **Single bandwidth.** All local coefficients share one spatial scale. Local coefficients of sparse binary regressors and of `dist_cbd_km` and `log_density_1km` are unstable and are not interpreted.
- **Conservative agreement metric.** `r_hetero` includes non-linear SHAP components, and its bootstrap intervals hold the fitted models fixed.
- **Exploratory tests.** The scarcity tests were not pre-specified and face a reflection problem (neighbor composition and price are jointly determined). The review-text tests use English reviews, coarse keyword matching and no multiplicity correction.
- **Network structure.** Modularity is modest (Q = 0.113); the three communities are stable tendencies used for validation, not sharply separated modules.

---

## 8. Data sources and licensing

- Listing, review, calendar and neighbourhood files are from [Inside Airbnb](http://insideairbnb.com/get-the-data/) (Hong Kong), distributed under a Creative Commons license. Please consult Inside Airbnb for the terms and the snapshot date.
- Code in this repository is released under the MIT License.

## 9. Citation

If you use this code or these results, please cite the associated article:

> Lee, Y.-J. *Information-Context Complementarity in Digital Platforms: Spatially Heterogeneous Associations of Amenity Bundles with Short-Term Rental Pricing.* Manuscript, 2026.

**Contact:** Yong-Jae Lee, yj11021@hanyang.ac.kr · ORCID 0000-0002-7664-8001
