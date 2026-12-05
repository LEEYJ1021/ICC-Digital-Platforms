# Analysis: scripts, input data and result files

Scripts, input data and outputs for the spatial-regression and triangulation analysis reported in "Information-Context Complementarity in Digital Platforms: Spatially Heterogeneous Associations of Amenity Bundles with Short-Term Rental Pricing." The repository-level [README](../README.md) describes the study, variables and methods in full. All estimates are associations from a cross-sectional, single-market sample.

## Folder contents

```text
analysis/
├── README.md
├── code/
│   ├── icc_fast.py                  # Main specification
│   ├── icc_decomp.py                # GWR-SHAP decomposition and coordinate-permutation test
│   └── icc_sens.py                  # Sensitivity specification
├── data/
│   ├── listings.csv                 # Inside Airbnb listings (Hong Kong)
│   ├── listings_Add_Amenity.xlsx    # Listings with parsed amenity categories
│   └── reviews.csv                  # Inside Airbnb reviews
├── results/
│   ├── main_specification/          # Output of icc_fast.py
│   ├── gwr_shap_decomposition/      # Output of icc_decomp.py
│   └── sensitivity/                 # Output of icc_sens.py
└── logs/
    ├── log_decomp.txt               # Run log of icc_decomp.py
    └── log_sens.txt                 # Run log of icc_sens.py
```

## Scripts

| Script | Content | Output folder |
|---|---|---|
| `code/icc_fast.py` | Nested OLS specifications (S0–S3), HC3 and clustered inference, wild cluster bootstrap, Oster bounds, Moran's I, CBD and scarcity interactions, GWR, spatial-block cross-validation, XGBoost and SHAP, review-keyword analysis | `main_specification/` |
| `code/icc_decomp.py` | Scale-matched GWR–SHAP decomposition (`r_total`, `r_main`, `r_hetero`) with two baselines and spatial-block bootstrap intervals; coordinate-permutation test of local-coefficient variability | `gwr_shap_decomposition/` |
| `code/icc_sens.py` | Sensitivity specification that drops `Business_Work`, `room_type_Other_room`, `bedrooms_missing` and `dist_cbd_km` (17 predictors) and repeats the decomposition and permutation test | `sensitivity/` |

`icc_decomp.py` and `icc_sens.py` re-use the data and control definitions at the top of `icc_fast.py` (everything before the line `status = []`), so the three scripts must be kept in the same directory.

## Running the scripts

The scripts read their inputs (`listings_Add_Amenity.xlsx`, `listings.csv`, `reviews.csv`) from the working directory. Copy the code and the data into one folder and run from there, after activating a Python environment with the packages listed in the repository-level README.

```bash
mkdir work && cd work
cp ../analysis/code/*.py .
cp ../analysis/data/* .

python icc_fast.py                                  # writes ./main_specification/
NPERM=999 NBOOT=300 NJ=8 python icc_decomp.py       # writes ./gwr_shap_decomposition/
NPERM=199 NJ=8 python icc_sens.py                   # writes ./sensitivity/
```

Run `icc_fast.py` first. The output folders are created in the working directory; copy them to `analysis/results/` to compare with the files stored here.

| Environment variable | Meaning | Value used for reported results |
|---|---|---|
| `NPERM` | Number of coordinate permutations | 999 (`icc_decomp.py`); 199 (`icc_sens.py`) |
| `NBOOT` | Spatial-block bootstrap draws | 300 |
| `NJ` | Threads for XGBoost | 8 |

Results are deterministic given the fixed random seeds, up to differences in library versions. Run time increases with `NPERM`.

## Result files

| Folder | Files |
|---|---|
| `results/main_specification/` | `ols_main.csv`, `ols_unified_S0_S3.csv`, `ols_checks_S2.csv`, `ols_S2_withOther_wild.csv`, `oster_fixed.csv`, `moran_ols_S2.csv`, `interaction_grid1km.csv`, `cbd_radius_interactions.csv`, `scarcity_S2_gridcluster.csv`, `gwr_summary.csv`, `gwr_local_coefs_raw.csv`, `gwr_stage2_cbd_test.csv`, `h4_spatial_cv_perf.csv`, `h4_beta_vs_shap.csv`, `demand_review_keywords.csv` |
| `results/gwr_shap_decomposition/` | `h4_decomposition.csv` (`r_total`, `r_main`, `r_hetero` with intervals, both baselines), `gwr_coef_variability_perm.csv` (permutation p-values, BH q-values), `phi_no_coords.npy` (SHAP value matrix, N × 21) |
| `results/sensitivity/` | `sens_h4_perm.csv` |

## Notes on interpretation

- The permutation test compares the observed standard deviation of each local GWR coefficient with its distribution under random reassignment of coordinates (bandwidth fixed; `p = (1 + count) / (1 + NPERM)`). It is a Monte Carlo test of local-coefficient variability, not the F-test of Leung et al. (2000).
- The spatial model is a GWR with a single adaptive bisquare bandwidth. Local coefficients of sparse binary regressors and of `dist_cbd_km` and `log_density_1km` are ill-conditioned and are not interpreted.
- `r_hetero` correlates the local-deviation component of the GWR contribution with the SHAP residual after removing the global-slope contribution. The residual also contains non-linear main effects and interactions, so `r_hetero` is a conservative measure of agreement on heterogeneity.
- Bootstrap intervals resample listings in 2-km spatial blocks while holding the fitted models fixed.
- Logs have had repeated ill-conditioning warnings removed.
