# Revision R1 (ECRA-D-26-01574): analysis scripts, data and outputs

The scripts read their inputs (`listings_Add_Amenity.xlsx`, `listings.csv`, `reviews.csv`) from the
working directory, so copy the files in `data/` next to the scripts (or run from a folder that contains both).

Run order (after activating the Python environment):

1. `code/icc_fast.py`    main specification: nested OLS S0-S3, clustered inference, GWR, SHAP, review-text analysis
2. `code/icc_decomp.py`  scale-matched GWR-SHAP decomposition (r_total, r_main, r_hetero) and
                         coordinate-permutation test of local-coefficient variability
3. `code/icc_sens.py`    sensitivity specification (drops Business_Work, Other room, bedrooms_missing, dist_cbd_km)

`icc_decomp.py` and `icc_sens.py` re-use the data and control definitions at the top of `icc_fast.py`
(everything before `status = []`), so keep the files together. `icc_decomp999.py` is `icc_decomp.py`
with output folder `results/revision_decomp999`.

Environment variables: `NPERM` (permutations), `NBOOT` (spatial-block bootstrap draws), `NJ` (threads).
Reported results use `NPERM=999`, `NBOOT=300`. Logs with ill-conditioning warnings removed are in `logs/`.

The permutation test is a Monte Carlo test of local-coefficient variability, not the F-test of Leung et al. (2000).
This revision supersedes earlier MGWR outputs: the revised manuscript uses a single-bandwidth GWR.
