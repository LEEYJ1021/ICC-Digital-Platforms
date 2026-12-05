import os, re, time, traceback, warnings
os.environ.setdefault("OMP_NUM_THREADS", "20")
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import icc_revision_analysis as M

NJ = 20; OUT = "main_specification"; os.makedirs(OUT, exist_ok=True)
Y = M.CFG["Y"]; G = {}
PAPER = {"Business_Work": -0.0513, "Transportation": 0.0140, "Safety_Security": 0.0048, "Accessibility": 0.0348,
         "Essential_Tech": 0.0374, "Kitchen_Dining": 0.0676, "Bathroom_Personal": 0.0274,
         "Outdoor_Recreation": -0.0112, "Bedding_Comfort": 0.1234, "Climate_Control": 0.0211}

def short(c): return c.replace("Profile_Category_", "").replace("_Count", "")
def bh(p): return multipletests(np.asarray(p, float), method="fdr_bh")[1]
def sv(d, name, index=False):
    d.to_csv(f"{OUT}/{name}", index=index, encoding="utf-8-sig"); print(f"  -> {OUT}/{name}", flush=True)

df = M.load_ds().reset_index(drop=True); specs, cats = M.get_specs(df)
df["room_type_Other_room"] = (df[[c for c in ("room_type_Shared room","room_type_Hotel room") if c in df.columns]].sum(axis=1) > 0).astype(float)
_rs = ["room_type_Shared room", "room_type_Hotel room"]
specs = {k: ([c for c in v if c not in _rs] + ["room_type_Other_room"] if any(c in v for c in _rs) else v) for k, v in specs.items()}
other = [c for c in df.columns if re.match(r"Profile_Category_Other.*_Count$", c)]
def freq_ok(c):
    v = set(df[c].dropna().unique())
    return c == "room_type_Other_room" or (not v <= {0, 1}) or (df[c] != 0).sum() >= 0.05 * len(df)
base = [c for c in specs["S2"] if M._usable(df, c) and not c.startswith("district") and c != "in_cbd" and freq_ok(c)]
if "dist_z" in base and "dist_cbd_km" in base: base.remove("dist_z")
X_cols = [c for c in dict.fromkeys(base + other) if df[c].astype(float).std() > 0]
print(f"N={len(df)}  X_cols({len(X_cols)}): {X_cols}\nOther cols: {other}", flush=True)

def grid(km):
    s = (df.x_m // (km * 1000)).astype(int).astype(str) + "_" + (df.y_m // (km * 1000)).astype(int).astype(str)
    return pd.factorize(s)[0]
g1, g2 = grid(1), grid(2)
print(f"grid clusters: 1km={g1.max()+1}, 2km={g2.max()+1}", flush=True)

def ols(y, X, groups=None):
    m = sm.OLS(y, X)
    return m.fit(cov_type="cluster", cov_kwds={"groups": groups}) if groups is not None else m.fit(cov_type="HC3")

# ---------------------------------------------------------------- 1) OLS + spatial-block SE + interactions
def step_ols():
    y = df[Y].astype(float); Xb = sm.add_constant(df[X_cols].astype(float))
    print(f"  rank={np.linalg.matrix_rank(Xb.values)}/{Xb.shape[1]}", flush=True)
    rows = []
    for tag, X in [("with_Other", Xb), ("without_Other", Xb.drop(columns=other, errors="ignore"))]:
        for cn, gr in [("HC3", None), ("grid1km", g1), ("grid2km", g2)]:
            m = ols(y, X, gr)
            if tag == "with_Other" and cn == "HC3": G["ols_coef"] = m.params.copy()
            for c in cats:
                rows.append(dict(spec=tag, se=cn, var=short(c), coef=m.params[c], se_val=m.bse[c], p=m.pvalues[c]))
    t = pd.DataFrame(rows)
    t["q_bh"] = t.groupby(["spec", "se"])["p"].transform(lambda s: pd.Series(bh(s.values), index=s.index))
    sv(t, "ols_main.csv")
    print(t[(t.spec == "with_Other") & (t.se == "grid1km")].drop(columns=["spec", "se"]).round(4).to_string(index=False))
    print("\n  coef by spec/SE:"); print(t.pivot_table(index="var", columns=["spec", "se"], values="coef").round(4).to_string())
    cb = {"CBD_r2km": df.in_cbd.astype(float), "CBD_core(Central+WanChai)": df.district.isin(["Central & Western", "Wan Chai"]).astype(float)}
    for k, v in cb.items(): print(f"  {k}: n={int(v.sum())}")
    rows = []
    for dn, cv in cb.items():
        for c in cats:
            X = Xb.copy(); X["_cbd"] = cv.values; X["_x"] = (df[c] * cv).values
            m = ols(y, X, g1)
            rows.append(dict(cbd_def=dn, var=short(c), main=m.params[c], inter=m.params["_x"], p=m.pvalues["_x"]))
    it = pd.DataFrame(rows); it["q_bh"] = it.groupby("cbd_def")["p"].transform(lambda s: pd.Series(bh(s.values), index=s.index))
    sv(it, "interaction_grid1km.csv"); print(it.round(4).to_string(index=False))

# ---------------------------------------------------------------- 2) single-bandwidth GWR (replaces full MGWR)
def step_gwr():
    from mgwr.gwr import GWR
    from mgwr.sel_bw import Sel_BW
    import libpysal, esda
    coords = df[["x_m", "y_m"]].values.astype(float)
    sy = df[Y].astype(float).std(); sx = df[X_cols].astype(float).std().values
    yz = M.z(df[Y].values.astype(float)).reshape(-1, 1); Xz = M.z(df[X_cols].astype(float).values)
    res = None
    for bmin in (50, 100, 200):
        try:
            t0 = time.time()
            bw = Sel_BW(coords, yz, Xz, fixed=False, kernel="bisquare").search(criterion="AICc", bw_min=bmin, bw_max=len(df))
            res = GWR(coords, yz, Xz, bw, fixed=False, kernel="bisquare").fit()
            print(f"  GWR ok: bw_min={bmin}, bw={bw} neighbours, {time.time()-t0:.0f}s", flush=True); break
        except Exception as e:
            print(f"  [bw_min={bmin}] {type(e).__name__}: {e}", flush=True)
    if res is None: raise RuntimeError("GWR failed for all bw_min")
    try:
        gl = GWR(coords, yz, Xz, 1e8, fixed=True, kernel="gaussian").fit(); aic_g = float(gl.aicc)
    except Exception: aic_g = np.nan
    w = libpysal.weights.KNN.from_array(coords, k=8); w.transform = "r"
    mi = esda.Moran(np.asarray(res.resid_response).ravel(), w, permutations=199)
    print(f"  AICc GWR={res.aicc:.1f} vs global(OLS-like)={aic_g:.1f} | R2={res.R2:.3f} adjR2={res.adj_R2:.3f} | Moran I(resid)={mi.I:.3f} p={mi.p_sim:.3f}", flush=True)
    Praw = res.params[:, 1:] * sy / sx; tf = res.filter_tvals()[:, 1:]
    G["Praw"] = Praw
    pd.DataFrame(Praw, columns=X_cols).assign(x_m=coords[:, 0], y_m=coords[:, 1], in_cbd=df.in_cbd.values).to_csv(f"{OUT}/gwr_local_coefs_raw.csv", index=False)
    oc = G.get("ols_coef"); rows = []
    for j, c in enumerate(X_cols):
        b = Praw[:, j]; s = short(c)
        rows.append(dict(var=s, median=np.median(b), q25=np.percentile(b, 25), q75=np.percentile(b, 75), pct_pos=(b > 0).mean(),
                         pct_sig=(tf[:, j] != 0).mean(), OLS=(oc[c] if oc is not None else np.nan), paper_median=PAPER.get(s)))
    sm_t = pd.DataFrame(rows); sv(sm_t, "gwr_summary.csv"); print(sm_t.round(4).to_string(index=False))
    cb = {"CBD_r2km": df.in_cbd.astype(float), "CBD_core": df.district.isin(["Central & Western", "Wan Chai"]).astype(float)}
    rows = []
    for dn, cv in cb.items():
        for c in cats:
            b = Praw[:, X_cols.index(c)]; m = ols(b, sm.add_constant(pd.DataFrame({"cbd": cv.values})), g2)
            rows.append(dict(cbd_def=dn, var=short(c), mean_nonCBD=m.params["const"], diff_CBD=m.params["cbd"], p_grid2km=m.pvalues["cbd"]))
    s2 = pd.DataFrame(rows); s2["q_bh"] = s2.groupby("cbd_def")["p_grid2km"].transform(lambda s: pd.Series(bh(s.values), index=s.index))
    sv(s2, "gwr_stage2_cbd_test.csv"); print("\n  H3 direct test: local beta ~ CBD (grid-2km clustered)"); print(s2.round(4).to_string(index=False))

# ---------------------------------------------------------------- 3) H4: XGB spatial CV + SHAP vs local beta
def step_h4():
    import xgboost as xgb, shap
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score
    y = df[Y].values.astype(float); XA = df[X_cols].astype(float).values
    XB = np.column_stack([XA, df[["x_m", "y_m"]].values.astype(float)])
    mk = lambda: xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=1, n_jobs=NJ)
    perf = []
    for nm, X in [("XGB_no_coords", XA), ("XGB_with_coords", XB), ("OLS", XA)]:
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g2):
            if nm == "OLS":
                mm = sm.OLS(y[tr], sm.add_constant(X[tr], has_constant="add")).fit(); oof[te] = mm.predict(sm.add_constant(X[te], has_constant="add"))
            else: oof[te] = mk().fit(X[tr], y[tr]).predict(X[te])
        perf.append(dict(model=nm, spatial_block_cv_R2=r2_score(y, oof)))
    perf = pd.DataFrame(perf); sv(perf, "h4_spatial_cv_perf.csv"); print(perf.round(4).to_string(index=False))
    Praw = G.get("Praw"); oc = G.get("ols_coef")
    if Praw is None: print("  [skip] no GWR coefficients -> skipping beta-SHAP comparison"); return
    ug = np.unique(g2); idx_by_g = [np.where(g2 == k)[0] for k in ug]; rng = np.random.default_rng(1)
    boots = [np.concatenate([idx_by_g[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(300)]
    def cr(a, b): return np.corrcoef(a, b)[0, 1]
    rows = []
    for nm, X in [("no_coords", XA), ("with_coords", XB)]:
        phi = shap.TreeExplainer(mk().fit(X, y)).shap_values(X)
        for j, c in enumerate(X_cols):
            b = Praw[:, j]; ph = phi[:, j]; xc = XA[:, j] - XA[:, j].mean(); bx = b * xc
            bs = [cr(bx[i], ph[i]) for i in boots]
            rows.append(dict(shap_model=nm, var=short(c), r_beta_phi=cr(b, ph), r_betax_phi=cr(bx, ph),
                             ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5),
                             r_olscontrib_phi=(cr(oc[c] * xc, ph) if oc is not None else np.nan)))
    r = pd.DataFrame(rows); sv(r, "h4_beta_vs_shap.csv")
    print(r.groupby("shap_model")[["r_beta_phi", "r_betax_phi", "r_olscontrib_phi"]].agg(["mean", "median"]).round(4).to_string())
    print(r[r["var"].isin([short(c) for c in cats])].round(3).to_string(index=False))
    print("  Reading: paper mean r=0.0633 used raw beta vs phi. If r_betax_phi >> r_beta_phi, the low r was a scaling artefact (phi ~ beta*(x-xbar)).")

# ---------------------------------------------------------------- 4) demand side: review keyword mentions
def step_demand():
    if not os.path.exists("reviews.csv"): print("  [skip] reviews.csv missing"); return
    rv = pd.read_csv("reviews.csv", usecols=["listing_id", "comments"], encoding="utf-8", encoding_errors="replace", low_memory=False)
    rv["comments"] = rv["comments"].fillna("").astype(str).str.lower()
    s = rv["listing_id"].astype("int64").astype(str); rv["k"] = s.str.len().astype(str) + "_" + s.str[:14]
    idcol = "listing_url_num" if "listing_url_num" in df.columns else "listing_key"
    s2 = pd.Series(df[idcol].astype(float)).round().astype("int64").astype(str)
    d = df.copy(); d["k"] = (s2.str.len().astype(str) + "_" + s2.str[:14]).values
    themes = {"work": r"\b(?:work|desk|office|laptop|business|workspace|ethernet)\b",
              "kitchen": r"\b(?:kitchen|cook|cooking|oven|stove|fridge|microwave)\b",
              "family": r"\b(?:family|families|kid|kids|children|child|baby|crib)\b",
              "outdoor": r"\b(?:balcony|terrace|rooftop|patio|bbq|garden|pool|beach)\b",
              "transit": r"\b(?:mtr|station|subway|bus|airport|metro|transport)\b"}
    amen = {"work": "Profile_Category_Business_Work_Count", "kitchen": "Profile_Category_Kitchen_Dining_Count",
            "outdoor": "Profile_Category_Outdoor_Recreation_Count", "transit": "Profile_Category_Transportation_Count"}
    for t, rx in themes.items(): rv[t] = rv["comments"].str.contains(rx, regex=True)
    agg = rv.groupby("k").agg(n_rev=("k", "size"), **{t: (t, "mean") for t in themes})
    d = d.merge(agg, left_on="k", right_index=True, how="left")
    print(f"  reviews={len(rv)}, listings matched={int(d.n_rev.notna().sum())} / {len(d)}", flush=True)
    ok = d.n_rev >= 3; print(f"  listings with >=3 reviews: {int(ok.sum())}")
    ctrl = [c for c in X_cols if c not in cats and c not in other]; rows = []
    for t in themes:
        sub = d[ok]; gg = g2[ok.values]; yv = sub[t].astype(float)
        X = pd.DataFrame({"cbd": sub.in_cbd.astype(float)})
        for c in ctrl: X[c] = sub[c].astype(float)
        if t in amen: X["has"] = (sub[amen[t]] > 0).astype(float); X["has_x_cbd"] = X["has"] * X["cbd"]
        m = sm.WLS(yv, sm.add_constant(X), weights=sub.n_rev.astype(float)).fit(cov_type="cluster", cov_kwds={"groups": gg})
        rows.append(dict(theme=t, mean_share_CBD=yv[sub.in_cbd == 1].mean(), mean_share_nonCBD=yv[sub.in_cbd == 0].mean(),
                         b_cbd=m.params["cbd"], p_cbd=m.pvalues["cbd"],
                         b_has=m.params.get("has", np.nan), p_has=m.pvalues.get("has", np.nan),
                         b_has_x_cbd=m.params.get("has_x_cbd", np.nan), p_has_x_cbd=m.pvalues.get("has_x_cbd", np.nan)))
    o = pd.DataFrame(rows); sv(o, "demand_review_keywords.csv"); print(o.round(4).to_string(index=False))
    print("  Note: English keywords only; many HK reviews are non-English -> report as indirect, suggestive evidence.")

status = []
for nm, f in [("ols", step_ols), ("gwr", step_gwr), ("h4", step_h4), ("demand", step_demand)]:
    t0 = time.time(); print(f"\n=== {nm} ===", flush=True)
    try: f(); status.append(f"{nm}: OK ({time.time()-t0:.0f}s)")
    except Exception: traceback.print_exc(); status.append(f"{nm}: FAILED")
    print(f"  [{nm}] finished", flush=True)
open("FAST_DONE.txt", "w").write("\n".join(status) + "\n"); print("\n".join(status))
