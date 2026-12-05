import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
src = open("icc_fast.py").read()
ns = {"__name__": "icc_pre"}
exec(compile(src.split("status = []")[0], "icc_fast_prefix", "exec"), ns)
df, X_cols, cats, g2, short, Y, sm, M = (ns[k] for k in ["df", "X_cols", "cats", "g2", "short", "Y", "sm", "M"])
from statsmodels.stats.multitest import multipletests
OUT = "revision_sens"; os.makedirs(OUT, exist_ok=True)
NPERM = int(os.environ.get("NPERM", 199)); NJ = int(os.environ.get("NJ", 8))
from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW
import xgboost as xgb, shap
DROP = {"Profile_Category_Business_Work_Count", "room_type_Other_room", "bedrooms_missing", "dist_cbd_km"}
X2 = [c for c in X_cols if c not in DROP]
print(f"민감도 사양: {len(X2)}개 변수 (제외: {sorted(DROP)})", flush=True)
coords = df[["x_m", "y_m"]].values.astype(float)
y = df[Y].values.astype(float); XA = df[X2].astype(float).values
sy = y.std(ddof=1); sx = XA.std(axis=0, ddof=1)
yz = M.z(y).reshape(-1, 1); Xz = M.z(XA)
bw = None
for bmin in (50, 100, 200):
    try: bw = Sel_BW(coords, yz, Xz, fixed=False, kernel="bisquare").search(criterion="AICc", bw_min=bmin, bw_max=len(df)); break
    except Exception as e: print(f"[bw_min={bmin}] {e}", flush=True)
res = GWR(coords, yz, Xz, bw, fixed=False, kernel="bisquare").fit()
P = res.params[:, 1:] * sy / sx
print(f"bw={bw}, AICc={res.aicc:.1f}, R2={res.R2:.3f}", flush=True)
b_ols = sm.OLS(y, sm.add_constant(df[X2].astype(float))).fit().params.values[1:]
phi = shap.TreeExplainer(xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=1, n_jobs=NJ).fit(XA, y)).shap_values(XA)
ug = np.unique(g2); idx = [np.where(g2 == k)[0] for k in ug]; rng = np.random.default_rng(1)
boots = [np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(300)]
cr = lambda a, b: np.corrcoef(a, b)[0, 1]
obs = res.params[:, 1:].std(axis=0); cnt = np.zeros(len(X2)); pr = np.random.default_rng(7)
for k in range(NPERM):
    p = pr.permutation(len(df)); r = GWR(coords[p], yz, Xz, bw, fixed=False, kernel="bisquare").fit()
    cnt += (r.params[:, 1:].std(axis=0) >= obs)
pv = (1 + cnt) / (1 + NPERM)
rows = []
for j, c in enumerate(X2):
    xc = XA[:, j] - XA[:, j].mean(); b = P[:, j]
    for nm, bb in [("OLS", b_ols[j]), ("GWRmean", b.mean())]:
        het = (b - bb) * xc; rp = phi[:, j] - bb * xc
        bs = [cr(het[i], rp[i]) for i in boots]
        rows.append(dict(var=short(c) if c in cats else c, baseline=nm, r_total=cr(b * xc, phi[:, j]), r_main=cr(bb * xc, phi[:, j]),
                         r_hetero=cr(het, rp), lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5),
                         sd_raw=b.std(), p_perm=pv[j], is_bundle=c in cats))
d = pd.DataFrame(rows)
b = d.is_bundle & (d.baseline == "OLS"); d.loc[b, "q_bundles"] = multipletests(d.loc[b, "p_perm"], method="fdr_bh")[1]
d.to_csv(f"{OUT}/sens_h4_perm.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(d.round(3).to_string(index=False))
open("SENS_DONE.txt", "w").write("done\n")
