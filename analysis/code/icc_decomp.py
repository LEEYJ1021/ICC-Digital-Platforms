import os, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
src = open("icc_fast.py").read()
assert "status = []" in src, "icc_fast.py 구조가 예상과 다릅니다"
ns = {"__name__": "icc_pre"}
exec(compile(src.split("status = []")[0], "icc_fast_prefix", "exec"), ns)   # 데이터/통제변수 정의만 재사용
df, X_cols, cats, g2, short, Y, sm, M = (ns[k] for k in ["df", "X_cols", "cats", "g2", "short", "Y", "sm", "M"])
from statsmodels.stats.multitest import multipletests
OUT = "gwr_shap_decomposition"; os.makedirs(OUT, exist_ok=True)
NPERM = int(os.environ.get("NPERM", 99)); NB = int(os.environ.get("NBOOT", 300)); NJ = int(os.environ.get("NJ", 8))
bh = lambda p: multipletests(np.asarray(p, float), method="fdr_bh")[1]
def sv(d, n): d.to_csv(f"{OUT}/{n}", index=False, encoding="utf-8-sig"); print(f"  -> {OUT}/{n}", flush=True)

from mgwr.gwr import GWR
from mgwr.sel_bw import Sel_BW
coords = df[["x_m", "y_m"]].values.astype(float)
y = df[Y].values.astype(float); XA = df[X_cols].astype(float).values
sy = y.std(ddof=1); sx = XA.std(axis=0, ddof=1)
yz = M.z(y).reshape(-1, 1); Xz = M.z(XA)

print("=== GWR 적합 ===", flush=True)
bw = None
for bmin in (50, 100, 200):
    try:
        bw = Sel_BW(coords, yz, Xz, fixed=False, kernel="bisquare").search(criterion="AICc", bw_min=bmin, bw_max=len(df)); break
    except Exception as e: print(f"  [bw_min={bmin}] {type(e).__name__}: {e}", flush=True)
assert bw is not None
res = GWR(coords, yz, Xz, bw, fixed=False, kernel="bisquare").fit()
Praw = res.params[:, 1:] * sy / sx
print(f"  bw={bw}, AICc={res.aicc:.1f}", flush=True)
ols = sm.OLS(y, sm.add_constant(df[X_cols].astype(float))).fit(); b_ols = ols.params.values[1:]

# ---------- A) H4 분해: 주효과 일치 vs 이질성 일치 ----------
print("\n=== H4 분해 ===", flush=True)
import xgboost as xgb, shap
mdl = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=1, n_jobs=NJ).fit(XA, y)
phi = shap.TreeExplainer(mdl).shap_values(XA)
np.save(f"{OUT}/phi_no_coords.npy", phi)
ug = np.unique(g2); idx = [np.where(g2 == k)[0] for k in ug]; rng = np.random.default_rng(1)
boots = [np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(NB)]
cr = lambda a, b: np.corrcoef(a, b)[0, 1]
rows = []
for j, c in enumerate(X_cols):
    xc = XA[:, j] - XA[:, j].mean(); b = Praw[:, j]; ph = phi[:, j]
    bbar = b.mean()
    for base_name, bb in [("OLS", b_ols[j]), ("GWRmean", bbar)]:
        het = (b - bb) * xc; res_phi = ph - bb * xc
        bs = [cr(het[i], res_phi[i]) for i in boots]
        rows.append(dict(var=short(c) if c in cats else c, baseline=base_name,
                         r_total=cr(b * xc, ph), r_main=cr(bb * xc, ph), r_hetero=cr(het, res_phi),
                         het_lo=np.nanpercentile(bs, 2.5), het_hi=np.nanpercentile(bs, 97.5),
                         sd_local_beta=b.std(), is_bundle=c in cats))
d = pd.DataFrame(rows); sv(d, "h4_decomposition.csv")
pd.set_option("display.width", 220)
print(d[d.baseline == "OLS"].drop(columns="baseline").round(3).to_string(index=False))
bd = d[(d.baseline == "OLS") & d.is_bundle]
print(f"\n  번들 10개 평균: r_total={bd.r_total.mean():.3f}, r_main={bd.r_main.mean():.3f}, r_hetero={bd.r_hetero.mean():.3f}")
print("  해석: r_hetero가 0 근처이면 두 방법은 평균효과에서만 수렴하고 국소 이질성에서는 수렴하지 않음.", flush=True)

# ---------- B) 번들별 GWR 계수 공간 변동성: 좌표 순열(Monte Carlo) 검정 ----------
print(f"\n=== 계수 변동성 순열검정 (NPERM={NPERM}) ===", flush=True)
obs = res.params[:, 1:].std(axis=0)
cnt = np.zeros(len(X_cols)); prng = np.random.default_rng(7); t0 = time.time()
for k in range(NPERM):
    p = prng.permutation(len(df))
    r = GWR(coords[p], yz, Xz, bw, fixed=False, kernel="bisquare").fit()
    cnt += (r.params[:, 1:].std(axis=0) >= obs)
    if k == 0: print(f"  1회 {time.time()-t0:.0f}s -> 예상 총 {(time.time()-t0)*NPERM/60:.1f}분", flush=True)
    if (k + 1) % 20 == 0: print(f"  {k+1}/{NPERM}", flush=True)
pv = (1 + cnt) / (1 + NPERM)
v = pd.DataFrame(dict(var=[short(c) if c in cats else c for c in X_cols], sd_std_units=obs, sd_raw=Praw.std(axis=0), p_perm=pv, is_bundle=[c in cats for c in X_cols]))
v["q_bh_all"] = bh(v.p_perm); v["q_bh_bundles"] = np.nan
m = v.is_bundle.values; v.loc[m, "q_bh_bundles"] = bh(v.loc[m, "p_perm"])
sv(v, "gwr_coef_variability_perm.csv"); print(v.round(4).to_string(index=False))
print(f"  p 하한 = {1/(1+NPERM):.4f}. 좌표를 섞어 공간구조를 제거한 귀무분포 대비 국소 계수 SD가 큰지 본 것(Leung F검정이 아님).", flush=True)
open("DECOMP_DONE.txt", "w").write("done\n")
