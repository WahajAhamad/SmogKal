"""[Mark 8] SmogKal - Stage 2 pipeline v2: ONE pooled model over 12 Punjab cities (Pakistan + India) with weather and twin-city inputs.
RUN:   python smogkal_city_ml.py          (reads city_panel.csv from the folder of this script, made by build_city_panel.py; or pass a folder; --quick = fast test)
NEEDS: pip install pandas numpy scikit-learn matplotlib joblib
TASK:  supervised regression - tomorrow's PM2.5 (ug/m3, the conserved mass-balance quantity; converted to US-EPA AQI only to report health tiers).
OUT:   folder/smogkal_city_out: results_models.csv, ablation.csv, per_city.csv, plots (png), model_city.joblib, meta_city.json"""
import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
CAP, MAX_FILL, SEED = 500, 3, 42
WEATHER = ["temp_mean", "rh_mean", "wind_speed_mean", "rain_sum", "pressure_mean", "cloud_mean"]
HIST = ["pm25_today", "pm25_lag1", "pm25_lag2", "pm25_roll7", "doy_sin", "doy_cos", "lat", "lon", "is_pk"]
EPA = {"Lahore": 241, "Faisalabad": 177, "Gujranwala": 221, "Multan": 236, "Rawalpindi": 170, "Bahawalpur": 226}  # Punjab EPA monthly report, 13 Nov-13 Dec 2026
ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent)
ap.add_argument("--quick", action="store_true"); ap.add_argument("--test-start", default="2025-10-01"); A = ap.parse_args()
if not (A.folder / "city_panel.csv").exists():
    raise SystemExit(f"city_panel.csv not found in {A.folder.resolve()}\nRun  python build_city_panel.py  first (it creates the file next to the scripts), or pass the folder that holds it.")
OUT = A.folder / "smogkal_city_out"; OUT.mkdir(exist_ok=True)


def aqi(c): return np.interp(np.clip(c, 0, 500.4), [0, 12, 35.4, 55.4, 150.4, 250.4, 350.4, 500.4], [0, 50, 100, 150, 200, 300, 400, 500])
def tier(c): return np.digitize(aqi(c), [50, 100, 150, 200, 300])
def met(y, p): return dict(R2=r2_score(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), MAE=mean_absolute_error(y, p), same_tier=float((tier(y) == tier(p)).mean()))


# ------------------------------------------------ 1-2. LOAD + PREPROCESS (each choice is justified in the printout)
def prep_city(d, log):
    d = d.set_index("date").sort_index().asfreq("D")                      # full calendar so lags are true 1-day lags
    s = d["pm25"]; log["missing_raw"] += int(s.isna().sum()); log["capped"] += int((s > CAP).sum())
    s = s.clip(upper=CAP).interpolate(limit=MAX_FILL, limit_area="inside")  # cap at scale max; fill only short gaps
    f = pd.DataFrame(index=d.index)
    f["pm25_today"], f["pm25_lag1"], f["pm25_lag2"] = s, s.shift(1), s.shift(2)
    f["pm25_roll7"] = s.rolling(7, min_periods=4).mean()
    doy = d.index.day_of_year; f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    for c in WEATHER:
        if c in d: f[c] = d[c].interpolate(limit=MAX_FILL, limit_area="inside")
    f["target"] = s.shift(-1)
    return f


raw = pd.read_csv(A.folder / "city_panel.csv", parse_dates=["date"])
log = dict(missing_raw=0, capped=0)
frames = {c: prep_city(g.drop(columns=["city"]), log) for c, g in raw.groupby("city")}
info = raw.drop_duplicates("city").set_index("city")
pieces = []
for c, f in frames.items():
    f = f.assign(city=c, country=info.loc[c, "country"], lat=info.loc[c, "lat"], lon=info.loc[c, "lon"], is_pk=int(info.loc[c, "country"] == "PK"))
    f["twin_pm25_today"] = frames[info.loc[c, "twin"]]["pm25_today"]      # the city across the border: known today, so no leakage
    pieces.append(f.rename_axis("date").reset_index())
P = pd.concat(pieces, ignore_index=True)
WX = [c for c in WEATHER if c in P and P[c].notna().any()]
SETS = {"A history only": HIST, "B + weather": HIST + WX, "C + weather + twin city": HIST + WX + ["twin_pm25_today"]}
n0 = len(P); P = P.dropna(subset=["target"] + SETS["C + weather + twin city"]).sort_values(["date", "city"]).reset_index(drop=True)
log["rows_dropped_for_gaps"] = n0 - len(P)
P.sort_values("date").groupby("city").tail(1).to_csv(OUT / "latest_features.csv", index=False)   # latest complete day per city, used by the app
tr, te = P[P.date < A.test_start], P[P.date >= A.test_start]
print(f"""SMOGKAL PIPELINE v2 - {P.city.nunique()} cities, {len(P)} city-days, features B/C use weather: {WX}
PREPROCESSING (why): reindex to a daily calendar so lags are real; cap at {CAP} ug/m3 (top of the AQI scale, rarer values are sensor/model artefacts);
  interpolate gaps <= {MAX_FILL} days only (smog episodes persist, longer gaps would invent data); drop remaining gap rows; log: {log}
SPLIT (why): chronological - train {tr.date.min().date()}..{tr.date.max().date()} ({len(tr)} rows), test {te.date.min().date()}..{te.date.max().date()} ({len(te)} rows);
  a random split would let tomorrow's weather leak into training. Test contains a full winter, the hardest regime.
SCALING (why): StandardScaler inside each Pipeline for linear regression (coefficients comparable, no test-set leakage); tree models do not need it.""")

# ------------------------------------------------ 3. FEATURE SET CHOICE (by train-only time-series CV, never by test)
tscv = TimeSeriesSplit(n_splits=3 if A.quick else 5)
hgb = lambda **k: HistGradientBoostingRegressor(max_depth=4, learning_rate=.05, max_iter=300, random_state=SEED, **k)
lin = lambda: Pipeline([("s", StandardScaler()), ("m", LinearRegression())])
cv = {k: float(-cross_val_score(hgb(), tr[v], tr.target, cv=tscv, scoring="neg_root_mean_squared_error").mean()) for k, v in SETS.items()}
bestset = min(cv, key=cv.get); X = SETS[bestset]
print("\nFeature-set CV RMSE (train only):", {k: round(v, 1) for k, v in cv.items()}, "-> using:", bestset)
abl = []
for k, v in SETS.items():                                                  # ablation: what do weather and the twin city add?
    for nm, mk in [("Linear", lin), ("Gradient boosting", hgb)]:
        abl.append({"features": k, "model": nm, **met(te.target, mk().fit(tr[v], tr.target).predict(te[v]))})
abl = pd.DataFrame(abl).round(3); abl.to_csv(OUT / "ablation.csv", index=False); print("\nABLATION (test):\n", abl.to_string(index=False))

# ------------------------------------------------ 4. BASELINE vs OPTIMISED
rf0 = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
grids = {"Random Forest": GridSearchCV(RandomForestRegressor(random_state=SEED, n_jobs=-1),
                                       {"n_estimators": [150] if A.quick else [200, 400], "max_depth": [8, None], "min_samples_leaf": [3, 10]}, cv=tscv, scoring="neg_root_mean_squared_error"),
         "Gradient Boosting": GridSearchCV(HistGradientBoostingRegressor(random_state=SEED),
                                           {"learning_rate": [.03, .1], "max_iter": [200] if A.quick else [200, 500], "max_depth": [3, 6], "l2_regularization": [0, 1]}, cv=tscv, scoring="neg_root_mean_squared_error")}
Xtr, ytr, Xte, yte = tr[X], tr.target, te[X], te.target
preds = {"Persistence (tomorrow = today)": te.pm25_today.values}
base = lin().fit(Xtr, ytr); preds["Linear Regression (baseline)"] = base.predict(Xte)
preds["Random Forest (default)"] = rf0.fit(Xtr, ytr).predict(Xte); preds["Gradient Boosting (default)"] = hgb().fit(Xtr, ytr).predict(Xte)
models, cvs = {"Linear Regression (baseline)": base}, {"Linear Regression (baseline)": -cross_val_score(lin(), Xtr, ytr, cv=tscv, scoring="neg_root_mean_squared_error").mean()}
for nm, g in grids.items():
    g.fit(Xtr, ytr); lab = f"{nm} (tuned)"; models[lab], cvs[lab], preds[lab] = g.best_estimator_, -g.best_score_, g.predict(Xte)
    print(f"best {nm}: {g.best_params_}  (CV RMSE {cvs[lab]:.1f})")
res = pd.DataFrame([{"model": k, **met(yte, p)} for k, p in preds.items()]).round(3); res.to_csv(OUT / "results_models.csv", index=False)
print("\nMODEL COMPARISON (test, ug/m3):\n", res.to_string(index=False))
best = min(cvs, key=cvs.get); bm, bp = models[best], preds[best]; M, B = met(yte, bp), met(yte, preds["Linear Regression (baseline)"])
Mp = met(yte, preds["Persistence (tomorrow = today)"])
print(f"\nSelected (lowest train CV RMSE): {best}. RMSE {B['RMSE']:.1f} (baseline) -> {M['RMSE']:.1f}; skill vs persistence {100 * (1 - M['RMSE'] / Mp['RMSE']):.1f}%.")
print(f"MEANING: explains {100 * M['R2']:.0f}% of the variance of tomorrow's PM2.5; typical error {M['RMSE']:.0f} ug/m3 (MAE {M['MAE']:.0f}), mean {yte.mean():.0f} ug/m3; right health tier on {100 * M['same_tier']:.0f}% of days.")

# ------------------------------------------------ 5. EVALUATION: per city, per country, winter vs rest
t = te.assign(pred=bp, pers=te.pm25_today.values, err=lambda d: d.target - d.pred)
rows = []
for c, g in t.groupby("city"):
    m = met(g.target, g.pred); rp = float(np.sqrt(mean_squared_error(g.target, g.pers)))
    rows.append({"city": c, "country": g.country.iloc[0], "n": len(g), **m, "RMSE_persistence": rp, "skill_vs_persistence": 1 - m["RMSE"] / rp})
pc = pd.DataFrame(rows).round(3); pc.to_csv(OUT / "per_city.csv", index=False); print("\nPER CITY (test):\n", pc.to_string(index=False))
reg = {k: float(np.sqrt((g.err ** 2).mean())) for k, g in t.groupby(t.date.dt.month.isin([11, 12, 1, 2]).map({True: "winter", False: "rest"}))}
ctry = {k: {kk: round(vv, 3) for kk, vv in met(g.target, g.pred).items()} for k, g in t.groupby("country")}
print("RMSE winter vs rest:", {k: round(v, 1) for k, v in reg.items()}, "| by country:", ctry)
imp = pd.Series(permutation_importance(bm, Xte, yte, n_repeats=5 if A.quick else 10, random_state=SEED, scoring="neg_root_mean_squared_error").importances_mean, index=X).sort_values()
fig, ax = plt.subplots(figsize=(6, 5)); imp.plot.barh(ax=ax); ax.set(xlabel="RMSE increase when shuffled (ug/m3)", title="Feature importance (pooled model)"); fig.tight_layout(); fig.savefig(OUT / "importance_city.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for k, g in t.groupby("country"): ax.scatter(g.target, g.pred, s=6, alpha=.4, label=k)
lim = [0, float(max(t.target.max(), t.pred.max())) * 1.05]; ax.plot(lim, lim, "k--"); ax.set(xlim=lim, ylim=lim, xlabel="Measured PM2.5 (ug/m3)", ylabel="Predicted", title=f"Parity ({best})"); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "parity_city.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); ax[0].scatter(t.pred, t.err, s=5, alpha=.4); ax[0].axhline(0, c="k", ls="--"); ax[0].set(xlabel="Predicted", ylabel="Residual", title="Residuals vs predicted")
ax[1].plot(t.groupby("date").err.mean(), lw=.8); ax[1].axhline(0, c="k", ls="--"); ax[1].set(title="Mean residual over time"); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(OUT / "residuals_city.png", dpi=130); plt.close(fig)

# ------------------------------------------------ 6. INDEPENDENT CHECK vs Punjab EPA monthly report (13 Nov-13 Dec 2026)
val = None
w = raw[(raw.date >= "2026-11-13") & (raw.date <= "2026-12-13") & raw.city.isin(EPA)]
if len(w) > 20:
    v = w.assign(a=aqi(w.pm25)).groupby("city")["a"].mean(); z = pd.DataFrame({"model_AQI": v, "EPA_AQI": pd.Series(EPA)}).dropna().round(1)
    val = dict(spearman=float(z.corr(method="spearman").iloc[0, 1]), mean_ratio=float((z.model_AQI / z.EPA_AQI).mean()), table=z.reset_index().to_dict("records"))
    print("\nCHECK vs Punjab EPA (independent ground monitors):\n", z.to_string(), f"\nrank correlation {val['spearman']:.2f}, CAMS/EPA mean ratio {val['mean_ratio']:.2f}")
joblib.dump(bm, OUT / "model_city.joblib")
meta = dict(best_model=best, feature_set=bestset, features=X, cv_rmse=round(cvs[best], 3), n_train=len(tr), n_test=len(te), test_start=A.test_start, log=log, metrics={k: round(v, 3) for k, v in M.items()},
            baseline_metrics={k: round(v, 3) for k, v in B.items()}, persistence_metrics={k: round(v, 3) for k, v in Mp.items()}, importance={k: round(float(v), 3) for k, v in imp.items()},
            ranges={c: [float(P[c].quantile(.02)), float(P[c].median()), float(P[c].quantile(.98))] for c in X}, regime_rmse=reg, by_country=ctry, epa_check=val)
json.dump(meta, open(OUT / "meta_city.json", "w"), indent=1); print("\nSaved to", OUT.resolve())
