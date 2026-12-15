"""Bake the real model results into the Mark 8 page. Run after smogkal_city_ml.py:   python build_app.py   -> SmogKal_Mark8.html (a single static file)"""
import json, joblib, numpy as np, pandas as pd
from pathlib import Path
TEAM = ""   # optional, shown on the Problem page, e.g. "Name One (reg no.), Name Two (reg no.)"
H = Path(__file__).parent; O = H / "smogkal_city_out"
aqi = lambda c: np.interp(np.clip(c, 0, 500.4), [0, 12, 35.4, 55.4, 150.4, 250.4, 350.4, 500.4], [0, 50, 100, 150, 200, 300, 400, 500])


def payload():
    meta = json.load(open(O / "meta_city.json")); model = joblib.load(O / "model_city.joblib"); L = pd.read_csv(O / "latest_features.csv")
    L["pm25"] = model.predict(L[meta["features"]]); L["aqi"] = aqi(L.pm25)
    rec = lambda f: pd.read_csv(O / f).round(3).to_dict("records")
    return dict(meta=meta, models=rec("results_models.csv"), ablation=rec("ablation.csv"), per_city=rec("per_city.csv"), date=str(L.date.max())[:10],
                cities=[dict(city=r.city, country=r.country, pm25=round(float(r.pm25), 1), aqi=round(float(r.aqi), 1)) for r in L.itertuples()])


def build():
    html = (H / "SmogKal_Mark8_template.html").read_text(encoding="utf-8")
    team = " · " + TEAM.replace("`", "").replace("${", "").replace("<", "&lt;") if TEAM.strip() else ""
    out = html.replace("/*TEAM*/", team).replace("/*CITY_JSON*/null", json.dumps(payload(), default=float), 1)
    try:
        (H / "SmogKal_Mark8.html").write_text(out, encoding="utf-8")
    except OSError:
        pass
    return out


if __name__ == "__main__":
    build(); print("Wrote", H / "SmogKal_Mark8.html")
