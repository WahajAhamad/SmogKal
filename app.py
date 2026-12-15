"""SmogKal Mark 8 - Streamlit backend. Tab 1 serves the Mark 7 interface with the real model results baked in; tab 2 runs the trained Python model live.
Run:  streamlit run app.py   (needs smogkal_city_out/ plus build_app.py and SmogKal_Mark8_template.html in the same folder)"""
import json, joblib, numpy as np, pandas as pd, streamlit as st, streamlit.components.v1 as components
from pathlib import Path
import build_app
H = Path(__file__).parent / "smogkal_city_out"
st.set_page_config("SmogKal - Punjab smog forecast", layout="wide")
st.markdown("<style>.block-container{padding:1rem 1rem 0 1rem;max-width:100%}</style>", unsafe_allow_html=True)


need = ["model_city.joblib", "meta_city.json", "latest_features.csv", "results_models.csv", "ablation.csv", "per_city.csv"]
miss = [f for f in need if not (H / f).exists()]
if miss:
    st.error("Missing in smogkal_city_out/: " + ", ".join(miss) + ". Run smogkal_city_ml.py and put its smogkal_city_out folder next to app.py.")
    st.stop()


@st.cache_data
def page(): return build_app.build()
@st.cache_resource
def load(): return joblib.load(H / "model_city.joblib"), json.load(open(H / "meta_city.json")), pd.read_csv(H / "latest_features.csv")


UNIT = {"pm25_today": "PM2.5 today (µg/m³)", "pm25_lag1": "PM2.5 yesterday (µg/m³)", "pm25_lag2": "PM2.5 two days ago (µg/m³)", "pm25_roll7": "7-day mean PM2.5 (µg/m³)",
        "temp_mean": "Temperature (°C)", "rh_mean": "Relative humidity (%)", "wind_speed_mean": "Wind speed (km/h)", "rain_sum": "Rain (mm/day)",
        "pressure_mean": "Surface pressure (hPa)", "cloud_mean": "Cloud cover (%)", "twin_pm25_today": "Twin city PM2.5 today (µg/m³)"}
TIER = ["Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]
aqi = lambda c: float(np.interp(np.clip(c, 0, 500.4), [0, 12, 35.4, 55.4, 150.4, 250.4, 350.4, 500.4], [0, 50, 100, 150, 200, 300, 400, 500]))
tier = lambda c: int(np.digitize(aqi(c), [50, 100, 150, 200, 300]))
t1, t2 = st.tabs(["SmogKal Atlas", "Live forecast (Python model)"])
with t1:
    components.html(page(), height=1400, scrolling=True)
with t2:
    model, meta, L = load(); F = meta["features"]
    st.markdown("Runs the trained model on the server. Inputs start from the latest complete day in the data; move the sliders to explore.")
    names = L.city.tolist(); city = st.selectbox("City", names, index=names.index("Lahore") if "Lahore" in names else 0)
    r0 = L[L.city == city].iloc[0]; d0 = st.date_input("Forecast issued on", pd.to_datetime(r0["date"])); doy = pd.Timestamp(d0).day_of_year
    x = {"doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25), "lat": r0.lat, "lon": r0.lon, "is_pk": r0.is_pk}
    cols, free = st.columns(3), [f for f in F if f in UNIT]
    for i, f in enumerate(free):
        lo, md, hi = meta["ranges"][f]; v = float(r0[f])
        x[f] = cols[i % 3].slider(UNIT[f], float(min(lo, v, 0 if f in ("rain_sum", "wind_speed_mean") else lo)), float(max(hi * 1.3, v, lo + 1)), v)
    y = float(model.predict(pd.DataFrame({k: [v] for k, v in x.items()})[F])[0])
    c1, c2, c3 = st.columns(3); c1.metric("Predicted PM2.5 tomorrow", f"{y:.0f} µg/m³"); c2.metric("US-EPA AQI", f"{aqi(y):.0f}"); c3.metric("Health tier", TIER[tier(y)])
    sel = st.selectbox("Sensitivity: vary one input, hold the rest", free, index=free.index("wind_speed_mean") if "wind_speed_mean" in free else 0)
    g = np.linspace(meta["ranges"][sel][0], meta["ranges"][sel][2] * 1.3, 30); S = pd.DataFrame({k: [v] * 30 for k, v in x.items()}); S[sel] = g
    st.line_chart(pd.DataFrame({"Predicted PM2.5 (µg/m³)": model.predict(S[F])}, index=pd.Index(g.round(1), name=UNIT[sel])))
