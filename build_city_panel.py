"""[Mark 8] SmogKal - STEP 1: build ONE city panel: 12 Punjab cities (6 Pakistan + 6 India), same source on both sides of the border.
Daily PM2.5 (ug/m3) from Open-Meteo Air Quality (CAMS global model, same source as the Kaggle Faisalabad file) + daily ERA5 weather (Open-Meteo).
RUN (needs internet, free, no key):   pip install pandas numpy requests
      python build_city_panel.py            <- writes city_panel.csv next to this script (or:  python build_city_panel.py "C:/data")
      optional:  --start 2022-08-01
Cached per-city files panel_<city>.csv are reused on re-runs (delete one to re-download it).
NOTE: CAMS is a ~40 km model product, not a ground monitor: it smooths urban peaks. Say so in the report."""
import sys, time
from datetime import date, timedelta
from pathlib import Path
import numpy as np, pandas as pd, requests

AQ = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "precipitation", "wind_speed_10m", "cloud_cover"]
# name, country, lat, lon, twin city across the border (same pairs as the app map)
CITIES = [("Lahore", "PK", 31.5204, 74.3587, "Amritsar"), ("Faisalabad", "PK", 31.4504, 73.1350, "Ludhiana"),
          ("Gujranwala", "PK", 32.1877, 74.1945, "Jalandhar"), ("Multan", "PK", 30.1575, 71.5249, "Bathinda"),
          ("Rawalpindi", "PK", 33.5651, 73.0169, "Mohali"), ("Bahawalpur", "PK", 29.3956, 71.6836, "Patiala"),
          ("Amritsar", "IN", 31.6340, 74.8723, "Lahore"), ("Ludhiana", "IN", 30.9010, 75.8573, "Faisalabad"),
          ("Jalandhar", "IN", 31.3260, 75.5762, "Gujranwala"), ("Bathinda", "IN", 30.2110, 74.9455, "Multan"),
          ("Mohali", "IN", 30.7046, 76.7179, "Rawalpindi"), ("Patiala", "IN", 30.3398, 76.3869, "Bahawalpur")]


def get_hourly(url, lat, lon, start, end, variables):
    """Download hourly data year by year (keeps each request small) and return one DataFrame."""
    frames = []
    for y in range(start.year, end.year + 1):
        a, b = max(start, pd.Timestamp(y, 1, 1)), min(end, pd.Timestamp(y, 12, 31))
        if a > b:
            continue
        p = dict(latitude=lat, longitude=lon, hourly=",".join(variables), start_date=a.date().isoformat(), end_date=b.date().isoformat(), timezone="auto")
        for k in range(4):
            r = requests.get(url, params=p, timeout=90)
            if r.status_code == 200:
                break
            time.sleep(5 * (k + 1))
        else:
            raise RuntimeError(f"Open-Meteo request failed ({y}): {r.status_code} {r.text[:200]}")
        frames.append(pd.DataFrame(r.json()["hourly"])); time.sleep(1)
    h = pd.concat(frames, ignore_index=True)
    h["date"] = pd.to_datetime(h["time"]).dt.normalize()
    return h


def daily_city(lat, lon, start, end):
    h = get_hourly(AQ, lat, lon, start, end, ["pm2_5"])
    g = h.groupby("date")["pm2_5"]
    pm = g.mean().where(g.count() >= 18).rename("pm25")                  # a daily mean needs >= 18 valid hours
    w = get_hourly(WX, lat, lon, start, end - timedelta(days=6), HOURLY)  # ERA5 lags ~5 days behind today
    g = w.groupby("date")
    wd = pd.DataFrame({"temp_mean": g["temperature_2m"].mean(), "rh_mean": g["relative_humidity_2m"].mean(),
                       "wind_speed_mean": g["wind_speed_10m"].mean(), "rain_sum": g["precipitation"].sum(min_count=1),
                       "pressure_mean": g["surface_pressure"].mean(), "cloud_mean": g["cloud_cover"].mean()})
    d = pd.DataFrame(pm).join(wd, how="left"); d.index.name = "date"
    return d


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    folder = Path(args[0]) if args else Path(__file__).resolve().parent
    start = pd.Timestamp(sys.argv[sys.argv.index("--start") + 1] if "--start" in sys.argv else "2022-08-01")
    end = pd.Timestamp(date.today())
    rows = []
    for name, ctry, lat, lon, twin in CITIES:
        cache = folder / f"panel_{name.lower()}.csv"
        if cache.exists():
            d = pd.read_csv(cache, index_col=0, parse_dates=True)
        else:
            print("Downloading", name, "...", flush=True)
            d = daily_city(lat, lon, start, end); d.to_csv(cache)
        rows.append(d.reset_index().assign(city=name, country=ctry, lat=lat, lon=lon, twin=twin))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(folder / "city_panel.csv", index=False)
    print("\nCOVERAGE (days with PM2.5):")
    print(out.groupby("city")["pm25"].apply(lambda s: f"{s.notna().sum()} days").to_string())
    print("\nSaved", folder / "city_panel.csv", "\nNext: python smogkal_city_ml.py")


if __name__ == "__main__":
    main()
