"""Check whether Forecast-API-style inputs are safe to feed the trained model.

Run from the project root (needs internet):  python scripts/validate_forecast_compat.py
Compares, for 2024-2025 and all nine cities:
  A) Archive API values  - the source the model was trained on
  B) Historical Forecast API values - what a forecast endpoint would have said
and reports per-feature bias/error plus the model's precision/recall/F1 at the
saved threshold using A-inputs vs B-inputs against the real next-day minimum.
Enable forecast inference (COLDWAVE_ENABLE_FORECAST_INFERENCE=1) only if B holds up.
"""
import sys, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import joblib, pandas as pd, requests
from sklearn.metrics import precision_recall_fscore_support
from weather import CITY_COORDS, WEATHER_KEYS, TIMEZONE

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
HIST_FC = "https://historical-forecast-api.open-meteo.com/v1/forecast"
START, END = "2024-01-01", "2025-12-31"
ARCHIVE_CACHE = ROOT / "data" / "raw"
FORECAST_CACHE = ROOT / "data" / "forecast_compat"
pkg = joblib.load(ROOT / "model" / "coldwave_model_package.pkl")
model, FEATS, THR = pkg["model"], pkg["features"], pkg["threshold"]


def daily(url, lat, lon, cache_path):
    if cache_path.exists():
        return pd.read_csv(cache_path)
    p = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END, "timezone": TIMEZONE,
         "daily": ",".join(WEATHER_KEYS + ["temperature_2m_min"])}
    for attempt in range(5):
        r = requests.get(url, params=p, timeout=120)
        if r.status_code != 429 or attempt == 4:
            r.raise_for_status()
            break
        retry_after = r.headers.get("Retry-After")
        try:
            delay = float(retry_after) if retry_after else 5 * (2 ** attempt)
        except ValueError:
            delay = 5 * (2 ** attempt)
        print(f"Rate limited; retrying in {delay:g}s", flush=True)
        time.sleep(delay)
    df = pd.DataFrame(r.json()["daily"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def design(df, city):
    X = df[WEATHER_KEYS].copy()
    X["Month"] = pd.to_datetime(df["time"]).dt.month
    for c in pkg["cities"]: X[f"City_{c}"] = int(c == city)
    return X[FEATS]


bias, rows = [], []
for city, (lat, lon) in CITY_COORDS.items():
    if city not in pkg["cities"]:
        continue                      # the model has no feature for this city yet
    a = daily(ARCHIVE, lat, lon, ARCHIVE_CACHE / f"{city}.csv")
    f = daily(HIST_FC, lat, lon, FORECAST_CACHE / f"{city}.csv")
    m = a.merge(f, on="time", suffixes=("_a", "_f")).dropna()
    for k in WEATHER_KEYS:
        d = m[k + "_f"] - m[k + "_a"]
        bias.append({"city": city, "feature": k, "bias": d.mean(), "mae": d.abs().mean()})
    a = a.set_index("time"); f = f.set_index("time")
    y = (a["temperature_2m_min"].shift(-1) <= 5).astype(float).where(a["temperature_2m_min"].shift(-1).notna())
    ok = y.notna() & f[WEATHER_KEYS].notna().all(axis=1) & a[WEATHER_KEYS].notna().all(axis=1)
    pa = model.predict_proba(design(a[ok].reset_index(), city))[:, 1]
    pf = model.predict_proba(design(f[ok].reset_index(), city))[:, 1]
    rows.append(pd.DataFrame({"city": city, "y": y[ok].values, "pa": pa, "pf": pf}))

print("\nForecast minus Archive, per feature (bias / MAE), all cities:")
print(pd.DataFrame(bias).groupby("feature")[["bias", "mae"]].mean().round(2))
print("\nShimla only:"); print(pd.DataFrame(bias).query("city=='Shimla'").set_index("feature")[["bias", "mae"]].round(2))
R = pd.concat(rows)
for name, col in (("Archive inputs (training-like)", "pa"), ("Forecast-source inputs", "pf")):
    p, r, f1, _ = precision_recall_fscore_support(R.y, R[col] >= THR, average="binary", zero_division=0)
    print(f"\n{name}: precision {p:.2f}  recall {r:.2f}  F1 {f1:.2f}")
print(f"\nDecision agreement between the two input sources: {((R.pa >= THR) == (R.pf >= THR)).mean():.1%}")
