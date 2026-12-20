"""Train the ColdWave cold-risk model for every city in weather.CITY_COORDS.

Run from the project root (needs internet, a few minutes):  python scripts/train_model.py

What it does (same set-up as the model that shipped with the project):
  1. Downloads daily Open-Meteo ARCHIVE data, 2021-2025, for every city in CITY_COORDS
     (saved in data/raw/, so a re-run does not download again; use --refresh to re-download).
  2. Target: next-day minimum temperature <= 5 C.  Features: the 7 daily weather values,
     Month and one-hot City columns.
  3. Random Forest (200 trees, max depth 10, balanced class weights).
  4. Time-based split: fit on 2021-2022 -> pick the alert threshold on 2023
     -> refit on 2021-2023 -> report on the untouched 2024-2025 test years.
  5. Writes model/coldwave_model_package.pkl, model_features.json, sample_input.json and
     metrics.json. The previous package is copied to model/archive/ first.

The numbers it prints are the ones to put in the "About the model" section of the website.
"""
import argparse
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from weather import CITY_COORDS, TIMEZONE, WEATHER_KEYS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2021-01-01", "2025-12-31"
COLD_C = 5.0
TARGET = "Next-day minimum temperature <= 5°C"
RF_PARAMS = dict(n_estimators=200, max_depth=10, min_samples_leaf=2, min_samples_split=5,
                 class_weight="balanced", random_state=42, n_jobs=-1)
MODEL_DIR = ROOT / "model"
CACHE_DIR = ROOT / "data" / "raw"        # per-city CSVs, shared with scripts/download_data.py


def download(city, use_cache=True):
    """Daily archive values for one city (raw Open-Meteo columns, including temperature_2m_min)."""
    cache = CACHE_DIR / f"{city}.csv"
    if use_cache and cache.exists():
        return pd.read_csv(cache)
    lat, lon = CITY_COORDS[city]
    params = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END, "timezone": TIMEZONE,
              "daily": ",".join(WEATHER_KEYS + ["temperature_2m_min"])}
    for attempt in range(4):
        try:
            r = requests.get(ARCHIVE_URL, params=params, timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))      # also covers Open-Meteo rate limiting (HTTP 429)
    df = pd.DataFrame(r.json()["daily"])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def build_dataset(frames, cities):
    """One row per city-day: features for day D, target = (minimum on D+1 <= 5 C)."""
    parts = []
    for city in cities:
        d = frames[city].sort_values("time").reset_index(drop=True)
        nxt = d["temperature_2m_min"].shift(-1)
        d["target"] = (nxt <= COLD_C).astype(float).where(nxt.notna())
        d["city"] = city
        parts.append(d)
    data = pd.concat(parts, ignore_index=True).dropna(subset=WEATHER_KEYS + ["target"]).reset_index(drop=True)
    data["date"] = pd.to_datetime(data["time"])
    X = data[WEATHER_KEYS].copy()
    X["Month"] = data["date"].dt.month
    for c in cities:
        X[f"City_{c}"] = (data["city"] == c).astype(int)
    return X.astype(float), data["target"].astype(int), data[["city", "date"]]


def pick_threshold(y, p):
    """Threshold with the best cold-class F1 on the validation year (0.30 - 0.90)."""
    best_f1, best_t = -1.0, 0.7
    for t in np.arange(0.30, 0.9001, 0.05):
        f1 = precision_recall_fscore_support(y, p >= t, average="binary", zero_division=0)[2]
        if f1 > best_f1 + 1e-9:
            best_f1, best_t = f1, round(float(t), 2)
    return best_t


def prf(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return float(p), float(r), float(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="ignore data/raw and download again")
    ap.add_argument("--threshold", type=float, help="use this alert threshold instead of picking one on 2023")
    ap.add_argument("--no-save", action="store_true", help="train and report only; do not touch model/")
    args = ap.parse_args(argv)

    cities = sorted(CITY_COORDS)
    frames = {}
    for i, city in enumerate(cities, 1):
        print(f"[{i}/{len(cities)}] downloading {city} ...", flush=True)
        frames[city] = download(city, use_cache=not args.refresh)
        time.sleep(0.5)
    X, y, meta = build_dataset(frames, cities)
    year = meta["date"].dt.year
    print(f"\n{len(X):,} city-days, {int(y.sum()):,} cold-risk days ({y.mean():.1%}), {len(cities)} cities")

    totals = meta.assign(y=y).groupby("city")["y"].agg(["sum", "count"])
    none = [c for c in cities if totals.loc[c, "sum"] == 0]
    if none:
        print("WARNING - no cold-risk day in the data for:", ", ".join(none),
              "\n          the model cannot learn a positive example for these cities.")

    # threshold on 2023, fitted on 2021-2022 only
    tr, va = year <= 2022, year == 2023
    val_model = RandomForestClassifier(**RF_PARAMS).fit(X[tr], y[tr])
    p_val = val_model.predict_proba(X[va])[:, list(val_model.classes_).index(1)]
    threshold = args.threshold if args.threshold is not None else pick_threshold(y[va], p_val)

    # final model on 2021-2023, evaluated on the untouched 2024-2025 years
    fit_mask, te = year <= 2023, year >= 2024
    model = RandomForestClassifier(**RF_PARAMS).fit(X[fit_mask], y[fit_mask])
    pos = list(model.classes_).index(1)
    p_te = model.predict_proba(X[te])[:, pos]
    pred = p_te >= threshold
    yt = y[te]
    precision, recall, f1 = prf(yt, pred)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    acc = float(accuracy_score(yt, pred))

    per_city = {}
    for c in cities:
        m = (meta.loc[te, "city"] == c).values
        yc, pc = yt[m], pred[m]
        pr, rc, f = prf(yc, pc) if yc.sum() else (None, None, None)
        per_city[c] = {"test_days": int(m.sum()), "cold_days_test": int(yc.sum()), "cold_days_all": int(totals.loc[c, "sum"]),
                       "precision": pr, "recall": rc, "f1": f}

    print(f"\nThreshold: {threshold:.0%}" + ("" if args.threshold is not None else "  (best cold-class F1 on 2023)"))
    print(f"Test 2024-2025 ({int(te.sum()):,} days): accuracy {acc:.1%}  precision {precision:.1%}  recall {recall:.1%}  F1 {f1:.1%}")
    print(f"Confusion matrix: no-risk -> {tn} correct / {fp} false alarms;  risk -> {tp} caught / {fn} missed")
    print("\nPer city (test years):  cold days | precision | recall")
    for c, v in per_city.items():
        fmt = lambda x: "  n/a" if x is None else f"{x:5.0%}"
        print(f"  {c:<11} {v['cold_days_test']:>4} of {v['test_days']:<4} {fmt(v['precision'])}  {fmt(v['recall'])}")
    top = totals["sum"].idxmax()
    share = totals.loc[top, "sum"] / totals["sum"].sum()
    print(f"\nFor the website's 'Read these results with care' paragraph: {top} supplies {int(totals.loc[top, 'sum']):,} of "
          f"{int(totals['sum'].sum()):,} cold-risk days ({share:.0%}); cities with none: {', '.join(none) or 'none'}.")

    if args.no_save:
        print("\n--no-save: nothing written.")
        return model

    MODEL_DIR.mkdir(exist_ok=True)
    pkg_path = MODEL_DIR / "coldwave_model_package.pkl"
    if pkg_path.exists():
        (MODEL_DIR / "archive").mkdir(exist_ok=True)
        old = joblib.load(pkg_path)
        backup = MODEL_DIR / "archive" / f"coldwave_model_package_{len(old['cities'])}cities.pkl"
        shutil.copy2(pkg_path, backup)
        print(f"\nPrevious package saved to {backup.relative_to(ROOT)}")
    features = list(X.columns)
    joblib.dump({"model": model, "features": features, "threshold": float(threshold), "target": TARGET,
                 "cities": cities, "cities_without_cold_days": none}, pkg_path)
    (MODEL_DIR / "model_features.json").write_text(
        json.dumps({"features": features, "threshold": float(threshold), "cities": cities}, indent=4), encoding="utf-8")
    cand = X[te & (meta["date"].dt.month == 1) & (meta["city"] == cities[0])]
    sample = (cand if len(cand) else X[te]).iloc[0].to_dict()
    (MODEL_DIR / "sample_input.json").write_text(json.dumps(sample, indent=4), encoding="utf-8")
    (MODEL_DIR / "metrics.json").write_text(json.dumps({
        "threshold": float(threshold), "test_days": int(te.sum()), "accuracy": acc, "precision": precision,
        "recall": recall, "f1": f1, "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "per_city": per_city}, indent=2), encoding="utf-8")
    print("Wrote model/coldwave_model_package.pkl, model_features.json, sample_input.json, metrics.json")
    print("Next: python scripts/validate_forecast_compat.py, then update the Model section of templates/index.html.")
    return model


if __name__ == "__main__":
    main()
