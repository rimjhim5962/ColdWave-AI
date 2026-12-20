"""ColdWave AI - Flask backend.

Serves the dashboard and exposes the trained Random Forest through a small,
strictly validated JSON API. The model is loaded once at start-up and is never
modified. Missing or invalid inputs are rejected; nothing is defaulted to zero.
"""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from time import monotonic

import joblib
import pandas as pd
import requests
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from weather import CITY_COORDS, WEATHER_KEYS, fetch_forecast

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
app = Flask(__name__)

# ---- Load model package once -------------------------------------------------
MODEL = FEATURES = CITIES = None
THRESHOLD = 0.7
TARGET = ""
LOAD_ERROR = None
FEATURES_MATCH_JSON = None
try:
    package = joblib.load(MODEL_DIR / "coldwave_model_package.pkl")
    MODEL = package["model"]
    FEATURES = list(package["features"])      # exact training order
    THRESHOLD = float(package["threshold"])
    TARGET = package.get("target", "")
    CITIES = list(package["cities"])
    CITIES_WITHOUT_COLD_DAYS = package.get("cities_without_cold_days", [])
    POS_IDX = list(MODEL.classes_).index(1)    # column of the "cold" class
    with open(MODEL_DIR / "model_features.json", encoding="utf-8") as f:
        FEATURES_MATCH_JSON = json.load(f)["features"] == FEATURES
except Exception as exc:  # reported by /api/health, predictions return 503
    LOAD_ERROR = f"{type(exc).__name__}: {exc}"

# Plausible physical ranges (Open-Meteo daily units: degC, %, km/h, mm, hPa)
RANGES = {
    "temperature_2m_mean": (-60, 60, "degC"),
    "temperature_2m_max": (-60, 60, "degC"),
    "relative_humidity_2m_mean": (0, 100, "%"),
    "wind_speed_10m_mean": (0, 250, "km/h"),
    "wind_speed_10m_max": (0, 400, "km/h"),
    "precipitation_sum": (0, 1500, "mm"),
    "pressure_msl_mean": (800, 1100, "hPa"),
}


def _number(value):
    """Return a finite float, or None if value is not a real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


# Forecast inputs passed the historical compatibility check; set the environment variable to 0 to opt out.
FORECAST_INFERENCE_ENABLED = os.environ.get("COLDWAVE_ENABLE_FORECAST_INFERENCE", "1") == "1"
UNAVAILABLE_REASON = (
    "Forecast inference is disabled. Set COLDWAVE_ENABLE_FORECAST_INFERENCE=1 to enable it.")

WEATHER_CACHE = {}
WEATHER_CACHE_TTL = 300


def _forecast_cached(city):
    now = monotonic()
    cached = WEATHER_CACHE.get(city)
    if cached and now - cached["cached_at"] < WEATHER_CACHE_TTL:
        return cached["data"]
    data = fetch_forecast(city)
    WEATHER_CACHE[city] = {"cached_at": now, "data": data}
    return data


def _prefetch(cities):
    """Warm the forecast cache for several cities in parallel; return {city: error} for the ones that failed.

    With 20+ cities, fetching one after another could exceed the worker timeout.
    """
    now = monotonic()
    todo = [c for c in cities
            if c not in WEATHER_CACHE or now - WEATHER_CACHE[c]["cached_at"] >= WEATHER_CACHE_TTL]
    failed = {}

    def one(city):
        try:
            _forecast_cached(city)
        except (requests.RequestException, KeyError, ValueError) as exc:
            failed[city] = exc

    if todo:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(one, todo))
    return failed


def score(row):
    """Probability (0-1) of the cold class for one validated feature row."""
    X = pd.DataFrame([row])[FEATURES]            # enforce exact feature order
    return float(MODEL.predict_proba(X)[0][POS_IDX])


def build_row(payload):
    """Validate payload -> (feature dict in model order, list of error strings)."""
    errors, row = [], {}
    for name, (lo, hi, unit) in RANGES.items():
        if name not in payload:
            errors.append(f"Missing required feature: {name}")
            continue
        v = _number(payload[name])
        if v is None:
            errors.append(f"{name} must be a finite number")
        elif not lo <= v <= hi:
            errors.append(f"{name} must be between {lo} and {hi} {unit} (got {v})")
        else:
            row[name] = v

    month = _number(payload.get("Month")) if "Month" in payload else None
    if "Month" not in payload:
        errors.append("Missing required feature: Month")
    elif month is None or month != int(month) or not 1 <= month <= 12:
        errors.append("Month must be a whole number from 1 to 12")
    else:
        row["Month"] = float(month)

    # City: accept either "city": "Delhi" or the one-hot City_* columns
    city_cols = [f for f in FEATURES if f.startswith("City_")]
    if "city" in payload:
        if payload["city"] not in CITIES:
            errors.append(f"Unsupported city '{payload['city']}'. Supported: {', '.join(CITIES)}")
        else:
            for c in city_cols:
                row[c] = 1.0 if c == f"City_{payload['city']}" else 0.0
    else:
        missing = [c for c in city_cols if c not in payload]
        if missing:
            errors.append("Missing city columns: " + ", ".join(missing) + " (or send 'city')")
        else:
            vals = [_number(payload[c]) for c in city_cols]
            if any(v not in (0.0, 1.0) for v in vals) or sum(vals) != 1:
                errors.append("Exactly one City_* column must be 1 and the rest 0")
            else:
                row.update({c: v for c, v in zip(city_cols, vals)})
    return row, errors


# ---- Routes -------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    ok = MODEL is not None
    body = {"status": "ok" if ok else "error", "model_loaded": ok}
    if ok:
        body.update(
            model={
                "algorithm": type(MODEL).__name__,
                "n_estimators": MODEL.n_estimators,
                "max_depth": MODEL.max_depth,
                "class_weight": MODEL.class_weight,
                "n_features": len(FEATURES),
            },
            threshold=THRESHOLD, target=TARGET, cities=CITIES,
            features_match_json=FEATURES_MATCH_JSON,
            weather_cities=sorted(CITY_COORDS),
            cities_without_model=sorted(set(CITY_COORDS) - set(CITIES)),
        )
    else:
        body["error"] = LOAD_ERROR
    return jsonify(body), (200 if ok else 503)


@app.get("/api/sample")
def sample():
    """Historical test record for integration testing only (not live weather)."""
    with open(MODEL_DIR / "sample_input.json", encoding="utf-8") as f:
        data = json.load(f)
    city = next((c for c in CITIES or [] if data.get(f"City_{c}") == 1), None)
    return jsonify({"demo": True, "city": city, "input": data,
                    "note": "Historical test record - demonstration only, not a live prediction."})


@app.post("/api/predict")
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not loaded", "details": [LOAD_ERROR]}), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400
    row, errors = build_row(payload)
    if errors:
        return jsonify({"error": "Invalid input", "details": errors}), 400

    prob = score(row)
    return jsonify({
        "risk": "Cold Risk" if prob >= THRESHOLD else "No Cold Risk",
        "probability": round(prob * 100, 2),
        "threshold": round(THRESHOLD * 100, 2),
        "city": next(c[5:] for c in FEATURES if c.startswith("City_") and row[c] == 1),
    })


@app.get("/api/weather")
def weather():
    """Auto-fetch Open-Meteo data for a city and prepare (not necessarily score) the ML input."""
    city = request.args.get("city", "")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city '{city}'", "details": sorted(CITY_COORDS)}), 400
    if MODEL is None:
        return jsonify({"error": "Model not loaded", "details": [LOAD_ERROR]}), 503
    try:
        data = fetch_forecast(city)
    except (requests.RequestException, KeyError, ValueError) as exc:
        return jsonify({"error": "Could not retrieve weather from Open-Meteo", "details": [str(exc)]}), 502

    today = (data["current"].get("time") or data["daily"][0]["date"])[:10]
    day = next((d for d in data["daily"] if d["date"] == today), data["daily"][0])
    payload = {k: day.get(k) for k in WEATHER_KEYS}
    payload.update(Month=int(day["date"][5:7]), city=city)
    in_model = city in CITIES
    if in_model:
        row, errors = build_row(payload)         # same validation as manual input
    else:
        row, errors = {}, [f"The model has not been trained on {city} yet."]
    prepared = {"input_day": day["date"],
                "target_day": (date.fromisoformat(day["date"]) + timedelta(days=1)).isoformat(),
                "features": {f: row[f] for f in FEATURES} if not errors else None, "errors": errors}

    if not in_model:
        prediction = {"status": "unavailable",
                      "reason": f"The model has not been trained on {city} yet, so only weather is shown for it. "
                                "Re-run scripts/train_model.py to add it."}
    elif not FORECAST_INFERENCE_ENABLED:
        prediction = {"status": "unavailable", "reason": UNAVAILABLE_REASON}
    elif errors:
        prediction = {"status": "unavailable", "reason": "Open-Meteo returned incomplete data: " + "; ".join(errors)}
    else:
        prob = score(row)
        prediction = {"status": "ok", "risk": "Cold Risk" if prob >= THRESHOLD else "No Cold Risk",
                      "probability": round(prob * 100, 2), "threshold": round(THRESHOLD * 100, 2),
                      "city": city, "validated": True,
                      "caveat": (f"No cold-risk days (minimum <= 5 °C) were observed for {city} in the training data; "
                                 "this estimate is extrapolative."
                                 if city in CITIES_WITHOUT_COLD_DAYS else None)}
    return jsonify({**data, "prepared_input": prepared, "prediction": prediction})


@app.get("/api/monitor")
def monitor():
    """Summarize current and forecast conditions for every supported city."""
    cities = []
    errors = []
    failed = _prefetch(sorted(CITY_COORDS))
    for city in sorted(CITY_COORDS):
        if city in failed:
            errors.append({"city": city, "error": str(failed[city])})
            continue
        try:
            data = _forecast_cached(city)
            daily = data["daily"]
            coldest = min(daily, key=lambda d: d["temperature_2m_min"])
            tomorrow = daily[0]
            cities.append({
                "city": city,
                "latitude": data["latitude"],
                "longitude": data["longitude"],
                "current": data["current"],
                "temperature": tomorrow["temperature_2m_mean"],
                "minimum": tomorrow["temperature_2m_min"],
                "maximum": tomorrow["temperature_2m_max"],
                "humidity": tomorrow["relative_humidity_2m_mean"],
                "wind": tomorrow["wind_speed_10m_mean"],
                "precipitation": tomorrow["precipitation_sum"],
                "coldest_minimum": coldest["temperature_2m_min"],
                "coldest_date": coldest["date"],
                "status": "cold-alert" if tomorrow["temperature_2m_min"] <= 5 else "watch",
                "prediction_status": "available_in_city_dashboard",
            })
        except (requests.RequestException, KeyError, ValueError) as exc:
            errors.append({"city": city, "error": str(exc)})
    return jsonify({"cities": cities, "errors": errors, "source": "Open-Meteo Forecast API",
                    "model_prediction": "available from the city dashboard"})


def _safety_advice(day, current=None):
    minimum = day["temperature_2m_min"]
    humidity = day["relative_humidity_2m_mean"]
    wind = day["wind_speed_10m_mean"]
    rain = day["precipitation_sum"]
    advice = []
    if minimum <= 5:
        advice.extend([
            "Layer warm clothing and cover hands, ears, and head before going outside.",
            "Schedule strenuous outdoor activity for warmer daylight hours.",
            "Check on older adults, children, outdoor workers, and people with respiratory or cardiovascular conditions.",
        ])
    elif minimum <= 10:
        advice.extend([
            "Wear a warm layer, especially during early-morning and evening travel.",
            "Avoid prolonged exposure if the wind or rain increases.",
        ])
    else:
        advice.append("No unusually cold minimum is forecast, but continue normal winter precautions.")
    if wind >= 15:
        advice.append("Strong winds may increase wind chill; reduce exposed-skin time.")
    if rain >= 5:
        advice.append("Wet conditions may increase fall and hypothermia risk; use dry, insulated footwear.")
    if humidity >= 85:
        advice.append("High humidity can make cold feel more severe; keep clothing dry.")
    return advice


@app.get("/api/advisor")
def advisor():
    city = request.args.get("city", "")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city '{city}'", "details": sorted(CITY_COORDS)}), 400
    try:
        data = _forecast_cached(city)
    except (requests.RequestException, KeyError, ValueError) as exc:
        return jsonify({"error": "Could not retrieve weather from Open-Meteo", "details": [str(exc)]}), 502
    tomorrow = data["daily"][0]
    return jsonify({
        "city": city,
        "date": tomorrow["date"],
        "minimum": tomorrow["temperature_2m_min"],
        "maximum": tomorrow["temperature_2m_max"],
        "alerts": [
            {"level": "high", "message": "Cold minimum of 5 C or below forecast"}
            if tomorrow["temperature_2m_min"] <= 5 else
            {"level": "info", "message": "No 5 C-or-below minimum forecast in the first forecast day"}
        ],
        "advice": _safety_advice(tomorrow, data["current"]),
        "vulnerable_groups": [
            {"group": "Older adults", "guidance": "Check indoor warmth, heating use, mobility, and access to medicines."},
            {"group": "Children", "guidance": "Use dry, layered clothing and limit prolonged outdoor exposure."},
            {"group": "Outdoor and homeless populations", "guidance": "Arrange shelter access, warm meals, blankets, and regular welfare checks."},
            {"group": "People with heart or respiratory conditions", "guidance": "Avoid sudden cold exposure and follow prescribed medical plans."},
        ],
        "source": "Open-Meteo Forecast API",
        "disclaimer": "Weather guidance is not an official IMD alert and is separate from the validated ML model.",
    })


@app.get("/api/alerts")
def alerts():
    """Generate app-level weather alerts from forecast minima; never scores live data with the ML model."""
    city = request.args.get("city")
    cities = [city] if city in CITY_COORDS else (sorted(CITY_COORDS) if not city else [])
    if city and not cities:
        return jsonify({"error": f"Unsupported city '{city}'", "details": sorted(CITY_COORDS)}), 400
    output = []
    failed = _prefetch(cities)
    for name in cities:
        if name in failed:
            continue
        try:
            data = _forecast_cached(name)
            for day in data["daily"]:
                minimum = day["temperature_2m_min"]
                if minimum <= 5:
                    output.append({
                        "city": name,
                        "date": day["date"],
                        "level": "high",
                        "minimum": minimum,
                        "title": f"Cold weather watch: {name}",
                        "message": f"Forecast minimum is {minimum:.1f} C on {day['date']}.",
                        "source": "Open-Meteo Forecast API",
                    })
        except (requests.RequestException, KeyError, ValueError):
            continue
    return jsonify({"alerts": output, "count": len(output),
                    "ml_prediction_status": "not used", "source": "Open-Meteo Forecast API"})


@app.get("/api/history")
def history():
    city = request.args.get("city", "")
    if city not in CITY_COORDS:
        return jsonify({"error": f"Unsupported city '{city}'", "details": sorted(CITY_COORDS)}), 400
    try:
        days = int(request.args.get("days", "30"))
        days = max(7, min(days, 366))
    except ValueError:
        return jsonify({"error": "days must be a whole number"}), 400
    end = date.today()
    start = end - timedelta(days=days - 1)
    lat, lon = CITY_COORDS[city]
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "Asia/Kolkata",
        "daily": ",".join(WEATHER_KEYS + ["temperature_2m_min"]),
    }
    try:
        response = requests.get("https://archive-api.open-meteo.com/v1/archive",
                                params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        daily = payload["daily"]
        rows = [
            {
                "date": daily["time"][i],
                "temperature_2m_mean": daily["temperature_2m_mean"][i],
                "temperature_2m_max": daily["temperature_2m_max"][i],
                "temperature_2m_min": daily["temperature_2m_min"][i],
                "relative_humidity_2m_mean": daily["relative_humidity_2m_mean"][i],
                "wind_speed_10m_mean": daily["wind_speed_10m_mean"][i],
                "precipitation_sum": daily["precipitation_sum"][i],
                "pressure_msl_mean": daily["pressure_msl_mean"][i],
            }
            for i in range(len(daily["time"]))
        ]
    except (requests.RequestException, KeyError, ValueError) as exc:
        return jsonify({"error": "Could not retrieve historical weather", "details": [str(exc)]}), 502
    valid = [row for row in rows if row["temperature_2m_min"] is not None]
    minima = [row["temperature_2m_min"] for row in valid]
    cold_days = [row for row in valid if row["temperature_2m_min"] <= 5]
    return jsonify({
        "city": city,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "source": "Open-Meteo Archive API",
        "dataset_status": "The packaged local training dataset was not found in the workspace; these analytics are read-only archive observations.",
        "summary": {
            "days": len(valid),
            "cold_days": len(cold_days),
            "cold_day_percentage": round(len(cold_days) * 100 / len(valid), 1) if valid else 0,
            "minimum": min(minima) if minima else None,
            "mean_minimum": round(sum(minima) / len(minima), 1) if minima else None,
        },
        "daily": rows,
    })


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(Exception)
def unexpected(exc):
    if isinstance(exc, HTTPException):          # 405, 404, ... keep their own code
        return jsonify({"error": exc.description}), exc.code
    app.logger.exception(exc)
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")), debug=False)
