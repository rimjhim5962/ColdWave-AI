"""Open-Meteo Forecast API client for ColdWave AI.

City coordinates are the SAME ones used to download the training data
(Archive API, 2021-2025), so inference and training describe the same grid cell.
"""
from datetime import datetime, timezone

import requests

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "Asia/Kolkata"   # same day boundaries as the training download

CITY_COORDS = {
    "Agra": (27.1767, 78.0081), "Amritsar": (31.6340, 74.8723), "Bhopal": (23.2599, 77.4126),
    "Chandigarh": (30.7333, 76.7794), "Dehradun": (30.3165, 78.0322), "Delhi": (28.6139, 77.2090),
    "Jaipur": (26.9124, 75.7873), "Lucknow": (26.8467, 80.9462), "Shimla": (31.1048, 77.1734),
    # Added later. The model only covers a city after scripts/train_model.py has been re-run.
    "Ahmedabad": (23.0225, 72.5714), "Gwalior": (26.2183, 78.1828), "Indore": (22.7196, 75.8577),
    "Jammu": (32.7266, 74.8570), "Jodhpur": (26.2389, 73.0243), "Kanpur": (26.4499, 80.3319),
    "Ludhiana": (30.9010, 75.8573), "Manali": (32.2432, 77.1892), "Nainital": (29.3919, 79.4542),
    "Patna": (25.5941, 85.1376), "Srinagar": (34.0837, 74.7973), "Varanasi": (25.3176, 82.9739),
}
# The seven weather features the model was trained on (exact Open-Meteo names)
WEATHER_KEYS = ["temperature_2m_mean", "temperature_2m_max", "relative_humidity_2m_mean",
                "wind_speed_10m_mean", "wind_speed_10m_max", "precipitation_sum", "pressure_msl_mean"]
CURRENT_KEYS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation", "pressure_msl"]


def fetch_forecast(city, days=4, timeout=10):
    """Fetch current conditions + daily forecast for a supported city.

    Raises requests.RequestException on network/API failure. Units are Open-Meteo
    defaults (degC, %, km/h, mm, hPa) - identical to the training download.
    """
    lat, lon = CITY_COORDS[city]
    params = {"latitude": lat, "longitude": lon, "timezone": TIMEZONE, "forecast_days": days,
              "current": ",".join(CURRENT_KEYS),
              "daily": ",".join(WEATHER_KEYS + ["temperature_2m_min"])}
    resp = requests.get(FORECAST_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    j = resp.json()
    d = j["daily"]
    rows = [{k: d[k][i] for k in d if k != "time"} | {"date": d["time"][i]} for i in range(len(d["time"]))]
    return {"city": city, "latitude": lat, "longitude": lon, "timezone": TIMEZONE,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "current": j.get("current", {}), "current_units": j.get("current_units", {}),
            "daily_units": j.get("daily_units", {}), "daily": rows,
            "source": "Open-Meteo Forecast API"}
