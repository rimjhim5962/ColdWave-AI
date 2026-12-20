"""Smoke tests: run from the project root with `pytest`. No internet needed."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import app  # noqa: E402


@pytest.fixture()
def client():
    return app.test_client()


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200 and b"ColdWave AI" in r.data


def test_health_reports_model_loaded(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["model_loaded"] is True and body["features_match_json"] is True


def test_predict_sample_record(client):
    sample = json.loads((ROOT / "model" / "sample_input.json").read_text())
    r = client.post("/api/predict", json=sample)
    assert r.status_code == 200
    assert r.get_json()["risk"] in ("Cold Risk", "No Cold Risk")


def test_predict_rejects_missing_fields(client):
    r = client.post("/api/predict", json={"city": "Delhi"})
    assert r.status_code == 400


def test_unknown_city_rejected(client):
    assert client.get("/api/weather?city=Atlantis").status_code == 400
    assert client.get("/api/advisor?city=Atlantis").status_code == 400


def _fake_forecast(city, days=4):
    keys = ["temperature_2m_mean", "temperature_2m_max", "relative_humidity_2m_mean", "wind_speed_10m_mean",
            "wind_speed_10m_max", "precipitation_sum", "pressure_msl_mean"]
    vals = dict(zip(keys, [8.0, 14.0, 70.0, 5.0, 9.0, 0.0, 1015.0]))
    daily = [{**vals, "temperature_2m_min": 3.0, "date": f"2026-01-{10 + i:02d}"} for i in range(days)]
    return {"city": city, "latitude": 0, "longitude": 0, "timezone": "Asia/Kolkata", "fetched_at": "2026-01-10T00:00:00+00:00",
            "current": {"time": "2026-01-10T10:00"}, "current_units": {}, "daily_units": {}, "daily": daily,
            "source": "test"}


def test_city_lists_agree_between_backend_and_frontend():
    from weather import CITY_COORDS
    js = (ROOT / "static" / "script.js").read_text(encoding="utf-8")
    block = js.split("const CITY_POS = {", 1)[1].split("};", 1)[0]
    assert set(re.findall(r"(\w+): \[", block)) == set(CITY_COORDS)


def test_city_without_model_support_shows_weather_only(client, monkeypatch):
    import app as appmod
    monkeypatch.setattr(appmod, "CITIES", [c for c in appmod.CITIES if c != "Srinagar"])
    monkeypatch.setattr(appmod, "fetch_forecast", _fake_forecast)
    r = client.get("/api/weather?city=Srinagar")
    assert r.status_code == 200
    body = r.get_json()
    assert body["prediction"]["status"] == "unavailable" and "not been trained" in body["prediction"]["reason"]
    assert body["prepared_input"]["features"] is None


def test_indore_weather_returns_live_prediction_with_training_caveat(client, monkeypatch):
    import app as appmod
    assert "Indore" in appmod.CITIES
    monkeypatch.setattr(appmod, "fetch_forecast", _fake_forecast)
    body = client.get("/api/weather?city=Indore").get_json()
    prediction = body["prediction"]
    assert prediction["status"] == "ok"
    assert prediction["city"] == "Indore" and 0 <= prediction["probability"] <= 100
    assert prediction["validated"] is True
    assert "extrapolative" in prediction["caveat"]


def test_live_forecast_inference_can_be_disabled(client, monkeypatch):
    import app as appmod
    monkeypatch.setattr(appmod, "FORECAST_INFERENCE_ENABLED", False)
    monkeypatch.setattr(appmod, "fetch_forecast", _fake_forecast)
    prediction = client.get("/api/weather?city=Delhi").get_json()["prediction"]
    assert prediction["status"] == "unavailable"
    assert "disabled" in prediction["reason"]


def test_monitor_returns_every_city(client, monkeypatch):
    import app as appmod
    from weather import CITY_COORDS
    monkeypatch.setattr(appmod, "WEATHER_CACHE", {})
    monkeypatch.setattr(appmod, "fetch_forecast", _fake_forecast)
    body = client.get("/api/monitor").get_json()
    assert len(body["cities"]) == len(CITY_COORDS) and not body["errors"]
    assert body["model_prediction"] == "available from the city dashboard"
    assert all(c["prediction_status"] == "available_in_city_dashboard" for c in body["cities"])
