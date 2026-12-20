# ColdWave AI

Cold-weather monitoring, safety guidance and a machine-learning cold-risk model for Indian cities.
Weather, alerts and safety guidance cover 21 cities (Agra, Ahmedabad, Amritsar, Bhopal, Chandigarh, Dehradun,
Delhi, Gwalior, Indore, Jaipur, Jammu, Jodhpur, Kanpur, Lucknow, Ludhiana, Manali, Nainital, Patna, Shimla,
Srinagar, Varanasi). The ML model covers a city once `scripts/train_model.py` has been run with it
(see *Adding cities*); until then a city shows weather only.

> Experimental decision-support prototype. Not an official meteorological warning system and not a
> replacement for IMD alerts. A "cold day" here means a minimum of 5 °C or below (project-defined).

## Features

- Live India risk map (Leaflet) with temperature markers; click a marker to open that city's dashboard
- Coldest-cities summary, city cards with severity bands (severe / cold day / chilly / mild)
- "Use my location" finds the nearest monitored city (browser permission; nothing is uploaded)
- City dashboard: current conditions, wind-chill "feels like", 4-day forecast table and charts
- Safety advisor, vulnerable-groups guidance and forecast cold alerts with browser notifications
- Winter preparedness checklist saved on the device
- Share a text summary (native share sheet on phones, clipboard elsewhere)
- Remembers the last city; refreshes live data every 10 minutes
- 30-day history, model transparency page, print-friendly dashboard

## Project layout

```
coldwave-ai/
├── app.py                      Flask app and JSON API
├── weather.py                  Open-Meteo client and city coordinates
├── model/
│   ├── coldwave_model_package.pkl   Trained Random Forest + features, threshold, cities
│   ├── model_features.json          Feature order check
│   ├── sample_input.json            Historical record for testing /api/predict
│   └── archive/                     Older raw model file (not loaded by the app)
├── templates/index.html        Website page
├── static/style.css            Styles
├── static/script.js            Dashboard logic
├── scripts/download_data.py              Downloads the training datasets (data/raw, data/coldwave_dataset.csv)
├── scripts/train_model.py                Retrains the model for every city in weather.py
├── scripts/validate_forecast_compat.py   Checks if forecast inputs are safe for the model
├── tests/test_api.py           Smoke tests
├── docs/project-brief.md       Original project brief
├── requirements.txt / requirements-dev.txt
├── Dockerfile / .dockerignore / Procfile
└── .env.example
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python app.py                      # http://127.0.0.1:5000
pytest                             # optional smoke tests
```

## Run in production

```bash
gunicorn app:app --workers 2 --threads 4 --timeout 60 --bind 0.0.0.0:8000
```

Or with Docker:

```bash
docker build -t coldwave-ai .
docker run -p 8000:8000 coldwave-ai
```

Health check: `GET /api/health`. Hosts that read a `Procfile` (Render, Railway, Heroku) work as is.

## API

| Route | Purpose |
|---|---|
| `GET /api/health` | Model status and configuration |
| `GET /api/monitor` | Forecast summary for all cities |
| `GET /api/weather?city=` | Current and forecast weather for one city |
| `GET /api/advisor?city=` | Safety guidance from the forecast |
| `GET /api/alerts[?city=]` | Cold weather alerts (forecast minimum of 5 °C or below) |
| `GET /api/history?city=&days=` | Past observations from the Open-Meteo Archive |
| `POST /api/predict` | Score one validated feature record |
| `GET /api/sample` | Historical test record (demo only) |

## Adding cities

1. Add the city and its coordinates to `CITY_COORDS` in `weather.py` **and** to `CITY_POS` in `static/script.js`
   (`pytest` fails if the two lists differ).
2. Run `python scripts/download_data.py` (needs internet) to fetch the 2021-2025 datasets into `data/`, then
   `python scripts/train_model.py` (downloads anything missing, retrains, writes a new `model/coldwave_model_package.pkl` and keeps the old one in `model/archive/`).
3. Run `pytest`, then update the numbers in the *About the model* section of `templates/index.html` from the
   script's output.

Cities in `CITY_COORDS` that the model has not been trained on still get weather, alerts and safety guidance;
`GET /api/health` lists them under `cities_without_model`.

## Live predictions

The model is trained for all 21 monitored cities. Historical Forecast API inputs (2024-2025) were
compared with Archive API inputs across all cities: the forecast-source inputs achieved 89% precision,
77% recall and 83% F1, with 99.3% decision agreement. Forecast inference is enabled by default; set
`COLDWAVE_ENABLE_FORECAST_INFERENCE=0` to disable it.

Run `python scripts/validate_forecast_compat.py` to repeat the compatibility check. It uses cached
training data from `data/raw/` and caches historical forecast responses in `data/forecast_compat/`.

## Known model limits

Ahmedabad, Bhopal, Indore and Patna had no cold-risk days in the training data, so estimates for these
cities extrapolate from patterns learned across the other cities. Srinagar supplies 29% of cold-risk
days. The 80% threshold was chosen on 2023 validation data. See the Model section of the website for
the full evaluation.

## Data

Training datasets live in `data/` (per-city CSVs in `data/raw/`, combined `data/coldwave_dataset.csv`); create or refresh
them with `python scripts/download_data.py`.

Weather data: [Open-Meteo](https://open-meteo.com/). Map tiles: OpenStreetMap contributors.
