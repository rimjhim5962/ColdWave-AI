"""Download the training datasets for every city in weather.CITY_COORDS (Open-Meteo Archive API, 2021-2025).

Run from the project root (needs internet, a few minutes):  python scripts/download_data.py

Writes
  data/raw/<City>.csv          one file per city: the 7 daily features + temperature_2m_min, as Open-Meteo returns them
  data/coldwave_dataset.csv    all cities together, ready for analysis: city, date, the 7 features, month,
                               temperature_2m_min of the NEXT day and the label cold_risk_next_day (1 = next-day minimum <= 5 C)
Existing city files are reused; use --refresh to download everything again, or --cities Srinagar Patna for a few.
scripts/train_model.py reads the same data/raw files, so nothing is downloaded twice.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

import train_model as tm
from weather import CITY_COORDS, WEATHER_KEYS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="download again even if data/raw already has the city")
    ap.add_argument("--cities", nargs="+", metavar="CITY", help="only these cities (default: all in weather.py)")
    args = ap.parse_args(argv)

    wanted = sorted(args.cities) if args.cities else sorted(CITY_COORDS)
    unknown = [c for c in wanted if c not in CITY_COORDS]
    if unknown:
        sys.exit(f"Unknown city: {', '.join(unknown)}. Add it to CITY_COORDS in weather.py first.")

    for i, city in enumerate(wanted, 1):
        print(f"[{i}/{len(wanted)}] {city} ...", flush=True)
        tm.download(city, use_cache=not args.refresh)
        time.sleep(0.5)

    # combined file always covers every city that has a CSV in data/raw
    have = [c for c in sorted(CITY_COORDS) if (tm.CACHE_DIR / f"{c}.csv").exists()]
    parts = []
    for city in have:
        d = pd.read_csv(tm.CACHE_DIR / f"{city}.csv").sort_values("time").reset_index(drop=True)
        nxt = d["temperature_2m_min"].shift(-1)
        out = pd.DataFrame({"city": city, "date": d["time"]})
        for k in WEATHER_KEYS:
            out[k] = d[k]
        out["month"] = pd.to_datetime(d["time"]).dt.month
        out["next_day_temperature_2m_min"] = nxt
        out["cold_risk_next_day"] = (nxt <= tm.COLD_C).astype("Int64").where(nxt.notna())
        parts.append(out)
    full = pd.concat(parts, ignore_index=True)
    dest = tm.ROOT / "data" / "coldwave_dataset.csv"
    full.to_csv(dest, index=False)
    print(f"\nWrote {dest.relative_to(tm.ROOT)}: {len(full):,} rows, {len(have)} cities")
    print(full.groupby("city")["cold_risk_next_day"].agg(cold_days="sum", rows="count").to_string())
    print("\nNext: python scripts/train_model.py")


if __name__ == "__main__":
    main()
