"""The weather service: Christmas climatology from the Open-Meteo archive, and (on the day) the live forecast."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
# Christmas Day 2026 and Christmas Eve: venue, climate file, local kickoff hour (approximate)
GAMES = [
    {"game": "Texans at Eagles (24 Dec)", "venue": "Lincoln Financial Field", "climate": "philadelphia", "lat": 39.901, "lon": -75.168, "hour": 20, "day": 24, "altitude": 0},
    {"game": "Packers at Bears (25 Dec)", "venue": "Soldier Field", "climate": "chicago", "lat": 41.862, "lon": -87.617, "hour": 15, "day": 25, "altitude": 0},
    {"game": "Bills at Broncos (25 Dec)", "venue": "Empower Field at Mile High", "climate": "denver", "lat": 39.744, "lon": -105.02, "hour": 18, "day": 25, "altitude": 1},
]


def climatology(name: str, day: int, hour: int, window: int = 3) -> pd.DataFrame:
    """Hourly temperature (°F) and wind (mph) within ±window days of the date, ±1 hour of kickoff, 2000-2025.
    The archive was requested in America/Chicago time, so hours are converted to the venue's local hour."""
    j = json.load(gzip.open(DATA / f"climate_{name}.json.gz"))
    h = pd.DataFrame(j["hourly"]); h["time"] = pd.to_datetime(h["time"])
    shift = {"philadelphia": 1, "chicago": 0, "green_bay": 0, "denver": -1, "new_york": 1}.get(name, 0)
    h["local"] = h.time + pd.Timedelta(hours=shift)
    m = (h.local.dt.month == 12) & ((h.local.dt.day - day).abs() <= window) & ((h.local.dt.hour - hour).abs() <= 1)
    out = h[m].assign(temp_f=lambda x: x.temperature_2m * 9 / 5 + 32, wind_mph=lambda x: x.wind_speed_10m / 1.609,
                      gust_mph=lambda x: x.wind_gusts_10m / 1.609, precip=lambda x: (x.precipitation > 0.1).astype(int))
    return out[["local", "temp_f", "wind_mph", "gust_mph", "precip"]]


def forecast(lat: float, lon: float, when: str):
    """Live Open-Meteo forecast (run on the day; the forecast reaches ~16 days ahead)."""
    import requests
    r = requests.get("https://api.open-meteo.com/v1/forecast", params={"latitude": lat, "longitude": lon,
                     "hourly": "temperature_2m,wind_speed_10m,precipitation", "temperature_unit": "fahrenheit",
                     "wind_speed_unit": "mph", "timezone": "auto", "start_date": when, "end_date": when}, timeout=30)
    r.raise_for_status()
    return pd.DataFrame(r.json()["hourly"])
