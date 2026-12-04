"""Day 24 data: nflverse play-by-play 2016-2025 → raw/, Christmas climate for the venues → data/ (Open-Meteo archive)."""
import gzip, json
from pathlib import Path
import requests
R = Path(__file__).parent / "raw"; R.mkdir(exist_ok=True); D = Path(__file__).parent / "data"
for yr in range(2016, 2026):
    u = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{yr}.csv.gz"
    (R / f"pbp_{yr}.csv.gz").write_bytes(requests.get(u, timeout=300).content)
for name, lat, lon in (("chicago", 41.862, -87.617), ("philadelphia", 39.901, -75.168), ("denver", 39.744, -105.02)):
    j = requests.get("https://archive-api.open-meteo.com/v1/archive", params={"latitude": lat, "longitude": lon, "start_date": "2000-12-01",
                     "end_date": "2025-12-31", "hourly": "temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation",
                     "timezone": "America/Chicago"}, timeout=300).json()
    json.dump(j, gzip.open(D / f"climate_{name}.json.gz", "wt"))
