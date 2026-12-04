"""nflverse play-by-play 2016-2025 → data/field_goals.csv (every field-goal attempt with its weather)."""
import glob, re
from pathlib import Path
import pandas as pd
SRC = Path(__file__).parent / "raw"            # pbp_YYYY.csv.gz from fetch.py
d = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(str(SRC / "pbp_*.csv.gz")))])
fg = d[d.field_goal_attempt == 1].copy()
w = fg.weather.fillna("")
fg["wind"] = fg.wind.fillna(pd.to_numeric(w.str.extract(r"Wind:\s*\w*\s*(\d+)\s*mph", flags=re.I)[0], errors="coerce"))
fg["temp"] = fg.temp.fillna(pd.to_numeric(w.str.extract(r"Temp:\s*(-?\d+)", flags=re.I)[0], errors="coerce"))
indoor = fg.roof.isin(["dome", "closed"])
fg.loc[indoor, "wind"] = 0; fg.loc[indoor, "temp"] = fg.loc[indoor, "temp"].fillna(70)
fg["precip"] = w.str.contains("rain|snow|shower|sleet|drizzle", case=False).astype(int)
fg["snow"] = w.str.contains("snow", case=False).astype(int)
fg["made"] = (fg.field_goal_result == "made").astype(int)
fg["altitude"] = fg.game_stadium.fillna(fg.stadium).str.contains("Mile High|Empower|Sports Authority|Broncos Stadium", case=False).astype(int)
keep = ["game_id", "season", "week", "game_date", "home_team", "posteam", "kicker_player_name", "kick_distance", "made", "roof",
        "surface", "temp", "wind", "precip", "snow", "altitude", "game_seconds_remaining", "score_differential", "stadium"]
fg[keep].to_csv(Path(__file__).parent / "data" / "field_goals.csv", index=False)
print(len(fg), "attempts;", fg.wind.isna().sum(), "without wind")
