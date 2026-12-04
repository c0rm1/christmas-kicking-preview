"""Rebuild everything: python run.py   (data/field_goals.csv from prepare.py; data/climate_*.json.gz from fetch.py).
Writes results.json, figures/, and the preview app's API file + page in app/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from preview.model import FEATURES, Logit, design, scenario
from preview.weather import GAMES, climatology

ROOT = Path(__file__).parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
APP = ROOT / "app"; APP.mkdir(exist_ok=True)
NAVY, PANEL, ORANGE, BLUE, GREY, INK, GREEN = "#0c1522", "#10223a", "#ff5a1f", "#5aa9ff", "#9aa8bd", "#e8edf5", "#3ecf8e"
plt.rcParams.update({"font.family": "DejaVu Sans"})
DISTS = [30, 40, 45, 50, 55]


def main():
    fg = pd.read_csv(ROOT / "data" / "field_goals.csv")
    X = design(fg); y = fg.made
    tr, te = fg.season <= 2023, fg.season >= 2024
    full = Logit().fit(X[tr], y[tr])
    dist_only = Logit().fit(X.loc[tr, ["dist", "dist2"]], y[tr])
    p_full, p_dist = full.predict(X[te]), dist_only.predict(X.loc[te, ["dist", "dist2"]])
    res = {"attempts": len(fg), "train": int(tr.sum()), "test": int(te.sum()), "make_rate": float(y.mean()),
           "coefficients": {k: {"coef": round(float(full.coef[k]), 4), "se": round(float(full.se[k]), 4), "z": round(float(full.coef[k] / full.se[k]), 2)}
                            for k in full.coef.index},
           "test_metrics": {name: {"log_loss": float(log_loss(y[te], p)), "brier": float(brier_score_loss(y[te], p)), "auc": float(roc_auc_score(y[te], p))}
                            for name, p in (("distance only", p_dist), ("distance + weather", p_full))}}
    # the cold, windy tail: how much worse are 50+ yarders in 15+ mph wind?
    long = fg.kick_distance >= 50; windy = fg.wind >= 15
    res["observed"] = {"50+ yd, wind < 10": float(fg[long & (fg.wind < 10)].made.mean()), "50+ yd, wind 15+": float(fg[long & windy].made.mean()),
                       "n_50_windy": int((long & windy).sum()), "below 32°F": float(fg[fg.temp < 32].made.mean()), "n_freezing": int((fg.temp < 32).sum())}

    # refit on all seasons for the preview
    model = Logit().fit(X, y)
    games = []
    for g in GAMES:
        c = climatology(g["climate"], g["day"], g["hour"])
        typical = {"temp": float(c.temp_f.median()), "wind": float(c.wind_mph.median()), "precip": float(c.precip.mean())}
        rough = {"temp": float(c.temp_f.quantile(.1)), "wind": float(c.wind_mph.quantile(.9))}
        row = {"game": g["game"], "venue": g["venue"], "climate_hours": int(len(c)),
               "typical": typical, "rough_day_10pct": rough,
               "p_make": {}}
        for label, w in (("dome", dict(temp=70, wind=0, outdoors=0)), ("typical", dict(temp=typical["temp"], wind=typical["wind"])),
                         ("rough", dict(temp=rough["temp"], wind=rough["wind"]))):
            row["p_make"][label] = {str(dd): round(float(scenario(model, dd, altitude=g["altitude"], **w)[0]), 3) for dd in DISTS}
        # the range where a coach should still kick (P ≥ 60%)
        rng = np.arange(25, 66)
        for label, w in (("typical", dict(temp=typical["temp"], wind=typical["wind"])), ("rough", dict(temp=rough["temp"], wind=rough["wind"]))):
            p = scenario(model, rng, altitude=g["altitude"], **w)
            row[f"range_60pct_{label}"] = int(rng[p >= .6].max()) if (p >= .6).any() else None
        games.append(row)
    res["preview"] = games
    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (APP / "preview.json").write_text(json.dumps({"generated_from": "climatology (re-run with --live on the day)", "games": games}, indent=2))
    page(games)
    figures(model, games, fg)
    print(json.dumps({k: res[k] for k in ("coefficients", "test_metrics", "observed")}, indent=1))
    for g in games:
        print(g["game"], g["typical"], g["rough_day_10pct"], g["p_make"]["typical"], g["range_60pct_typical"], g["range_60pct_rough"])


def figures(model, games, fg):
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=NAVY); ax.set_facecolor(NAVY)
    d = np.arange(20, 66)
    ax.plot(d, scenario(model, d, temp=70, wind=0, outdoors=0), color=GREY, lw=2, label="Dome")
    sf = next(g for g in games if "Bears" in g["game"]); dn = next(g for g in games if "Broncos" in g["game"])
    ax.plot(d, scenario(model, d, temp=sf["typical"]["temp"], wind=sf["typical"]["wind"]), color=BLUE, lw=2.5,
            label=f"Soldier Field, typical Christmas ({sf['typical']['temp']:.0f}°F, {sf['typical']['wind']:.0f} mph)")
    ax.plot(d, scenario(model, d, temp=sf["rough_day_10pct"]["temp"], wind=sf["rough_day_10pct"]["wind"]), color=ORANGE, lw=2.5,
            label=f"Soldier Field, rough day ({sf['rough_day_10pct']['temp']:.0f}°F, {sf['rough_day_10pct']['wind']:.0f} mph)")
    ax.plot(d, scenario(model, d, temp=dn["typical"]["temp"], wind=dn["typical"]["wind"], altitude=1), color=GREEN, lw=2, ls="--",
            label="Denver (altitude), typical Christmas")
    b = fg.groupby((fg.kick_distance // 5) * 5).made.agg(["mean", "size"])
    b = b[b["size"] >= 50]
    ax.scatter(b.index + 2.5, b["mean"], color=INK, s=20, zorder=5, label="All kicks 2016-25 (5-yd bins)")
    ax.axhline(.6, color=GREY, lw=.8, ls=":")
    ax.set_xlabel("Kick distance (yards)", color=GREY); ax.set_ylabel("P(make)", color=GREY); ax.set_ylim(0, 1.02)
    ax.tick_params(colors=GREY); [s.set_color(GREY) for s in ax.spines.values()]
    ax.legend(facecolor=PANEL, edgecolor=GREY, labelcolor=INK, fontsize=9, loc="lower left")
    ax.set_title("Will Soldier Field's wind decide Christmas? Field-goal odds by distance and weather", color=INK, loc="left", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "fg_curves.png", dpi=150, facecolor=NAVY); plt.close(fig)


def page(games):
    rows = "".join(f"<tr><td>{g['game']}</td><td>{g['venue']}</td><td>{g['typical']['temp']:.0f}°F, {g['typical']['wind']:.0f} mph</td>"
                   f"<td>{g['p_make']['typical']['50']:.0%}</td><td>{g['range_60pct_typical']} yd</td><td>{g['range_60pct_rough']} yd</td></tr>" for g in games)
    (APP / "index.html").write_text(f"""<!doctype html><meta charset=utf-8><title>Christmas kicking preview</title>
<style>body{{font-family:system-ui;background:#0c1522;color:#e8edf5;max-width:860px;margin:40px auto;padding:0 16px}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;border-bottom:1px solid #263a55;text-align:left}}th{{color:#9aa8bd}}</style>
<h1>Christmas kicking preview</h1><p>Make probability from a weather-aware logistic model (nflverse 2016-25). Weather is Christmas climatology until the live forecast is pulled on the day.</p>
<table><tr><th>Game</th><th>Venue</th><th>Typical weather</th><th>P(make) from 50</th><th>60% range</th><th>60% range, rough day</th></tr>{rows}</table>
<p><small>Data: nflverse, Open-Meteo. Served from preview.json (the API).</small></p>""")


if __name__ == "__main__":
    main()
