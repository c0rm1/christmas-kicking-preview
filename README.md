# Will Soldier Field's wind decide Christmas?

**What a special-teams coach would do with this:**
- Get a make probability for every kick distance at each Christmas venue, under the weather they're likely to see.
- See the distance where kicking stops being better than 60/40. That answers the fourth-down "do we try it from here?" question before the game.

This is a small weather-aware **preview app**: a model service, a weather service, and a JSON "API" with a page on top.

## Data

- [nflverse play-by-play](https://github.com/nflverse/nflverse-data/releases): every field-goal attempt from 2016 to 2025, **10,731 kicks**.
  - Each kick has its in-game temperature and wind, parsed from the weather text where the columns are blank.
  - Domes and closed roofs are set to 0 mph wind and 70°F.
- [Open-Meteo](https://open-meteo.com) historical archive: hourly temperature, 10 m wind and precipitation for Philadelphia, Chicago and Denver, 2000–2025. The Christmas climatology is every hour within ±3 days of the date and ±1 hour of kickoff.
- **This year's games:**
  - Texans at Eagles, 24 December
  - Packers at Bears and Bills at Broncos, 25 December

## Method

- **The model:** logistic regression fitted by **Newton's method (IRLS)** by hand, with standard errors from the inverse Hessian (`preview/model.py`). Features:
  - distance and distance²;
  - wind, and wind × distance;
  - cold (degrees below 50°F);
  - rain or snow;
  - altitude (Denver);
  - outdoors.
- **Validation:** train on 2016–23 and test on 2024–25, against a distance-only model.
- **The services:**
  - `preview/weather.py` gives climatology now, and calls the live Open-Meteo forecast once the game is inside its 16-day window.
  - `run.py` writes `app/preview.json`, the API, and `app/index.html`, the page. Static files work on any CDN.

## Results (`python run.py`)

![Field-goal curves](figures/fg_curves.png)

**What actually moves the odds (z = coefficient / SE):**

| Feature | z |
| --- | ---: |
| Distance | −18.2 |
| Distance² | +3.4 |
| Wind (per 10 mph) | **−2.7** |
| Rain or snow | **−2.2** |
| Cold | 0.0 |
| Altitude | −0.4 |
| Wind × distance | 0.1 |

- **Wind and rain matter. Cold, on its own, doesn't.** Kickers made 86% below freezing (492 kicks), close to the 85% overall.
- **Altitude isn't significant here.** Denver's thin air helps the ball fly, but kickers and coaches already pick their spots there.
- **Weather adds a little on 2024–25 kicks:**

  | | Distance only | Distance + weather |
  | --- | ---: | ---: |
  | Log-loss | 0.371 | 0.369 |
  | AUC | 0.755 | 0.759 |

  Most of what decides a kick is still distance and the kicker.
- **Observed: 50+ yarders** went in 68% of the time in wind under 10 mph and 65% in 15+ mph (119 kicks).

**The Christmas preview (climatology; re-run on the day for the forecast):**

| Game | Typical weather at kickoff | P(make) from 50 | 60% range, typical | 60% range, rough day (10% coldest / windiest) |
| --- | --- | ---: | ---: | ---: |
| Texans at Eagles, 24 Dec | 36°F, 7 mph | 70% | 55 yd | 53 yd |
| **Packers at Bears, 25 Dec** | **35°F, 10 mph** | **68%** | **54 yd** | **51 yd (18°F, 18 mph)** |
| Bills at Broncos, 25 Dec | 29°F, 4 mph | 69% | 55 yd | 53 yd |
| (any dome) | 70°F, calm | 75% | | |

**So yes, a little:** on a typical Christmas, Soldier Field costs a 50-yarder about **7 percentage points** against a dome. On a rough day it costs 11, and it takes 3 yards off the range where kicking is better than 60/40.

## Limitations

- Open-Meteo wind is at 10 m over the city, not swirling inside a horseshoe stadium; Soldier Field's real wind on the field is worse than the airport number. That's why the "rough day" scenario matters.
- No kicker identity: a hierarchical model (kicker effects) would separate the kicker from the weather.
- Christmas climatology is not a forecast. On the 24th, run `python -c "from preview.weather import forecast; print(forecast(41.862, -87.617, '2026-12-25'))"` and feed it in.

## Rebuild

```
pip install -r requirements.txt
python fetch.py && python prepare.py && python run.py && pytest
```
