# sbet

[![CI](https://github.com/albertdong120/sbet/actions/workflows/ci.yml/badge.svg)](https://github.com/albertdong120/sbet/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)

A machine learning model and web app that predicts UFC fights. Pick two
fighters and it gives you a win probability, how the fight is likely to end,
how long it should last, and which stats drove the prediction.

**For now it only predicts UFC fights.** Other sports may come later.

## Quick start

You need Node 20+ and Python 3.11+.

```bash
git clone https://github.com/albertdong120/sbet.git
cd sbet
npm run dev
```

The first run installs everything. Then open:

| | |
|---|---|
| Web app | http://localhost:3717 |
| API docs | http://localhost:8717/docs |

The trained models are included, so there is nothing to download or train, and
no API keys are needed. Set `WEB_PORT` or `API_PORT` to use other ports.

## What it predicts

- **Winner:** a calibrated win probability for each fighter, with the features
  that pushed it each way (SHAP values).
- **Method:** knockout, submission or decision, for either fighter.
- **Duration:** how long the fight is likely to last.

You can change the weight class and choose three or five rounds. The roster is
the 1,278 fighters active in the last four years, with fights through 2026-12-12.

## How good is it?

Tested on 4,936 past fights with real betting odds, always predicting fights the
model had not been trained on:

| | accuracy | log loss | calibration error |
|---|---|---|---|
| Betting market | **66.0%** | **0.6090** | 0.0176 |
| sbet v2.6 (never sees odds) | 61.9% | 0.6468 | **0.0132** |

Lower is better for the last two columns.

**It does not beat the betting market, and betting on its picks lost money.**
Backing every pick it rated as good value returned −5.25%. What it does well is
calibration: when it says 65%, that fighter wins about 65% of the time. It knows
nothing about injuries, training camps or late news.

[docs/CHANGELOG.md](docs/CHANGELOG.md) has the full tables, including the
approaches that failed.

## How it works

- XGBoost and logistic regression, blended and then calibrated. It uses 55
  features chosen from 136 candidates.
- The main inputs are Elo ratings (overall, striking and grappling), age and
  size, and recency-weighted stats adjusted for the quality of the opposition.
- Every feature uses only earlier fights, so no future results leak into training.
- Swapping the two fighters gives the mirrored answer: P(A) + P(B) = 1.

## Project layout

```
api/        FastAPI service, trained models and evaluation reports
pipeline/   data processing, features, training and backtests
web/        Next.js front end
docs/       methodology, experiments and version history
scripts/    the one-command dev launcher
```

| Doc | What's in it |
|---|---|
| [SPEC.md](docs/SPEC.md) | Full methodology and every experiment |
| [CHANGELOG.md](docs/CHANGELOG.md) | Detailed results and version history |
| [FEATURE_AUDIT.md](docs/FEATURE_AUDIT.md) | Whether each feature is weighted correctly |
| [AGE_AUDIT.md](docs/AGE_AUDIT.md) | How the model handles age |
| [METHOD_CORRECTION.md](docs/METHOD_CORRECTION.md) | A fix that looked good and failed testing |
| [MODEL_COMPARE.md](docs/MODEL_COMPARE.md) | The winner, method and duration models compared |

## API

| Endpoint | Returns |
|---|---|
| `GET /api/ufc/fighters` | The roster; filter with `q` and `division` |
| `POST /api/ufc/predict` | Win probability, SHAP values, method and duration |
| `GET /api/ufc/model` | Metrics, settings and feature list |
| `GET /api/ufc/market` | Comparison with the betting market |
| `GET /api/analyses` | Your saved predictions |

The rest are listed at `/docs` while the app is running. Predictions are saved to
a SQLite file on your own machine. The API has no login, so keep it local; see
[SECURITY.md](SECURITY.md).

## Retraining

**You can't retrain from this repo alone.** The base fight archive isn't included
because I can't confirm it may be redistributed. You would need your own
`event.csv`, `fight.csv`, `round.csv`, `fighter.csv` and `fighter_bonus.csv` in
`data/raw/`, in the format that `pipeline/parse.py` reads. The other inputs are
downloaded automatically.

With those in place, and after running `npm run setup` once:

```bash
api/.venv/bin/pip install -r pipeline/requirements-train.txt
api/.venv/bin/python pipeline/refresh.py
```

This takes about 11 minutes on a 10-core Mac. It puts the previous models back if
the new ones score worse on the same fights. Add each new event's bonuses to
`pipeline/bonus_awards.csv` first.

## Tests

```bash
api/.venv/bin/pip install -r api/requirements-dev.txt
api/.venv/bin/python -m pytest api/tests
```

## Data credits

- [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats)
  (GPL-3.0): fight statistics
- [shortlikeafox/ultimate_ufc_dataset](https://github.com/shortlikeafox/ultimate_ufc_dataset)
  (Apache-2.0): historical odds, used only to score the model

The underlying statistics come from [ufcstats.com](http://ufcstats.com).

## Disclaimer

This is a hobby and research project. It is not betting or financial advice. It
is not affiliated with or endorsed by the UFC.

## License

Copyright (C) 2026 albertdong120. Licensed under the
[GNU Affero General Public License v3.0](LICENSE): you can use and change it, but
if you distribute it or run it as a public service, you must share your source
under the same license.
