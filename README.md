# FIFA World Cup 2026 Predictor

Prediction app for the 2026 FIFA World Cup with a **FastAPI** backend and **Next.js** frontend.

## Features

- **Match predictions** — ensemble of 5 models: XGBoost, LightGBM, Poisson, Dixon–Coles, Bayesian
- **Live score-adjusted predictions** — auto-updates during matches every 30s
- **Past predictions with live results** — finished matches fetched from the football API are matched to predictions and shown with ✓/✗ accuracy indicators
- **Group standings** from worldcup26.ir live API
- **Tournament simulation** (monte carlo)
- **FIFA rankings**
- **Weather forecasts** for host cities
- **Bulk prediction mode**
- **Accuracy badges** — O/U and Score‑outcome correctness displayed per session

## Run it

### Backend

```bash
source venv/bin/activate
uvicorn api.main:app --reload
```

The first request takes ~60s while the model ensemble loads and fits.

### Frontend

```bash
cd frontend
npm run dev
```

Open `http://localhost:3000`. The frontend talks to `http://localhost:8000` by default. Set `NEXT_PUBLIC_API_URL` if your API runs elsewhere.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `FOOTBALL_API_KEY` | `ft_cmarket_…` | API key for [kickoffapi.com](https://kickoffapi.com) (sent as `x-api-key` header) |
| `FOOTBALL_API_BASE` | `https://api.kickoffapi.com` | Football API base URL |
| `WC_LEAGUE_ID` | `1` | League ID for World Cup fixtures |
| `WC_SEASON` | `2026` | Season year |
| `OPENWEATHER_API_KEY` | *(none)* | API key for openweathermap.org (weather forecasts) |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend URL for the frontend |

## How Past Predictions Work

1. The frontend calls `/remaining` and `/recent-matches` + `/today-fixtures` + `/livescores`
2. The `/remaining` endpoint checks each prediction against the **live football API** — if the match is finished, a `completed` field with the actual score is attached (handles team‑name aliases like *Côte d'Ivoire* → *Ivory Coast*)
3. The frontend merges both sources, deduplicates, and displays accuracy badges

## Data

- `data/teams.json` — World Cup 2026 team info (names, flags, groups)
- `data/matches_1930_2022.csv` — historical match results
- `data/fifa_ranking_2022-10-06.csv` / `fifa_ranking_2026-06-08.csv`
- `data/players.csv`
- `data/wc2026_results.json` — scraped results (fallback; live API is preferred)
- `data/predictions_2026.json` — cached predictions from an earlier model run

## Structure

```
api/          FastAPI app (endpoints, live predictions, football API proxy)
core/         Prediction logic (ensemble models, predictor, simulation, elo)
frontend/     Next.js 15 UI (dashboard, matches, predictor, analysis, simulator)
scripts/      Helper / data‑ingestion scripts
data/         Datasets and cached predictions
```

## Tech Stack

- **Backend:** FastAPI, XGBoost, LightGBM, scikit-learn, statsmodels
- **Frontend:** Next.js 15, Tailwind CSS, TypeScript
- **APIs:** kickoffapi.com (fixtures + live scores), worldcup26.ir (standings), Open-Meteo (weather)
