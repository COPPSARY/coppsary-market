import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from core.predictor import WorldCupPredictor
from core.simulation import REMAINING_FIXTURES
from core.evaluation import rank_predictions
from core.data import build_team_form, build_head_to_head, compute_home_advantage, load_fifa_rankings
from core.elo import DynamicElo

class TTLCache:
    def __init__(self, ttl=300):
        self._data = {}
        self._ttl = ttl

    def get(self, key):
        entry = self._data.get(key)
        if entry and time.time() - entry["t"] < self._ttl:
            return entry["v"]
        return None

    def set(self, key, value):
        self._data[key] = {"v": value, "t": time.time()}

    def invalidate(self, key):
        self._data.pop(key, None)

    def clear_all(self):
        self._data.clear()


result_cache = TTLCache(ttl=300)

app = FastAPI(title="cMarket API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = None
MODEL_CACHE_PATH = Path(__file__).parent / "model_cache.joblib"
DATA_DIR = Path(__file__).parent.parent / "data"

def get_predictor():
    global predictor
    if predictor is not None:
        return predictor
    try:
        import joblib
        if MODEL_CACHE_PATH.exists():
            predictor = joblib.load(MODEL_CACHE_PATH)
            return predictor
    except Exception:
        pass
    predictor = WorldCupPredictor()
    predictor.load_and_fit()
    try:
        import joblib
        joblib.dump(predictor, MODEL_CACHE_PATH)
    except Exception:
        pass
    return predictor


@app.on_event("startup")
async def warm_model():
    import threading
    threading.Thread(target=get_predictor, daemon=True).start()


def get_elo_rankings(top_n=50):
    path = DATA_DIR / "fifa_ranking_2026-06-08.csv"
    fifa = load_fifa_rankings(path)
    elo = DynamicElo()
    elo.seed_from_fifa(fifa)
    return elo.get_rankings(top_n)


class MatchPredictionRequest(BaseModel):
    home: str
    away: str


class BulkPredictionRequest(BaseModel):
    matches: list[MatchPredictionRequest]


class PredictionResponse(BaseModel):
    match: str
    homeWin: float
    draw: float
    awayWin: float
    expectedGoalsHome: float
    expectedGoalsAway: float
    mostLikelyScore: str
    over05: float
    over15: float
    over25: float
    over35: float
    over45: float
    under15: float
    under25: float
    under35: float
    under45: float
    bttsYes: float
    bttsNo: float
    cleanSheetHome: float
    cleanSheetAway: float
    confidence: int
    topScores: list = []
    modelDetails: dict = {}


@app.get("/")
def root():
    return {
        "name": "FIFA World Cup Prediction Engine",
        "version": "3.0.0",
        "endpoints": {
            "GET /predict/{home}/{away}": "Predict a single match",
            "POST /predict/bulk": "Predict multiple matches",
            "GET /rankings": "Get team Elo rankings",
            "GET /rankings/fifa": "Get official FIFA rankings with all fields",
            "GET /remaining": "Get remaining 2026 WC fixture predictions",
            "GET /analyze/{home}/{away}": "Get detailed prediction analysis",
            "GET /simulate": "Run tournament simulation",
            "GET /models": "Get model information",
            "GET /explain/{home}/{away}": "Get explainable AI prediction breakdown",
            "GET /health": "Health check",
            "GET /weather/{city}": "Get weather forecast and rain prediction",
            "GET /livescores": "Get live match scores from football API",
            "GET /today-fixtures": "Get today's scheduled fixtures",
            "GET /recent-matches": "Get recent completed matches",
            "GET /football/standings": "Get league standings",
            "GET /football/status": "Check football API connection status",
        },
    }


@app.get("/health")
def health():
    thresh = predictor.ou_thresholds if predictor else {}
    return {"status": "ok", "models_loaded": predictor is not None, "ou_thresholds": thresh}


CITY_COORDS = {
    "london": (51.5, -0.1), "paris": (48.9, 2.3), "berlin": (52.5, 13.4),
    "madrid": (40.4, -3.7), "rome": (41.9, 12.5), "lisbon": (38.7, -9.1),
    "amsterdam": (52.4, 4.9), "brussels": (50.9, 4.5), "vienna": (48.2, 16.4),
    "zurich": (47.4, 8.5), "stockholm": (59.3, 18.1), "oslo": (59.9, 10.8),
    "copenhagen": (55.7, 12.6), "helsinki": (60.2, 25.0), "dublin": (53.3, -6.3),
    "warsaw": (52.2, 21.0), "prague": (50.1, 14.4), "budapest": (47.5, 19.0),
    "athens": (38.0, 23.7), "moscow": (55.8, 37.6), "istanbul": (41.0, 28.9),
    "dubai": (25.2, 55.3), "tokyo": (35.7, 139.7), "seoul": (37.6, 127.0),
    "beijing": (39.9, 116.4), "shanghai": (31.2, 121.5), "hong kong": (22.3, 114.2),
    "bangkok": (13.8, 100.5), "singapore": (1.35, 103.8), "mumbai": (19.1, 72.9),
    "delhi": (28.6, 77.2), "sydney": (-33.9, 151.2), "melbourne": (-37.8, 145.0),
    "auckland": (-36.8, 174.8), "new york": (40.7, -74.0), "los angeles": (34.1, -118.2),
    "chicago": (41.9, -87.6), "toronto": (43.7, -79.4), "vancouver": (49.3, -123.1),
    "san francisco": (37.8, -122.4), "miami": (25.8, -80.2), "cairo": (30.0, 31.2),
    "cape town": (-33.9, 18.4), "nairobi": (-1.3, 36.8), "lagos": (6.5, 3.4),
    "jakarta": (-6.2, 106.8), "manila": (14.6, 121.0), "kuala lumpur": (3.1, 101.7),
    "riyadh": (24.7, 46.7), "doha": (25.3, 51.5), "munich": (48.1, 11.6),
    "hamburg": (53.6, 10.0), "barcelona": (41.4, 2.2), "milan": (45.5, 9.2),
    "naples": (40.8, 14.2), "porto": (41.2, -8.6), "edinburgh": (56.0, -3.2),
    "manchester": (53.5, -2.2), "birmingham": (52.5, -1.9), "glasgow": (55.9, -4.3),
    "sao paulo": (-23.6, -46.6),
}

OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", "")
OWM_BASE = "https://api.openweathermap.org/data/2.5"
OWM_UNITS = "metric"

WMO_CODES = {
    0: "Clear", 1: "Mainly Clear", 2: "Partly Cloudy", 3: "Overcast",
    45: "Foggy", 48: "Depositing Rime Fog", 51: "Light Drizzle", 53: "Moderate Drizzle",
    55: "Dense Drizzle", 56: "Light Freezing Drizzle", 57: "Dense Freezing Drizzle",
    61: "Slight Rain", 63: "Moderate Rain", 65: "Heavy Rain",
    66: "Light Freezing Rain", 67: "Heavy Freezing Rain",
    71: "Slight Snow", 73: "Moderate Snow", 75: "Heavy Snow",
    77: "Snow Grains", 80: "Slight Rain Showers", 81: "Moderate Rain Showers",
    82: "Violent Rain Showers", 85: "Slight Snow Showers", 86: "Heavy Snow Showers",
    95: "Thunderstorm", 96: "Thunderstorm with Slight Hail", 99: "Thunderstorm with Heavy Hail",
}

OWM_CONDITIONS = {
    (200, 232): "Thunderstorm", (300, 321): "Drizzle", (500, 531): "Rain",
    (600, 622): "Snow", (701, 781): "Mist", (800, 800): "Clear",
    (801, 802): "Partly Cloudy", (803, 804): "Overcast",
}

def owm_condition(code: int) -> str:
    for (lo, hi), label in OWM_CONDITIONS.items():
        if lo <= code <= hi:
            return label
    return "Unknown"

@app.get("/weather/{city}")
def weather_forecast(city: str):
    cache_key = f"weather:{city.lower().strip()}"
    cached = result_cache.get(cache_key)
    if cached:
        return cached

    q = urllib.parse.quote(city.strip())
    try:
        with urllib.request.urlopen(f"{OWM_BASE}/weather?q={q}&appid={OPENWEATHER_API_KEY}&units={OWM_UNITS}", timeout=8) as r:
            cur = json.loads(r.read().decode())
        with urllib.request.urlopen(f"{OWM_BASE}/forecast?q={q}&appid={OPENWEATHER_API_KEY}&units={OWM_UNITS}", timeout=8) as r:
            f5 = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise HTTPException(status_code=404, detail=f"City '{city}' not found")
        raise HTTPException(status_code=502, detail=f"Weather API error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Weather API error: {str(e)}")

    resolved_name = cur.get("name", city.strip())
    cond_code = (cur.get("weather") or [{}])[0].get("id", 800)

    today = {
        "temp": cur.get("main", {}).get("temp"),
        "feels_like": cur.get("main", {}).get("feels_like"),
        "humidity": cur.get("main", {}).get("humidity"),
        "wind_speed": cur.get("wind", {}).get("speed"),
        "condition": owm_condition(cond_code),
    }

    from collections import defaultdict
    days = defaultdict(lambda: {"temps": [], "precip_probs": [], "precip_sums": [], "codes": []})
    for entry in f5.get("list", []):
        date = entry["dt_txt"][:10]
        days[date]["temps"].append(entry["main"]["temp"])
        days[date]["precip_probs"].append(entry.get("pop", 0) * 100)
        days[date]["precip_sums"].append((entry.get("rain") or {}).get("3h", 0))
        days[date]["codes"].append((entry.get("weather") or [{}])[0].get("id", 800))

    today_date = list(days.keys())[0] if days else None
    rain_prob_today = max(days[today_date]["precip_probs"]) if today_date and today_date in days else 0
    temp_high = max(days[today_date]["temps"]) if today_date and today_date in days else today["temp"]
    temp_low = min(days[today_date]["temps"]) if today_date and today_date in days else today["temp"]

    will_rain = rain_prob_today >= 50
    severity = "high" if rain_prob_today >= 70 else "medium" if rain_prob_today >= 40 else "low"

    forecast_days = []
    for i, (date, d) in enumerate(sorted(days.items())):
        if i >= 3: break
        forecast_days.append({
            "date": date,
            "temp_max": max(d["temps"]),
            "temp_min": min(d["temps"]),
            "precip_prob": max(d["precip_probs"]),
            "precip_sum": sum(d["precip_sums"]),
            "condition": owm_condition(max(set(d["codes"]), key=d["codes"].count)),
        })

    resp = {
        "city": resolved_name,
        "current": today,
        "prediction": {
            "will_it_rain_today": will_rain,
            "rain_probability": rain_prob_today,
            "severity": severity,
            "temp_high": temp_high,
            "temp_low": temp_low,
        },
        "forecast": forecast_days,
    }
    result_cache.set(cache_key, resp)
    return resp


@app.get("/predict/live/{home}/{away}")
def predict_live(home: str, away: str, home_score: int = Query(0), away_score: int = Query(0), minute: int = Query(90)):
    cache_key = f"live:{home.lower()}:{away.lower()}:{home_score}:{away_score}:{minute}"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    p = get_predictor()
    try:
        prematch = p.predict_match(home, away)
        from scipy.stats import poisson
        rem = max(min((90 - minute) / 90, 1), 0)
        lam_h = prematch["expectedGoalsHome"] * rem
        lam_a = prematch["expectedGoalsAway"] * rem
        max_rem_goals = 6
        home_win = 0.0
        draw = 0.0
        away_win = 0.0
        for i in range(max_rem_goals + 1):
            ph = poisson.pmf(i, lam_h)
            for j in range(max_rem_goals + 1):
                pa = poisson.pmf(j, lam_a)
                prob = ph * pa
                final_h = home_score + i
                final_a = away_score + j
                if final_h > final_a:
                    home_win += prob
                elif final_h == final_a:
                    draw += prob
                else:
                    away_win += prob
        total = home_win + draw + away_win
        if total > 0:
            home_win /= total
            draw /= total
            away_win /= total
        resp = {
            "match": f"{home} vs {away}",
            "homeWin": round(home_win, 4),
            "draw": round(draw, 4),
            "awayWin": round(away_win, 4),
            "expectedGoalsHome": round(lam_h, 2),
            "expectedGoalsAway": round(lam_a, 2),
            "score": f"{home_score}-{away_score}",
            "minute": minute,
            "confidence": min(int(prematch.get("confidence", 50) * (1 - rem * 0.3)), 95),
        }
        top_scores = sorted(prematch.get("scoreProbs", {}).items(), key=lambda x: -x[1])[:5]
        resp["topScores"] = [{"score": s, "probability": round(p, 4)} for s, p in top_scores]
        result_cache.set(cache_key, resp)
        return resp
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predict/{home}/{away}")
def predict_match(home: str, away: str):
    cache_key = f"predict:{home.lower()}:{away.lower()}"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    p = get_predictor()
    try:
        result = p.predict_match(home, away)
        top_scores = sorted(result.get("scoreProbs", {}).items(), key=lambda x: -x[1])[:5]
        resp = {
            "match": f"{home} vs {away}",
            "homeWin": result["homeWin"],
            "draw": result["draw"],
            "awayWin": result["awayWin"],
            "expectedGoalsHome": result["expectedGoalsHome"],
            "expectedGoalsAway": result["expectedGoalsAway"],
            "mostLikelyScore": result["mostLikelyScore"],
            "topScores": [{"score": s, "probability": round(p, 4)} for s, p in top_scores],
            "over05": result.get("over05"),
            "over15": result.get("over15"),
            "over25": result.get("over25"),
            "over35": result.get("over35"),
            "over45": result.get("over45"),
            "under15": result.get("under15"),
            "under25": result.get("under25"),
            "under35": result.get("under35"),
            "under45": result.get("under45"),
            "bttsYes": result.get("bttsYes"),
            "bttsNo": result.get("bttsNo"),
            "cleanSheetHome": result.get("cleanSheetHome"),
            "cleanSheetAway": result.get("cleanSheetAway"),
            "confidence": result.get("confidence", 50),
        }
        result_cache.set(cache_key, resp)
        return resp
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/bulk")
def predict_bulk(req: BulkPredictionRequest):
    p = get_predictor()
    results = {}
    for m in req.matches:
        try:
            result = p.predict_match(m.home, m.away)
            top_scores = sorted(result.get("scoreProbs", {}).items(), key=lambda x: -x[1])[:5]
            results[f"{m.home} vs {m.away}"] = {
                "match": f"{m.home} vs {m.away}",
                "homeWin": result["homeWin"],
                "draw": result["draw"],
                "awayWin": result["awayWin"],
                "expectedGoalsHome": result["expectedGoalsHome"],
                "expectedGoalsAway": result["expectedGoalsAway"],
                "mostLikelyScore": result["mostLikelyScore"],
                "topScores": [{"score": s, "probability": round(p, 4)} for s, p in top_scores],
                "confidence": result.get("confidence", 50),
            }
        except Exception as e:
            results[f"{m.home} vs {m.away}"] = {"error": str(e)}
    return {"predictions": results, "count": len(results)}


@app.get("/rankings")
def rankings(top_n: int = Query(50, ge=1, le=200)):
    cache_key = f"rankings:{top_n}"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    rankings_df = get_elo_rankings(top_n)
    resp = {"rankings": rankings_df.to_dict("records")}
    result_cache.set(cache_key, resp)
    return resp


@app.get("/rankings/fifa")
def fifa_rankings():
    cache_key = "fifa_rankings"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    path = DATA_DIR / "fifa_ranking_2026-06-08.csv"
    df = pd.read_csv(path)
    resp = {"rankings": df.to_dict("records")}
    result_cache.set(cache_key, resp)
    return resp


@app.get("/champion-probabilities")
def champion_probabilities():
    cache_key = "champ_probs"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    rankings_df = get_elo_rankings(32)
    total = rankings_df["elo"].sum()
    rankings_df["champion_pct"] = (rankings_df["elo"] / total * 100).round(1)
    rankings_df = rankings_df.sort_values("champion_pct", ascending=False).head(10)
    resp = {"teams": rankings_df[["team", "champion_pct"]].to_dict("records")}
    result_cache.set(cache_key, resp)
    return resp


@app.post("/admin/cache/clear")
def clear_cache():
    result_cache.clear_all()
    return {"status": "ok", "message": "All caches cleared"}


@app.get("/remaining")
def remaining_predictions():
    cached = result_cache.get("remaining")
    if cached:
        return cached
    p = get_predictor()
    predictions = p.predict_remaining_group_stage()

    saved = {}
    saved_path = DATA_DIR / "predictions_2026.json"
    if saved_path.exists():
        try:
            saved = json.loads(saved_path.read_text())
        except Exception:
            saved = {}

    completed_api = _fetch_completed_from_api()

    def _find_completed(home: str, away: str):
        direct = completed_api.get(f"{home} vs {away}")
        if direct:
            return direct
        rev = completed_api.get(f"{away} vs {home}")
        if rev:
            return rev
        for key, nf in completed_api.items():
            if _match_team(nf["home"], home) and _match_team(nf["away"], away):
                return nf
            if _match_team(nf["home"], away) and _match_team(nf["away"], home):
                return nf
        return None

    def _build_prediction_entry(k: str, v: dict) -> dict:
        parts = k.split(" vs ")
        home_team = parts[0] if len(parts) == 2 else ""
        away_team = parts[1] if len(parts) == 2 else ""
        completed = _find_completed(home_team, away_team)
        entry = {
            "match": k,
            "homeWin": v["homeWin"],
            "draw": v["draw"],
            "awayWin": v["awayWin"],
            "expectedGoalsHome": v["expectedGoalsHome"],
            "expectedGoalsAway": v["expectedGoalsAway"],
            "mostLikelyScore": v["mostLikelyScore"],
            "over25": v.get("over25"),
            "over15": v.get("over15"),
            "over05": v.get("over05"),
            "under25": v.get("under25"),
            "bttsYes": v.get("bttsYes"),
            "bttsNo": v.get("bttsNo"),
            "cleanSheetHome": v.get("cleanSheetHome"),
            "cleanSheetAway": v.get("cleanSheetAway"),
            "group": v.get("group"),
            "confidence": v.get("confidence", 50),
        }
        if completed:
            entry["completed"] = {
                "home_score": completed["home_score"],
                "away_score": completed["away_score"],
                "home": completed["home"],
                "away": completed["away"],
                "date": completed["date"],
            }
        return entry

    def _build_saved_entry(k: str, v: dict) -> dict:
        parts = k.split(" vs ")
        home_team = parts[0] if len(parts) == 2 else ""
        away_team = parts[1] if len(parts) == 2 else ""
        completed = _find_completed(home_team, away_team)
        entry = dict(v)
        if completed:
            entry["completed"] = {
                "home_score": completed["home_score"],
                "away_score": completed["away_score"],
                "home": completed["home"],
                "away": completed["away"],
                "date": completed["date"],
            }
        return entry

    rank_analysis = rank_predictions(predictions)
    resp = {
        "predictions": {
            k: _build_prediction_entry(k, v)
            for k, v in predictions.items()
        },
        "savedPredictions": {
            k: _build_saved_entry(k, v)
            for k, v in saved.items()
        },
        "analysis": rank_analysis,
        "count": len(predictions),
    }
    result_cache.set("remaining", resp)
    return resp


@app.get("/analyze/{home}/{away}")
def analyze_match(home: str, away: str):
    cache_key = f"analyze:{home.lower()}:{away.lower()}"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    p = get_predictor()
    try:
        analysis = p.analyze_prediction(home, away)
        result_cache.set(cache_key, analysis)
        return analysis
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/simulate")
def simulate(n_sims: int = Query(5000, ge=100, le=100000)):
    cache_key = f"simulate:{n_sims}"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    p = get_predictor()
    try:
        champ_probs, standings = p.simulate_tournament(n_sims=n_sims)
        standings_dict = {
            g: {
                t: {"points": s["p"], "gd": s["gd"], "gf": s["gf"], "ga": s["ga"], "w": s["w"], "d": s["d"], "l": s["l"]}
                for t, s in teams.items()
            }
            for g, teams in standings.items()
        }
        resp = {
            "champion_probabilities": champ_probs.to_dict("records"),
            "standings": standings_dict,
            "n_simulations": n_sims,
        }
        result_cache.set(cache_key, resp)
        return resp
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/explain/{home}/{away}")
def explain_match(home: str, away: str):
    cache_key = f"explain:{home.lower()}:{away.lower()}"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    p = get_predictor()
    try:
        pred = p.predict_match(home, away)
        elo_h = p.elo.get_rating(home)
        elo_a = p.elo.get_rating(away)
        xgb_fi = []
        lgb_fi = []
        if p.xgb._fitted:
            xgb_fi = p.xgb.feature_importance()
        if p.lgb._fitted:
            lgb_fi = p.lgb.feature_importance()
        model_details = pred.get("modelDetails", {})
        contributions = {}
        for m_name, m_pred in model_details.items():
            if isinstance(m_pred, dict) and "homeWin" in m_pred:
                contributions[m_name] = {
                    "homeWin": m_pred["homeWin"],
                    "draw": m_pred["draw"],
                    "awayWin": m_pred["awayWin"],
                    "expectedGoalsHome": m_pred.get("expectedGoalsHome"),
                    "expectedGoalsAway": m_pred.get("expectedGoalsAway"),
                }
        home_form = build_team_form(p.full_df, home, 2027, 5)
        away_form = build_team_form(p.full_df, away, 2027, 5)
        h2h = build_head_to_head(p.full_df, home, away)
        squad_h = p.squad.get_squad_summary(home) if p.squad._loaded else {}
        squad_a = p.squad.get_squad_summary(away) if p.squad._loaded else {}
        squad_rank_h = None
        squad_rank_a = None
        if p.squad._loaded:
            all_sq = p.squad.get_all_rankings()
            for i, (t, s) in enumerate(all_sq, 1):
                if t == home: squad_rank_h = i
                if t == away: squad_rank_a = i

        resp = {
            "match": f"{home} vs {away}",
            "ensemble": {
                "homeWin": pred["homeWin"],
                "draw": pred["draw"],
                "awayWin": pred["awayWin"],
                "expectedGoalsHome": pred["expectedGoalsHome"],
                "expectedGoalsAway": pred["expectedGoalsAway"],
                "mostLikelyScore": pred["mostLikelyScore"],
                "confidence": pred.get("confidence", 50),
            },
            "modelContributions": contributions,
            "featureImportance": {
                "xgboost": xgb_fi[:10] if xgb_fi else [],
                "lightgbm": lgb_fi[:10] if lgb_fi else [],
            },
            "context": {
                "elo": {"home": round(elo_h, 0), "away": round(elo_a, 0), "diff": round(elo_h - elo_a, 0)},
                "form": {
                    "home": f"{home_form['form_pts']}pts / {home_form['n_form']} matches",
                    "away": f"{away_form['form_pts']}pts / {away_form['n_form']} matches",
                },
                "headToHead": {
                    "played": h2h["h2h_played"],
                    "homeWins": h2h["h2h_home_wins"],
                    "awayWins": h2h["h2h_away_wins"],
                    "draws": h2h["h2h_draws"],
                },
                "squadStrength": {
                    "home": {"rank": squad_rank_h, "avgGoals90": round(squad_h.get("avg_goals_per90", 0), 3)},
                    "away": {"rank": squad_rank_a, "avgGoals90": round(squad_a.get("avg_goals_per90", 0), 3)},
                },
                "venue": "Neutral",
            },
        }
        result_cache.set(cache_key, resp)
        return resp
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


import api.football_api as fb

FOOTBALL_LEAGUE_IDS = os.environ.get("FOOTBALL_LEAGUE_IDS", "1,2,3").split(",")

TEAM_ALIASES = {
    "Côte d'Ivoire": "Ivory Coast",
    "Ivory Coast": "Côte d'Ivoire",
    "Cabo Verde": "Cape Verde Islands",
    "Cape Verde Islands": "Cabo Verde",
    "IR Iran": "Iran",
    "Iran": "IR Iran",
    "Korea Republic": "South Korea",
    "South Korea": "Korea Republic",
    "Bosnia and Herzegovina": "Bosnia & Herzegovina",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
}


def _alias(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def _match_team(a: str, b: str) -> bool:
    return a == b or _alias(a) == b or a == _alias(b) or _alias(a) == _alias(b)


def _fetch_completed_from_api() -> dict:
    """Fetch finished matches from the football API and return {home_vs_away: fixture}."""
    try:
        raw = fb.get_recent_fixtures(14, league=fb.WC_LEAGUE_ID)
    except Exception:
        try:
            raw = fb.get_recent_fixtures(7, league=fb.WC_LEAGUE_ID)
        except Exception:
            return {}
    result = {}
    for f in raw:
        nf = _normalize_fixture(f)
        if nf["is_finished"] and nf["home_score"] is not None:
            key = f"{nf['home']} vs {nf['away']}"
            rev = f"{nf['away']} vs {nf['home']}"
            result[key] = nf
            result[rev] = nf
    # Also fetch today fixtures
    try:
        today = fb.get_today_fixtures(league=fb.WC_LEAGUE_ID)
        for f in today:
            nf = _normalize_fixture(f)
            if nf["is_finished"] and nf["home_score"] is not None:
                key = f"{nf['home']} vs {nf['away']}"
                rev = f"{nf['away']} vs {nf['home']}"
                result[key] = nf
                result[rev] = nf
    except Exception:
        pass
    return result


def _normalize_fixture(f: dict) -> dict:
    HOME_KEYS = ["home_team_name", "homeTeam", "team_home", "homeName"]
    AWAY_KEYS = ["away_team_name", "awayTeam", "team_away", "awayName"]
    HOME_SCORE_KEYS = ["home_score", "homeScore", "goalsHome", "score_home"]
    AWAY_SCORE_KEYS = ["away_score", "awayScore", "goalsAway", "score_away"]
    STATUS_KEYS = ["status", "match_status", "matchStatus", "statusShort"]
    TIME_KEYS = ["time", "minute", "elapsed", "match_time"]
    ID_KEYS = ["id", "fixture_id", "match_id"]
    DATE_KEYS = ["date", "match_date", "start_time", "event_date"]

    def _get(keys, default=None):
        for k in keys:
            v = f.get(k)
            if v is not None:
                return v
        return default

    def _team_name(raw):
        if isinstance(raw, dict):
            return raw.get("name", "Unknown")
        return raw if raw else "Unknown"

    home = _team_name(_get(HOME_KEYS))
    away = _team_name(_get(AWAY_KEYS))
    home_s = _get(HOME_SCORE_KEYS)
    away_s = _get(AWAY_SCORE_KEYS)
    status = _get(STATUS_KEYS, "").upper()
    minute = _get(TIME_KEYS)
    fid = _get(ID_KEYS)
    date = _get(DATE_KEYS, "")

    try:
        home_s = int(home_s) if home_s is not None else None
    except (ValueError, TypeError):
        home_s = None
    try:
        away_s = int(away_s) if away_s is not None else None
    except (ValueError, TypeError):
        away_s = None
    try:
        minute = int(minute) if minute is not None else None
    except (ValueError, TypeError):
        minute = None
    if minute is not None and minute > 200:
        minute = None
    if minute is None and status in ("HT",):
        minute = 45
    elif minute is None and status in ("FT", "FINISHED", "AWARDED"):
        minute = 90

    league_name = f.get("league_name", f.get("league", f.get("leagueName", f.get("leagueId", ""))))
    round_name = f.get("round", f.get("match_event", f.get("stage", "")))

    is_live = status in ("LIVE", "1H", "2H", "HT", "ET", "PENALTY", "LIVE_IN_PROGRESS", "IN_PLAY")
    is_finished = status in ("FT", "FINISHED", "AWARDED", "COMPLETE", "COMPLETED", "FULL_TIME")
    is_scheduled = status in ("NS", "SCHEDULED", "NOT_STARTED", "TBD", "TIMED", "")

    return {
        "id": fid,
        "home": home,
        "away": away,
        "home_score": home_s,
        "away_score": away_s,
        "status": status,
        "minute": minute,
        "date": date[:10] if date else "",
        "league": league_name,
        "round": round_name,
        "is_live": is_live,
        "is_finished": is_finished,
        "is_scheduled": is_scheduled,
    }


@app.get("/livescores")
def livescores(league: int = Query(default=fb.WC_LEAGUE_ID)):
    try:
        raw = fb.get_live_fixtures(league=league)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Football API error: {str(e)}")
    fixtures = [_normalize_fixture(f) for f in raw]
    fixtures.sort(key=lambda x: (0 if x["is_live"] else 1, x.get("league", "")))
    return {
        "fixtures": fixtures,
        "count": len(fixtures),
        "live_count": sum(1 for f in fixtures if f["is_live"]),
    }


@app.get("/today-fixtures")
def today_fixtures(league: int = Query(default=fb.WC_LEAGUE_ID)):
    try:
        raw = fb.get_today_fixtures(league=league)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Football API error: {str(e)}")
    fixtures = [_normalize_fixture(f) for f in raw]
    return {
        "fixtures": fixtures,
        "count": len(fixtures),
    }


@app.get("/recent-matches")
def recent_matches(days: int = Query(3, ge=1, le=14), league: int = Query(default=fb.WC_LEAGUE_ID)):
    try:
        raw = fb.get_recent_fixtures(days, league=league)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Football API error: {str(e)}")
    fixtures = [_normalize_fixture(f) for f in raw if _normalize_fixture(f)["is_finished"]]
    fixtures.sort(key=lambda x: x.get("date", ""), reverse=True)
    return {
        "fixtures": fixtures[:50],
        "count": min(len(fixtures), 50),
    }


@app.get("/upcoming-fixtures")
def upcoming_fixtures(days: int = Query(5, ge=1, le=14), league: int = Query(default=fb.WC_LEAGUE_ID)):
    try:
        raw = fb.get_upcoming_fixtures(days, league=league)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Football API error: {str(e)}")
    fixtures = [_normalize_fixture(f) for f in raw if not _normalize_fixture(f)["is_finished"]]
    fixtures.sort(key=lambda x: x.get("date", ""))
    return {
        "fixtures": fixtures[:100],
        "count": min(len(fixtures), 100),
    }


@app.get("/standings/worldcup26")
def worldcup26_standings():
    cache_key = "standings_wc26"
    cached = result_cache.get(cache_key)
    if cached:
        return cached
    WC26_BASE = "https://worldcup26.ir"
    try:
        req_teams = urllib.request.Request(f"{WC26_BASE}/get/teams", headers={"User-Agent": "cMarket/3.0"})
        teams_resp = json.loads(urllib.request.urlopen(req_teams, timeout=10).read())
        team_map = {}
        for t in teams_resp.get("teams", []):
            team_map[t["id"]] = {"name": t["name_en"], "flag": t.get("flag", "")}
        req_groups = urllib.request.Request(f"{WC26_BASE}/get/groups", headers={"User-Agent": "cMarket/3.0"})
        groups_resp = json.loads(urllib.request.urlopen(req_groups, timeout=10).read())
        normalized = []
        for g in groups_resp.get("groups", []):
            group_name = g.get("name", "")
            teams_raw = g.get("teams", [])
            for idx, t in enumerate(teams_raw):
                tid = t.get("team_id", "")
                info = team_map.get(tid, {})
                normalized.append({
                    "rank": idx + 1,
                    "team": info.get("name", f"Team {tid}"),
                    "teamId": int(tid) if tid.isdigit() else 0,
                    "points": int(t.get("pts", 0)),
                    "goalsDiff": int(t.get("gd", 0)),
                    "group": group_name,
                    "allPlayed": int(t.get("mp", 0)),
                    "allWin": int(t.get("w", 0)),
                    "allDraw": int(t.get("d", 0)),
                    "allLose": int(t.get("l", 0)),
                    "allGoalsFor": int(t.get("gf", 0)),
                    "allGoalsAgainst": int(t.get("ga", 0)),
                    "flag": info.get("flag", ""),
                })
        result = {"standings": normalized}
        result_cache.set(cache_key, result)
        return result
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"WorldCup26 API error: {str(e)}")


@app.get("/football/standings")
def football_standings(league: int = Query(default=fb.WC_LEAGUE_ID), season: int = Query(default=fb.WC_SEASON)):
    try:
        raw = fb.get_standings(league, season)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Football API error: {str(e)}")
    normalized = []
    for entry in raw:
        team_obj = entry.get("team", {})
        if isinstance(team_obj, dict):
            team_name = team_obj.get("name", "Unknown")
        else:
            team_name = str(team_obj)
        normalized.append({
            "rank": entry.get("rank"),
            "team": team_name,
            "teamId": entry.get("teamId"),
            "points": entry.get("points"),
            "goalsDiff": entry.get("goalsDiff"),
            "group": entry.get("group", ""),
            "allPlayed": entry.get("allPlayed"),
            "allWin": entry.get("allWin"),
            "allDraw": entry.get("allDraw"),
            "allLose": entry.get("allLose"),
            "allGoalsFor": entry.get("allGoalsFor"),
            "allGoalsAgainst": entry.get("allGoalsAgainst"),
        })
    return {"standings": normalized}


@app.get("/football/status")
def football_status():
    try:
        acct = fb.get_account_status()
        return {"status": "ok", "account": acct}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@app.get("/models")
def model_info():
    p = get_predictor()
    return {
        "models": p.ensemble.get_model_details(),
        "n_historical_matches": len(p.historical_df) if p.historical_df is not None else 0,
        "n_teams": len(p.elo.ratings) if p.elo else 0,
    }
