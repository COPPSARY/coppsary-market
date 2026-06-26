import csv
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_PATH = DATA_DIR / "matches_1930_2022.csv"
RANKING_2022_PATH = DATA_DIR / "fifa_ranking_2022-10-06.csv"
RANKING_2026_PATH = DATA_DIR / "fifa_ranking_2026-06-08.csv"

TEAM_NAME_MAP = {
    "West Germany": "Germany",
    "Germany DR": "East Germany",
    "Czech Republic": "Czechia",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "Ivory Coast": "Côte d'Ivoire",
    "USA": "United States",
    "England": "England",
}

FIFA_RANKING_TEAM_OVERRIDES = {
    "Korea Republic": "South Korea",
    "USA": "United States",
    "IR Iran": "Iran",
}

def normalize_team_names(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["home_team", "away_team"]:
        df[col] = df[col].map(lambda x: TEAM_NAME_MAP.get(x, x))
    return df

def load_historical(force_reload=False) -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")
    rows = []
    with open(DATA_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    df = pd.DataFrame(rows)
    df["Year"] = df["Year"].astype(int)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce").fillna(0).astype(int)
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce").fillna(0).astype(int)
    df["home_penalty"] = pd.to_numeric(df["home_penalty"], errors="coerce").fillna(0).astype(int)
    df["away_penalty"] = pd.to_numeric(df["away_penalty"], errors="coerce").fillna(0).astype(int)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ["home_xg", "away_xg"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = normalize_team_names(df)
    return df

def parse_result(row) -> tuple:
    hs, as_ = row["home_score"], row["away_score"]
    hp = row.get("home_penalty", 0)
    ap = row.get("away_penalty", 0)
    if hp > ap:
        return "home", hs, as_, True
    elif ap > hp:
        return "away", hs, as_, True
    elif hs > as_:
        return "home", hs, as_, False
    elif hs < as_:
        return "away", hs, as_, False
    else:
        return "draw", hs, as_, False

def load_fifa_rankings(path: Optional[Path] = None) -> dict:
    if path is None:
        path = RANKING_2026_PATH
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    rankings = {}
    for _, row in df.iterrows():
        team = row["team"]
        rankings[team] = {
            "fifa_rank": int(row["rank"]),
            "fifa_points": float(row["points"]),
            "fifa_team_code": row["team_code"],
        }
    for fifa_name, match_name in FIFA_RANKING_TEAM_OVERRIDES.items():
        if fifa_name in rankings and match_name not in rankings:
            rankings[match_name] = rankings[fifa_name]
            del rankings[fifa_name]
    return rankings


def get_fifa_features(rankings: dict, team: str) -> dict:
    entry = rankings.get(team, {})
    return {
        "fifa_rank": entry.get("fifa_rank", 1500),
        "fifa_points": entry.get("fifa_points", 1500.0),
        "fifa_team_code": entry.get("fifa_team_code", ""),
    }


def compute_home_advantage(df: pd.DataFrame, years_back: int = 8) -> float:
    return 0.5

def build_team_form(df: pd.DataFrame, team: str, before_year: int, n_matches: int = 5):
    mask = ((df["home_team"] == team) | (df["away_team"] == team)) & (df["Year"] < before_year)
    matches = df[mask].sort_values(["Year", "Date"], ascending=False).head(n_matches)
    pts, gf, ga, xg_sum, xga_sum, clean = 0, 0, 0, 0, 0, 0
    for _, r in matches.iterrows():
        is_home = r["home_team"] == team
        gs = r["home_score"] if is_home else r["away_score"]
        gc = r["away_score"] if is_home else r["home_score"]
        xg = r.get("home_xg", np.nan) if is_home else r.get("away_xg", np.nan)
        xga = r.get("away_xg", np.nan) if is_home else r.get("home_xg", np.nan)
        pts += 3 if gs > gc else (1 if gs == gc else 0)
        gf += gs; ga += gc
        if not np.isnan(xg): xg_sum += xg
        if not np.isnan(xga): xga_sum += xga
        if gc == 0: clean += 1
    n = len(matches)
    return {
        "form_pts": pts, "form_gf": gf, "form_ga": ga,
        "form_gd": gf - ga, "form_xg": xg_sum / max(n, 1),
        "form_xga": xga_sum / max(n, 1),
        "form_clean": clean / max(n, 1),
        "n_form": n,
    }

def build_head_to_head(df: pd.DataFrame, home: str, away: str) -> dict:
    mask = ((df["home_team"] == home) & (df["away_team"] == away)) | \
           ((df["home_team"] == away) & (df["away_team"] == home))
    h2h = df[mask]
    h_wins, a_wins, draws = 0, 0, 0
    h_gf, a_gf = 0, 0
    for _, r in h2h.iterrows():
        if r["home_team"] == home:
            hs, as_ = r["home_score"], r["away_score"]
        else:
            hs, as_ = r["away_score"], r["home_score"]
        h_gf += hs; a_gf += as_
        if hs > as_:
            h_wins += 1
        elif hs < as_:
            a_wins += 1
        else:
            draws += 1
    n = len(h2h)
    return {
        "h2h_played": n, "h2h_home_wins": h_wins, "h2h_away_wins": a_wins,
        "h2h_draws": draws, "h2h_home_gf": h_gf, "h2h_away_gf": a_gf,
        "h2h_home_win_rate": h_wins / max(n, 1),
    }
