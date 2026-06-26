import numpy as np
import pandas as pd
from collections import defaultdict
from .data import get_fifa_features

def engineer_features(df, elo_model=None, team_stats=None, fifa_rankings=None):
    features = []
    teams = set(df["home_team"].unique()) | set(df["away_team"].unique())
    if team_stats is None:
        team_stats = {t: {"gf": 0, "ga": 0, "w": 0, "d": 0, "l": 0, "n": 0,
                          "home_gf": 0, "home_ga": 0, "home_n": 0,
                          "away_gf": 0, "away_ga": 0, "away_n": 0} for t in teams}
    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        hs, as_ = row["home_score"], row["away_score"]
        elo_h = elo_model.get_rating(h) if elo_model else 1500
        elo_a = elo_model.get_rating(a) if elo_model else 1500
        fh = get_fifa_features(fifa_rankings or {}, h)
        fa = get_fifa_features(fifa_rankings or {}, a)
        for t in [h, a]:
            if t not in team_stats:
                team_stats[t] = {"gf": 0, "ga": 0, "w": 0, "d": 0, "l": 0, "n": 0,
                                 "home_gf": 0, "home_ga": 0, "home_n": 0,
                                 "away_gf": 0, "away_ga": 0, "away_n": 0}
        feat = {
            "elo_home": elo_h, "elo_away": elo_a,
            "elo_diff": elo_h - elo_a,
            "att_h": team_stats[h].get("att", 0),
            "def_h": team_stats[h].get("def", 0),
            "att_a": team_stats[a].get("att", 0),
            "def_a": team_stats[a].get("def", 0),
            "h_gf_avg": team_stats[h]["gf"] / max(team_stats[h]["n"], 1),
            "h_ga_avg": team_stats[h]["ga"] / max(team_stats[h]["n"], 1),
            "a_gf_avg": team_stats[a]["gf"] / max(team_stats[a]["n"], 1),
            "a_ga_avg": team_stats[a]["ga"] / max(team_stats[a]["n"], 1),
            "h_home_gf_avg": team_stats[h]["home_gf"] / max(team_stats[h]["home_n"], 1),
            "h_home_ga_avg": team_stats[h]["home_ga"] / max(team_stats[h]["home_n"], 1),
            "a_away_gf_avg": team_stats[a]["away_gf"] / max(team_stats[a]["away_n"], 1),
            "a_away_ga_avg": team_stats[a]["away_ga"] / max(team_stats[a]["away_n"], 1),
            "h_win_rate": team_stats[h]["w"] / max(team_stats[h]["n"], 1),
            "a_win_rate": team_stats[a]["w"] / max(team_stats[a]["n"], 1),
            "h_loss_rate": team_stats[h]["l"] / max(team_stats[h]["n"], 1),
            "a_loss_rate": team_stats[a]["l"] / max(team_stats[a]["n"], 1),
            "h_gd_avg": (team_stats[h]["gf"] - team_stats[h]["ga"]) / max(team_stats[h]["n"], 1),
            "a_gd_avg": (team_stats[a]["gf"] - team_stats[a]["ga"]) / max(team_stats[a]["n"], 1),
            "fifa_rank_h": fh["fifa_rank"],
            "fifa_rank_a": fa["fifa_rank"],
            "fifa_points_h": fh["fifa_points"],
            "fifa_points_a": fa["fifa_points"],
            "fifa_rank_diff": fa["fifa_rank"] - fh["fifa_rank"],
            "fifa_points_diff": fh["fifa_points"] - fa["fifa_points"],
            "home_score": hs,
            "away_score": as_,
            "total_goals": hs + as_,
            "goal_diff": hs - as_,
            "home_win": 1 if hs > as_ else 0,
            "draw": 1 if hs == as_ else 0,
            "away_win": 1 if hs < as_ else 0,
        }
        features.append(feat)
        for t, gs, gc, is_h in [(h, hs, as_, True), (a, as_, hs, False)]:
            team_stats[t]["n"] += 1
            team_stats[t]["gf"] += gs
            team_stats[t]["ga"] += gc
            if gs > gc: team_stats[t]["w"] += 1
            elif gs == gc: team_stats[t]["d"] += 1
            else: team_stats[t]["l"] += 1
            if is_h:
                team_stats[t]["home_gf"] += gs
                team_stats[t]["home_ga"] += gc
                team_stats[t]["home_n"] += 1
            else:
                team_stats[t]["away_gf"] += gs
                team_stats[t]["away_ga"] += gc
                team_stats[t]["away_n"] += 1
    return pd.DataFrame(features)

def build_features_for_prediction(df, elo_model, team_stats, home, away, fifa_rankings=None):
    h_stats = team_stats.get(home, {})
    a_stats = team_stats.get(away, {})
    elo_h = elo_model.get_rating(home)
    elo_a = elo_model.get_rating(away)
    fh = get_fifa_features(fifa_rankings or {}, home)
    fa = get_fifa_features(fifa_rankings or {}, away)
    return {
        "elo_home": elo_h,
        "elo_away": elo_a,
        "elo_diff": elo_h - elo_a,
        "h_gf_avg": h_stats.get("gf", 0) / max(h_stats.get("n", 1), 1),
        "h_ga_avg": h_stats.get("ga", 0) / max(h_stats.get("n", 1), 1),
        "a_gf_avg": a_stats.get("gf", 0) / max(a_stats.get("n", 1), 1),
        "a_ga_avg": a_stats.get("ga", 0) / max(a_stats.get("n", 1), 1),
        "h_win_rate": h_stats.get("w", 0) / max(h_stats.get("n", 1), 1),
        "a_win_rate": a_stats.get("w", 0) / max(a_stats.get("n", 1), 1),
        "h_home_gf_avg": h_stats.get("home_gf", 0) / max(h_stats.get("home_n", 1), 1),
        "a_away_gf_avg": a_stats.get("away_gf", 0) / max(a_stats.get("away_n", 1), 1),
        "h_gd_avg": (h_stats.get("gf", 0) - h_stats.get("ga", 0)) / max(h_stats.get("n", 1), 1),
        "a_gd_avg": (a_stats.get("gf", 0) - a_stats.get("ga", 0)) / max(a_stats.get("n", 1), 1),
        "fifa_rank_h": fh["fifa_rank"],
        "fifa_rank_a": fa["fifa_rank"],
        "fifa_points_h": fh["fifa_points"],
        "fifa_points_a": fa["fifa_points"],
        "fifa_rank_diff": fa["fifa_rank"] - fh["fifa_rank"],
        "fifa_points_diff": fh["fifa_points"] - fa["fifa_points"],
    }
