import numpy as np
import pandas as pd
from collections import defaultdict

GROUP_STAGES = {
    "A": ["South Africa", "Korea Republic", "Czechia", "Mexico"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["USA", "Türkiye", "Paraguay", "Australia"],
    "E": ["Germany", "Curaçao", "Côte d'Ivoire", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "IR Iran", "Egypt", "New Zealand"],
    "H": ["Cabo Verde", "Saudi Arabia", "Uruguay", "Spain"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "Congo DR", "Colombia", "Uzbekistan"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

GROUP_RESULTS = {
    "A": [("Mexico", "South Africa", 2, 0), ("Korea Republic", "Czechia", 2, 1),
          ("Czechia", "South Africa", 1, 1), ("Mexico", "Korea Republic", 1, 0),
          ("Mexico", "Czechia", 3, 0), ("South Africa", "Korea Republic", 1, 0)],
    "B": [("Canada", "Bosnia and Herzegovina", 1, 1), ("Qatar", "Switzerland", 1, 1),
          ("Switzerland", "Bosnia and Herzegovina", 4, 1), ("Canada", "Qatar", 6, 0),
          ("Switzerland", "Canada", 2, 1), ("Bosnia and Herzegovina", "Qatar", 3, 1)],
    "C": [("Brazil", "Morocco", 1, 1), ("Haiti", "Scotland", 0, 1),
          ("Scotland", "Morocco", 0, 1), ("Brazil", "Haiti", 3, 0),
          ("Scotland", "Brazil", 0, 3), ("Morocco", "Haiti", 4, 2)],
    "D": [("USA", "Paraguay", 4, 1), ("Australia", "Türkiye", 2, 0),
          ("USA", "Australia", 2, 0), ("Türkiye", "Paraguay", 0, 1),
          ("Türkiye", "USA", 3, 2)],
    "E": [("Germany", "Curaçao", 7, 1), ("Côte d'Ivoire", "Ecuador", 1, 0),
          ("Germany", "Côte d'Ivoire", 2, 1), ("Ecuador", "Curaçao", 0, 0),
          ("Ecuador", "Germany", 2, 1)],
    "F": [("Netherlands", "Japan", 2, 2), ("Sweden", "Tunisia", 5, 1),
          ("Netherlands", "Sweden", 5, 1), ("Tunisia", "Japan", 0, 4),
          ("Japan", "Sweden", 1, 1), ("Tunisia", "Netherlands", 1, 3)],
    "G": [("Belgium", "Egypt", 1, 1), ("IR Iran", "New Zealand", 2, 2),
          ("Belgium", "IR Iran", 0, 0), ("New Zealand", "Egypt", 1, 3)],
    "H": [("Spain", "Cabo Verde", 0, 0), ("Saudi Arabia", "Uruguay", 1, 1),
          ("Spain", "Saudi Arabia", 4, 0), ("Uruguay", "Cabo Verde", 2, 2)],
    "I": [("France", "Senegal", 3, 1), ("Norway", "Iraq", 4, 1),
          ("France", "Iraq", 3, 0), ("Norway", "Senegal", 3, 2)],
    "J": [("Argentina", "Algeria", 3, 0), ("Austria", "Jordan", 3, 1),
          ("Argentina", "Austria", 2, 0), ("Jordan", "Algeria", 1, 2)],
    "K": [("Portugal", "Congo DR", 1, 1), ("Colombia", "Uzbekistan", 3, 1),
          ("Portugal", "Uzbekistan", 5, 0), ("Colombia", "Congo DR", 1, 0)],
    "L": [("England", "Croatia", 4, 2), ("Ghana", "Panama", 1, 0),
          ("England", "Ghana", 0, 0), ("Croatia", "Panama", 1, 0)],
}

REMAINING_FIXTURES = [
    ("E", "Curaçao", "Côte d'Ivoire"),
    ("D", "Paraguay", "Australia"),
    ("I", "Norway", "France"),
    ("I", "Senegal", "Iraq"),
    ("H", "Cabo Verde", "Saudi Arabia"),
    ("H", "Uruguay", "Spain"),
    ("G", "Egypt", "IR Iran"),
    ("G", "New Zealand", "Belgium"),
    ("L", "Panama", "England"),
    ("L", "Croatia", "Ghana"),
    ("K", "Colombia", "Portugal"),
    ("K", "Congo DR", "Uzbekistan"),
]


def compute_group_standings():
    standings = {}
    for group, results in GROUP_RESULTS.items():
        teams = {t: {"p": 0, "gf": 0, "ga": 0, "gd": 0, "w": 0, "d": 0, "l": 0, "played": 0}
                 for t in GROUP_STAGES[group]}
        for h, a, hs, as_ in results:
            teams[h]["p"] += 3 if hs > as_ else (1 if hs == as_ else 0)
            teams[h]["gf"] += hs; teams[h]["ga"] += as_
            teams[h]["gd"] += hs - as_; teams[h]["played"] += 1
            teams[h]["w"] += 1 if hs > as_ else 0
            teams[h]["d"] += 1 if hs == as_ else 0
            teams[h]["l"] += 1 if hs < as_ else 0
            teams[a]["p"] += 3 if as_ > hs else (1 if as_ == hs else 0)
            teams[a]["gf"] += as_; teams[a]["ga"] += hs
            teams[a]["gd"] += as_ - hs; teams[a]["played"] += 1
            teams[a]["w"] += 1 if as_ > hs else 0
            teams[a]["d"] += 1 if as_ == hs else 0
            teams[a]["l"] += 1 if as_ < hs else 0
        sorted_teams = sorted(teams.items(), key=lambda x: (-x[1]["p"], -x[1]["gd"], -x[1]["gf"]))
        standings[group] = {t: s for t, s in sorted_teams}
    return standings


def get_motivation(home, away, standings):
    home_group = away_group = None
    home_group_standings = away_group_standings = None
    for g, teams in standings.items():
        if home in teams:
            home_group = g
            home_group_standings = teams
        if away in teams:
            away_group = g
            away_group_standings = teams

    def _factor(team, group_standings, group_name):
        if group_standings is None:
            return 1.0
        info = group_standings.get(team, {})
        played = info.get("played", 0)
        pts = info.get("p", 0)
        teams_list = sorted(group_standings.items(), key=lambda x: (-x[1]["p"], -x[1]["gd"], -x[1]["gf"]))
        max_pts_available = pts + (4 - played) * 3 if played < 4 else pts
        second_place_pts = sorted([s["p"] for t, s in teams_list if t != team] + [0])[-1]
        second_place_max_final = second_place_pts + (4 - max(s["played"] for _, s in teams_list)) * 3

        if played >= 3 and pts <= 1 and second_place_pts >= 6:
            return 0.85
        rank = next(i for i, (t, _) in enumerate(teams_list) if t == team)
        if played >= 3 and rank <= 1 and pts - second_place_pts >= 3:
            return 1.05
        if played >= 3 and rank >= 3 and pts < second_place_pts:
            return 0.90
        if max_pts_available >= second_place_max_final - 2:
            return 1.08 if group_name == home_group else 1.05
        return 1.0

    hf = _factor(home, home_group_standings, home_group) if home_group_standings else 1.0
    af = _factor(away, away_group_standings, away_group) if away_group_standings else 1.0
    return hf, af


def apply_motivation(pred, h_factor, a_factor):
    if pred is None:
        return pred
    pred["expectedGoalsHome"] = round(pred["expectedGoalsHome"] * h_factor, 4)
    pred["expectedGoalsAway"] = round(pred["expectedGoalsAway"] * a_factor, 4)
    ratio = (h_factor / a_factor)
    if ratio > 1.05:
        boost = min((ratio - 1) * 0.3, 0.08)
        hw = pred["homeWin"] + boost
        aw = pred["awayWin"] - boost * 0.5
        dr = pred["draw"] - boost * 0.5
    elif ratio < 0.95:
        boost = min((1 / ratio - 1) * 0.3, 0.08)
        hw = pred["homeWin"] - boost * 0.5
        aw = pred["awayWin"] + boost
        dr = pred["draw"] - boost * 0.5
    else:
        hw, dr, aw = pred["homeWin"], pred["draw"], pred["awayWin"]
    total = hw + dr + aw
    if total > 0:
        pred["homeWin"] = round(hw / total, 4)
        pred["draw"] = round(dr / total, 4)
        pred["awayWin"] = round(aw / total, 4)
    return pred


def simulate_group_stage(ensemble, team_mapping=None, n_sims=50000):
    standings = {g: defaultdict(lambda: {"p": 0, "gf": 0, "ga": 0, "gd": 0, "w": 0, "d": 0, "l": 0})
                 for g in GROUP_STAGES}
    for group, results in GROUP_RESULTS.items():
        for h, a, hs, as_ in results:
            standings[group][h]["p"] += 3 if hs > as_ else (1 if hs == as_ else 0)
            standings[group][h]["gf"] += hs; standings[group][h]["ga"] += as_
            standings[group][h]["gd"] += hs - as_
            if hs > as_: standings[group][h]["w"] += 1
            elif hs == as_: standings[group][h]["d"] += 1
            else: standings[group][h]["l"] += 1
            standings[group][a]["p"] += 3 if as_ > hs else (1 if as_ == hs else 0)
            standings[group][a]["gf"] += as_; standings[group][a]["ga"] += hs
            standings[group][a]["gd"] += as_ - hs
            if as_ > hs: standings[group][a]["w"] += 1
            elif as_ == hs: standings[group][a]["d"] += 1
            else: standings[group][a]["l"] += 1
    return standings


def get_qualified_eliminated(standings):
    qualified = set()
    eliminated = set()
    for g, st in standings.items():
        teams_list = sorted(st.items(), key=lambda x: (-x[1]["p"], -x[1]["gd"], -x[1]["gf"]))
        top2 = {t for t, _ in teams_list[:2]}
        for t in st:
            if t in top2:
                qualified.add(t)
            else:
                eliminated.add(t)
    return qualified, eliminated


def simulate_knockout(ensemble, standings, n_sims=10000):
    ko_winners = defaultdict(int)
    qualified, eliminated = get_qualified_eliminated(standings)
    for _ in range(n_sims):
        remaining = _resolve_knockout_bracket(ensemble, standings, qualified, eliminated)
        if remaining:
            ko_winners[remaining[0]] += 1
    champion_probs = pd.DataFrame([
        {"team": t, "champion_pct": round(c / n_sims * 100, 1)}
        for t, c in sorted(ko_winners.items(), key=lambda x: -x[1])
    ])
    return champion_probs


def predict_team_match(ensemble, home, away, standings=None):
    pred = ensemble.predict_match(home, away)
    if standings:
        hf, af = get_motivation(home, away, standings)
        pred = apply_motivation(pred, hf, af)
    return pred


def _resolve_knockout_bracket(ensemble, standings, qualified=None, eliminated=None):
    top_teams = []
    for g in sorted(GROUP_STAGES.keys()):
        group_teams = sorted(standings[g].items(), key=lambda x: (-x[1]["p"], -x[1]["gd"], -x[1]["gf"]))
        top_teams.extend([t for t, _ in group_teams[:2]])
    if len(top_teams) != 24:
        return []
    bracket = [
        (top_teams[0], top_teams[15]), (top_teams[7], top_teams[8]),
        (top_teams[4], top_teams[11]), (top_teams[3], top_teams[12]),
        (top_teams[1], top_teams[14]), (top_teams[6], top_teams[9]),
        (top_teams[5], top_teams[10]), (top_teams[2], top_teams[13]),
    ]

    def _match_winner(h, a, motivation=True):
        try:
            if motivation:
                pred = predict_team_match(ensemble, h, a, standings)
            else:
                pred = ensemble.predict_match(h, a)
            prob = pred["homeWin"] + pred["draw"] * 0.5
            return h if np.random.random() < prob else a
        except Exception:
            return h if np.random.random() < 0.5 else a

    remaining = [_match_winner(h, a) for h, a in bracket]
    qf = [(remaining[0], remaining[7]), (remaining[3], remaining[4]),
          (remaining[1], remaining[6]), (remaining[2], remaining[5])]
    remaining_qf = [_match_winner(h, a) for h, a in qf]
    sf = [(remaining_qf[0], remaining_qf[3]), (remaining_qf[1], remaining_qf[2])]
    remaining_sf = [_match_winner(h, a) for h, a in sf]
    final_winner = _match_winner(remaining_sf[0], remaining_sf[1])
    return [final_winner]
