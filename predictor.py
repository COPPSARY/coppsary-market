import pandas as pd
import numpy as np
from collections import defaultdict
import csv
import itertools

DATA_PATH = "matches_1930_2022.csv"

def load_data():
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
    return df

def compute_elo(df, k=32, base_rating=1500):
    ratings = defaultdict(lambda: base_rating)
    elo_rows = []
    df_sorted = df.sort_values(["Year", "Date"]).reset_index(drop=True)
    for _, row in df_sorted.iterrows():
        home, away = row["home_team"], row["away_team"]
        r_home, r_away = ratings[home], ratings[away]
        e_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
        e_away = 1 - e_home
        if row["home_penalty"] > row["away_penalty"]:
            s_home, s_away = 0.75, 0.25
        elif row["home_score"] > row["away_score"]:
            s_home, s_away = 1.0, 0.0
        elif row["home_score"] < row["away_score"]:
            s_home, s_away = 0.0, 1.0
        else:
            s_home, s_away = 0.5, 0.5
        ratings[home] = r_home + k * (s_home - e_home)
        ratings[away] = r_away + k * (s_away - e_away)
        elo_rows.append({
            "home_team": home, "away_team": away,
            "elo_home_pre": r_home, "elo_away_pre": r_away,
            "Year": row["Year"], "Round": row["Round"],
        })
    elo_df = pd.DataFrame(elo_rows)
    ratings_df = pd.DataFrame([
        {"team": t, "elo": r} for t, r in sorted(ratings.items(), key=lambda x: -x[1])
    ])
    return elo_df, ratings_df

def build_matchup_stats(df):
    stats = defaultdict(lambda: {"wins": 0, "losses": 0, "draws": 0, "gf": 0, "ga": 0, "matches": 0})
    team_matches = defaultdict(list)
    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        hs, as_ = row["home_score"], row["away_score"]
        for team in [h, a]:
            stats[team]["matches"] += 1
        stats[h]["gf"] += hs; stats[h]["ga"] += as_
        stats[a]["gf"] += as_; stats[a]["ga"] += hs
        if hs > as_:
            stats[h]["wins"] += 1; stats[a]["losses"] += 1
        elif hs < as_:
            stats[a]["wins"] += 1; stats[h]["losses"] += 1
        else:
            stats[h]["draws"] += 1; stats[a]["draws"] += 1
        team_matches[h].append((row["Year"], as_, hs, "home"))
        team_matches[a].append((row["Year"], hs, as_, "away"))
    summary = pd.DataFrame([
        {"team": t, **s} for t, s in stats.items()
    ])
    summary["win_rate"] = summary["wins"] / summary["matches"]
    summary["avg_gf"] = summary["gf"] / summary["matches"]
    summary["avg_ga"] = summary["ga"] / summary["matches"]
    return summary.sort_values("win_rate", ascending=False).reset_index(drop=True), team_matches

def predict_match(home, away, elo_df, elo_ratings, stats, year=2026):
    r_home = elo_ratings.get(home, 1500)
    r_away = elo_ratings.get(away, 1500)
    elo_diff = r_home - r_away
    e_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
    h_stats = stats.get(home, {})
    a_stats = stats.get(away, {})
    h_wr = h_stats.get("wins", 0) / max(h_stats.get("matches", 1), 1)
    a_wr = a_stats.get("wins", 0) / max(a_stats.get("matches", 1), 1)
    h_gf = h_stats.get("avg_gf", 1)
    a_gf = a_stats.get("avg_gf", 1)
    h_ga = h_stats.get("avg_ga", 1)
    a_ga = a_stats.get("avg_ga", 1)
    win_prob = e_home * 0.6 + (h_wr / (h_wr + a_wr + 0.01)) * 0.4
    win_prob = min(max(win_prob, 0.05), 0.95)
    draw_prob = 0.24
    home_win_prob = win_prob * (1 - draw_prob)
    away_win_prob = (1 - win_prob) * (1 - draw_prob)
    exp_hg = (h_gf + a_ga) / 2
    exp_ag = (a_gf + h_ga) / 2
    return {
        "home": home, "away": away,
        "home_win_pct": round(home_win_prob * 100, 1),
        "draw_pct": round(draw_prob * 100, 1),
        "away_win_pct": round(away_win_prob * 100, 1),
        "predicted_score": f"{round(exp_hg)}-{round(exp_ag)}",
        "exp_home": round(exp_hg, 2),
        "exp_away": round(exp_ag, 2),
        "elo_home": round(r_home),
        "elo_away": round(r_away),
    }

def simulate_tournament(teams, elo_df, elo_ratings, stats, year=2026, sims=10000):
    rounds_order = ["Round of 16", "Quarter-finals", "Semi-finals", "Final"]
    champion_count = defaultdict(int)
    for _ in range(sims):
        remaining = list(teams)
        np.random.shuffle(remaining)
        for rd in rounds_order:
            next_round = []
            for i in range(0, len(remaining), 2):
                if i + 1 >= len(remaining):
                    next_round.append(remaining[i])
                    continue
                h, a = remaining[i], remaining[i + 1]
                r_h = elo_ratings.get(h, 1500)
                r_a = elo_ratings.get(a, 1500)
                prob = 1 / (1 + 10 ** ((r_a - r_h) / 400))
                if np.random.random() < prob:
                    next_round.append(h)
                else:
                    next_round.append(a)
            remaining = next_round
            if len(remaining) == 1:
                champion_count[remaining[0]] += 1
                break
    champion_probs = pd.DataFrame([
        {"team": t, "champion_pct": round(c / sims * 100, 1)}
        for t, c in sorted(champion_count.items(), key=lambda x: -x[1])
    ])
    return champion_probs

def main():
    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df)} matches from {df['Year'].min()} to {df['Year'].max()}")

    print("\nComputing ELO ratings...")
    elo_df, ratings_df = compute_elo(df)
    print("Top 20 teams by ELO rating:")
    print(ratings_df.head(20).to_string(index=False))

    print("\nBuilding team statistics...")
    stats_df, team_matches = build_matchup_stats(df)
    print("\nTop 20 teams by win rate:")
    print(stats_df[["team", "matches", "wins", "draws", "losses", "win_rate", "avg_gf", "avg_ga"]].head(20).to_string(index=False))

    elo_dict = dict(zip(ratings_df["team"], ratings_df["elo"]))
    stats_dict = stats_df.set_index("team").to_dict(orient="index")

    print("\n--- SAMPLE PREDICTIONS ---")
    predictions = [
        ("Brazil", "Argentina"),
        ("France", "England"),
        ("Germany", "Netherlands"),
        ("Argentina", "France"),
    ]
    for h, a in predictions:
        p = predict_match(h, a, elo_df, elo_dict, stats_dict)
        print(f"\n{p['home']} vs {p['away']}:")
        print(f"  Win: {p['home_win_pct']}% | Draw: {p['draw_pct']}% | {p['away']}: {p['away_win_pct']}%")
        print(f"  Predicted score: {p['predicted_score']}")

    print("\n--- TOURNAMENT SIMULATION ---")
    top_16 = ratings_df.head(16)["team"].tolist()
    champ_probs = simulate_tournament(top_16, elo_df, elo_dict, stats_dict, sims=5000)
    print("\nChampion probabilities (top 10):")
    print(champ_probs.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
