import numpy as np
from collections import defaultdict
import pandas as pd

class DynamicElo:
    def __init__(self, base_rating=1500, k_default=32, k_wc_multiplier=1.5):
        self.ratings = defaultdict(lambda: base_rating)
        self.base_rating = base_rating
        self.history = []
        self.k_default = k_default
        self.k_wc_multiplier = k_wc_multiplier

    def seed_from_fifa(self, fifa_rankings):
        for team, data in fifa_rankings.items():
            pts = data.get("fifa_points", 0)
            if pts:
                self.ratings[team] = pts

    def expected_score(self, r_team, r_opp):
        return 1 / (1 + 10 ** ((r_opp - r_team) / 400))

    def get_k(self, is_wc, goal_diff):
        k = self.k_default
        if is_wc:
            k *= self.k_wc_multiplier
        k += min(abs(goal_diff) * 2, 10)
        return k

    def update(self, home, away, home_score, away_score, is_wc=False, date=None):
        r_h = self.ratings[home]
        r_a = self.ratings[away]
        e_h = self.expected_score(r_h, r_a)
        e_a = 1 - e_h
        gd = home_score - away_score
        k = self.get_k(is_wc, gd)
        if home_score > away_score:
            s_h, s_a = 1.0, 0.0
        elif home_score < away_score:
            s_h, s_a = 0.0, 1.0
        else:
            s_h, s_a = 0.5, 0.5
        new_r_h = r_h + k * (s_h - e_h)
        new_r_a = r_a + k * (s_a - e_a)
        self.ratings[home] = new_r_h
        self.ratings[away] = new_r_a
        self.history.append({
            "home": home, "away": away,
            "home_score": home_score, "away_score": away_score,
            "elo_home_before": r_h, "elo_away_before": r_a,
            "elo_home_after": new_r_h, "elo_away_after": new_r_a,
            "is_wc": is_wc, "date": date,
        })

    def get_rating(self, team):
        return self.ratings.get(team, self.base_rating)

    def get_rankings(self, top_n=None):
        sorted_teams = sorted(self.ratings.items(), key=lambda x: -x[1])
        df = pd.DataFrame(sorted_teams, columns=["team", "elo"])
        df["rank"] = range(1, len(df) + 1)
        if top_n:
            df = df.head(top_n)
        return df

    def win_probability(self, home, away):
        r_h = self.get_rating(home)
        r_a = self.get_rating(away)
        e_h = self.expected_score(r_h, r_a)
        return e_h

    def from_dataframe(self, df):
        df_sorted = df.sort_values(["Year", "Date"]).reset_index(drop=True)
        for _, row in df_sorted.iterrows():
            is_wc = str(row.get("Host", "")) != "" or str(row.get("Round", "")).lower() != "group stage" or True
            self.update(
                row["home_team"], row["away_team"],
                row["home_score"], row["away_score"],
                is_wc=is_wc, date=row.get("Date"),
            )
        return self
