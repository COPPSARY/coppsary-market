import numpy as np
import pandas as pd
from scipy.stats import poisson
from collections import defaultdict

class PoissonGoalModel:
    def __init__(self):
        self.attack_strength = {}
        self.defense_strength = {}
        self.home_advantage = 0.0
        self.league_avg_goals = 0.0
        self._fitted = False

    def fit(self, df: pd.DataFrame):
        df = df[(df["home_score"] >= 0) & (df["away_score"] >= 0)].copy()
        total_goals = df["home_score"].sum() + df["away_score"].sum()
        total_matches = len(df)
        self.league_avg_goals = total_goals / max(total_matches, 1)

        teams = set(df["home_team"].unique()) | set(df["away_team"].unique())
        team_games = defaultdict(int)
        team_gf = defaultdict(int)
        team_ga = defaultdict(int)
        home_gf = defaultdict(int)
        home_games = defaultdict(int)
        away_gf = defaultdict(int)
        away_games = defaultdict(int)

        for _, r in df.iterrows():
            h, a = r["home_team"], r["away_team"]
            hs, as_ = r["home_score"], r["away_score"]
            team_games[h] += 1; team_games[a] += 1
            team_gf[h] += hs; team_gf[a] += as_
            team_ga[h] += as_; team_ga[a] += hs
            home_gf[h] += hs; home_games[h] += 1
            away_gf[a] += as_; away_games[a] += 1

        avg_home_gf = sum(home_gf.values()) / max(sum(home_games.values()), 1)
        avg_away_gf = sum(away_gf.values()) / max(sum(away_games.values()), 1)
        self.home_advantage = avg_home_gf / max(avg_home_gf + avg_away_gf, 0.01)

        overall_avg = self.league_avg_goals / 2
        for t in teams:
            n = max(team_games[t], 1)
            att = (team_gf[t] / n) / max(overall_avg, 0.01)
            deff = (team_ga[t] / n) / max(overall_avg, 0.01)
            self.attack_strength[t] = np.log(max(att, 0.1))
            self.defense_strength[t] = np.log(max(deff, 0.1))

        self._fitted = True
        return self

    def predict_lambda(self, home, away):
        if not self._fitted:
            return self.league_avg_goals / 2, self.league_avg_goals / 2
        avg = self.league_avg_goals / 2
        ha = self.home_advantage
        l_h = avg * np.exp(self.attack_strength.get(home, 0) - self.defense_strength.get(away, 0)) * (ha / 0.5)
        l_a = avg * np.exp(self.attack_strength.get(away, 0) - self.defense_strength.get(home, 0)) * ((1 - ha) / 0.5)
        l_h = max(l_h, 0.05); l_a = max(l_a, 0.05)
        l_h = min(l_h, 8); l_a = min(l_a, 8)
        return l_h, l_a

    def score_matrix(self, home, away, max_goals=8):
        l_h, l_a = self.predict_lambda(home, away)
        probs = {}
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                probs[f"{i}-{j}"] = poisson.pmf(i, l_h) * poisson.pmf(j, l_a)
        total = sum(probs.values())
        if total > 0:
            for k in probs:
                probs[k] /= total
        return probs, l_h, l_a

    def predict_match(self, home, away, max_goals=8):
        probs, l_h, l_a = self.score_matrix(home, away, max_goals)
        home_win = sum(p for s, p in probs.items() if int(s.split("-")[0]) > int(s.split("-")[1]))
        draw = sum(p for s, p in probs.items() if int(s.split("-")[0]) == int(s.split("-")[1]))
        away_win = sum(p for s, p in probs.items() if int(s.split("-")[0]) < int(s.split("-")[1]))
        most_likely = max(probs, key=probs.get)
        return {
            "homeWin": round(home_win, 4), "draw": round(draw, 4), "awayWin": round(away_win, 4),
            "expectedGoalsHome": round(l_h, 4), "expectedGoalsAway": round(l_a, 4),
            "mostLikelyScore": most_likely,
            "scoreProbs": dict(sorted(probs.items(), key=lambda x: -x[1])[:10]),
        }


class DixonColesModel:
    def __init__(self):
        self.attack = {}
        self.defense = {}
        self.home_adv = 0.0
        self.rho = -0.05
        self._fitted = False

    def fit(self, df: pd.DataFrame):
        teams = set(df["home_team"].unique()) | set(df["away_team"].unique())
        team_games = defaultdict(int)
        team_gf = defaultdict(int)
        team_ga = defaultdict(int)
        team_hgf = defaultdict(int)
        team_hga = defaultdict(int)
        team_agf = defaultdict(int)
        team_aga = defaultdict(int)
        team_hg = defaultdict(int)
        team_ag = defaultdict(int)

        for _, r in df.iterrows():
            h, a = r["home_team"], r["away_team"]
            hs, as_ = r["home_score"], r["away_score"]
            team_games[h] += 1; team_games[a] += 1
            team_gf[h] += hs; team_gf[a] += as_
            team_ga[h] += as_; team_ga[a] += hs
            team_hgf[h] += hs; team_hga[h] += as_; team_hg[h] += 1
            team_agf[a] += as_; team_aga[a] += hs; team_ag[a] += 1

        avg_h = sum(team_hgf.values()) / max(sum(team_hg.values()), 1)
        avg_a = sum(team_agf.values()) / max(sum(team_ag.values()), 1)
        self.home_adv = np.log(avg_h / max(avg_a, 0.01))

        avg_g = (sum(team_gf.values())) / max(sum(team_games.values()), 1)
        for t in teams:
            n = max(team_games[t], 1)
            self.attack[t] = np.log(max(team_gf[t] / n / max(avg_g, 0.01), 0.1))
            self.defense[t] = np.log(max(team_ga[t] / n / max(avg_g, 0.01), 0.1))

        self._fitted = True
        return self

    def predict_match(self, home, away, max_goals=8):
        if not self._fitted:
            return {"homeWin": 0.4, "draw": 0.2, "awayWin": 0.4,
                    "expectedGoalsHome": 1.2, "expectedGoalsAway": 1.2, "mostLikelyScore": "1-1"}
        ha = self.home_adv
        lh = np.exp(ha + self.attack.get(home, 0) - self.defense.get(away, 0))
        la = np.exp(self.attack.get(away, 0) - self.defense.get(home, 0))
        lh = max(min(lh, 8), 0.05); la = max(min(la, 8), 0.05)
        probs = {}
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                p = poisson.pmf(i, lh) * poisson.pmf(j, la)
                if i == 0 and j == 0:
                    tau = max(1 - self.rho * lh * la, 0)
                elif i == 0 and j == 1:
                    tau = max(1 + self.rho * lh, 0)
                elif i == 1 and j == 0:
                    tau = max(1 + self.rho * la, 0)
                elif i == 1 and j == 1:
                    tau = max(1 - self.rho, 0)
                else:
                    tau = 1.0
                probs[f"{i}-{j}"] = p * tau
        total = sum(probs.values())
        for k in probs: probs[k] /= max(total, 1e-10)
        hw = sum(p for s, p in probs.items() if int(s.split("-")[0]) > int(s.split("-")[1]))
        dr = sum(p for s, p in probs.items() if int(s.split("-")[0]) == int(s.split("-")[1]))
        aw = sum(p for s, p in probs.items() if int(s.split("-")[0]) < int(s.split("-")[1]))
        ml = max(probs, key=probs.get)
        return {
            "homeWin": round(hw, 4), "draw": round(dr, 4), "awayWin": round(aw, 4),
            "expectedGoalsHome": round(lh, 4), "expectedGoalsAway": round(la, 4),
            "mostLikelyScore": ml,
            "scoreProbs": dict(sorted(probs.items(), key=lambda x: -x[1])[:10]),
        }
