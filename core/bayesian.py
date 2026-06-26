import numpy as np
import pandas as pd
from collections import defaultdict

class BayesianStrengthModel:
    def __init__(self, alpha_prior=2, beta_prior=2, strength_prior=0, strength_var=1):
        self.attack_params = {}
        self.defense_params = {}
        self.home_adv = 0
        self._fitted = False

    def fit(self, df: pd.DataFrame):
        teams = set(df["home_team"].unique()) | set(df["away_team"].unique())
        team_stats = {t: {"gf": 0, "ga": 0, "hm": 0, "am": 0, "xg_f": 0, "xg_a": 0}
                      for t in teams}
        for _, r in df.iterrows():
            h, a = r["home_team"], r["away_team"]
            team_stats[h]["gf"] += r["home_score"]
            team_stats[h]["ga"] += r["away_score"]
            team_stats[h]["hm"] += 1
            team_stats[a]["gf"] += r["away_score"]
            team_stats[a]["ga"] += r["home_score"]
            team_stats[a]["am"] += 1
        avg_gf = np.mean([s["gf"] / max(s["hm"] + s["am"], 1) for s in team_stats.values()])
        for t, s in team_stats.items():
            n = s["hm"] + s["am"]
            gf_avg = s["gf"] / max(n, 1)
            ga_avg = s["ga"] / max(n, 1)
            self.attack_params[t] = {
                "mean": gf_avg - avg_gf + 0.5,
                "var": 0.5 / max(n, 1),
            }
            self.defense_params[t] = {
                "mean": ga_avg - avg_gf + 0.5,
                "var": 0.5 / max(n, 1),
            }
        self.avg_goals = avg_gf
        self.home_adv = 0.15
        self._fitted = True
        return self

    def predict_match(self, home, away, max_goals=8):
        if not self._fitted:
            return {"homeWin": 0.4, "draw": 0.2, "awayWin": 0.4,
                    "expectedGoalsHome": 1.2, "expectedGoalsAway": 1.2,
                    "mostLikelyScore": "1-1"}
        att_h = self.attack_params.get(home, {"mean": 0, "var": 0.5})
        def_a = self.defense_params.get(away, {"mean": 0, "var": 0.5})
        att_a = self.attack_params.get(away, {"mean": 0, "var": 0.5})
        def_h = self.defense_params.get(home, {"mean": 0, "var": 0.5})
        l_h = np.exp(np.log(self.avg_goals) + self.home_adv + att_h["mean"] - def_a["mean"])
        l_a = np.exp(np.log(self.avg_goals) + att_a["mean"] - def_h["mean"])
        l_h = max(l_h, 0.05); l_a = max(l_a, 0.05)
        from scipy.stats import poisson
        probs = {}
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                probs[f"{i}-{j}"] = poisson.pmf(i, l_h) * poisson.pmf(j, l_a)
        total = sum(probs.values())
        for k in probs: probs[k] /= total
        hw = sum(p for s, p in probs.items() if int(s.split("-")[0]) > int(s.split("-")[1]))
        dr = sum(p for s, p in probs.items() if int(s.split("-")[0]) == int(s.split("-")[1]))
        aw = sum(p for s, p in probs.items() if int(s.split("-")[0]) < int(s.split("-")[1]))
        ml = max(probs, key=probs.get)
        return {
            "homeWin": round(hw, 4), "draw": round(dr, 4), "awayWin": round(aw, 4),
            "expectedGoalsHome": round(l_h, 4), "expectedGoalsAway": round(l_a, 4),
            "mostLikelyScore": ml,
            "scoreProbs": dict(sorted(probs.items(), key=lambda x: -x[1])[:10]),
        }
