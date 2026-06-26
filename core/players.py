import numpy as np
import pandas as pd
from pathlib import Path

PLAYER_DATA_PATH = Path(__file__).parent.parent / "data" / "players.csv"

PLAYER_TEAM_MAP = {
    "Bosnia & Herz.": "Bosnia and Herzegovina",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "United States": "United States",
    "Côte d'Ivoire": "Côte d'Ivoire",
}

class SquadStrengthModel:
    def __init__(self):
        self.squad_stats = None
        self.squad_scores = None
        self._loaded = False

    def load(self, path=None):
        path = path or PLAYER_DATA_PATH
        if not path.exists():
            return self
        df = pd.read_csv(path)
        df["team"] = df["team"].map(lambda x: PLAYER_TEAM_MAP.get(x, x))
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
        df = df[df["minutes"] >= 90].copy()
        for col in ["goals_per90", "assists_per90", "shots_per90",
                     "shots_on_target_per90", "minutes_90s"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        for col in ["goals_per90", "assists_per90", "shots_per90"]:
            df[col] = df[col].clip(upper=df[col].quantile(0.99))
        df["age"] = df["age"].str.split("-").str[0].astype(float)
        df["is_gk"] = df["position"].str.startswith("GK").fillna(False).astype(int)

        agg = df.groupby("team").agg(
            squad_size=("player", "count"),
            avg_goals_per90=("goals_per90", "mean"),
            total_goals_per90=("goals_per90", "sum"),
            avg_assists_per90=("assists_per90", "mean"),
            avg_shots_per90=("shots_per90", "mean"),
            avg_shots_on_target_per90=("shots_on_target_per90", "mean"),
            total_minutes_90s=("minutes_90s", "sum"),
            avg_age=("age", "mean"),
            top_scorers=("goals_per90", lambda x: (x > 0.3).sum()),
            total_games=("games", lambda x: pd.to_numeric(x, errors="coerce").fillna(0).sum()),
        ).reset_index()

        composite = (
            agg["avg_goals_per90"] * 50 +
            agg["avg_assists_per90"] * 30 +
            agg["avg_shots_on_target_per90"] * 20 +
            agg["top_scorers"] * 10 +
            np.log1p(agg["total_minutes_90s"]) * 50 +
            np.log1p(agg["total_games"]) * 20
        )
        composite = (composite - composite.min()) / max(composite.max() - composite.min(), 1) * 500 + 500

        agg["squad_strength"] = composite
        self.squad_stats = agg
        self.squad_scores = dict(zip(agg["team"], agg["squad_strength"]))
        self._loaded = True
        return self

    def get_strength(self, team):
        if not self._loaded:
            return 1500
        return self.squad_scores.get(team, 1500)

    def get_squad_summary(self, team):
        if not self._loaded or self.squad_stats is None:
            return {}
        row = self.squad_stats[self.squad_stats["team"] == team]
        if len(row) == 0:
            return {}
        return row.iloc[0].to_dict()

    def expected_score(self, r_team, r_opp):
        return 1 / (1 + 10 ** ((r_opp - r_team) / 400))

    def predict_match(self, home, away, max_goals=8):
        r_h = self.get_strength(home)
        r_a = self.get_strength(away)
        e_h = self.expected_score(r_h, r_a)
        e_a = 1 - e_h
        draw = 0.25 * (1 - abs(e_h - e_a))
        hw = e_h * (1 - draw)
        aw = e_a * (1 - draw)
        total = hw + draw + aw
        if total > 0:
            hw /= total; draw /= total; aw /= total
        return {
            "homeWin": round(hw, 4),
            "draw": round(draw, 4),
            "awayWin": round(aw, 4),
            "expectedGoalsHome": round(1.5 + hw * 2, 4),
            "expectedGoalsAway": round(1.5 + aw * 2, 4),
            "from": "squad_strength",
        }

    def get_all_rankings(self):
        if not self._loaded or self.squad_scores is None:
            return []
        return sorted(self.squad_scores.items(), key=lambda x: -x[1])
