import json
import numpy as np
import pandas as pd
from pathlib import Path
from .data import load_historical, parse_result, build_team_form, build_head_to_head, compute_home_advantage, load_fifa_rankings
from .elo import DynamicElo
from .poisson import PoissonGoalModel, DixonColesModel
from .bayesian import BayesianStrengthModel
from .xgb_model import XGBPredictor, LightGBMPredictor
from .ensemble import EnsemblePredictor
from .players import SquadStrengthModel
from .features import engineer_features, build_features_for_prediction
from .evaluation import evaluate_predictions, rank_predictions, calibrate_ou_thresholds
from .simulation import simulate_group_stage, simulate_knockout, REMAINING_FIXTURES, GROUP_RESULTS, get_motivation, apply_motivation, compute_group_standings

CORE_PATH = Path(__file__).parent
DATA_PATH = CORE_PATH.parent / "data"


class WorldCupPredictor:
    def __init__(self):
        self.elo = DynamicElo()
        self.poisson = PoissonGoalModel()
        self.dixon_coles = DixonColesModel()
        self.bayesian = BayesianStrengthModel()
        self.xgb = XGBPredictor()
        self.lgb = LightGBMPredictor()
        self.squad = SquadStrengthModel()
        self.ensemble = EnsemblePredictor()
        self.historical_df = None
        self.full_df = None
        self.team_stats = None
        self._fitted = False
        self.features_df = None
        self.fifa_rankings_2026 = None
        self.ou_thresholds = {"over15": 0.5, "over25": 0.5, "over35": 0.5}

    def load_and_fit(self, include_2026=True):
        df = load_historical()
        self.historical_df = df.copy()
        self.full_df = df.copy()
        if include_2026:
            df_2026 = self._load_2026_results()
            if df_2026 is not None and len(df_2026) > 0:
                self.full_df = pd.concat([self.full_df, df_2026], ignore_index=True)
        self._fit_all(self.full_df)
        return self

    def _load_2026_results(self):
        path = DATA_PATH / "wc2026_results.json"
        if not path.exists():
            return None
        with open(path) as f:
            data = json.load(f)
        rows = []
        for match in data:
            rows.append({
                "home_team": match["home"],
                "away_team": match["away"],
                "home_score": match["home_score"],
                "away_score": match["away_score"],
                "Year": 2026,
                "Round": "Group stage",
                "Date": match.get("date", "2026-06-01"),
                "home_penalty": 0,
                "away_penalty": 0,
                "Host": "USA/Canada/Mexico",
            })
        return pd.DataFrame(rows)

    def _fit_all(self, df):
        print("Loading FIFA rankings...")
        fifa_2022 = load_fifa_rankings(DATA_PATH / "fifa_ranking_2022-10-06.csv")
        self.fifa_rankings_2026 = load_fifa_rankings(DATA_PATH / "fifa_ranking_2026-06-08.csv")
        print("Seeding ELO from FIFA June 2026 rankings...")
        self.elo.seed_from_fifa(self.fifa_rankings_2026)
        for t in set(df["home_team"].unique()) | set(df["away_team"].unique()):
            _ = self.elo.get_rating(t)
        print(f"  {len(self.elo.ratings)} teams rated")
        print("Fitting Poisson model...")
        self.poisson.fit(df)
        print("Fitting Dixon-Coles model...")
        self.dixon_coles.fit(df)
        print("Fitting Bayesian model...")
        self.bayesian.fit(df)
        print("Engineering features...")
        self.features_df = engineer_features(df, self.elo, fifa_rankings=fifa_2022)
        print("Fitting XGBoost...")
        self.xgb.fit(self.features_df)
        print("Fitting LightGBM...")
        self.lgb.fit(self.features_df)
        print("Loading squad data...")
        self.squad.load()

        self.ensemble.add_model("elo", self.elo, weight=1.0)
        self.ensemble.add_model("poisson", self.poisson, weight=2.0)
        self.ensemble.add_model("dixon_coles", self.dixon_coles, weight=1.5)
        self.ensemble.add_model("bayesian", self.bayesian, weight=1.0)
        self.ensemble.add_model("squad", self.squad, weight=1.5)
        self.ensemble.add_model("xgboost", self.xgb, weight=2.0)
        self.ensemble.add_model("lightgbm", self.lgb, weight=2.0)

        self.team_stats = {t: {} for t in set(df["home_team"].unique()) | set(df["away_team"].unique())}
        self._fitted = True
        print("All models fitted.")

    def calibrate(self):
        print("Calibrating O/U thresholds...")
        self.ou_thresholds = calibrate_ou_thresholds(
            predictions_fn=lambda h, a: self.predict_match(h, a)
        )
        print(f"  Thresholds: {self.ou_thresholds}")
        return self.ou_thresholds

    def predict_match(self, home, away, max_goals=8):
        if not self._fitted:
            self.load_and_fit()
        features = build_features_for_prediction(
            self.full_df, self.elo, self.team_stats, home, away,
            fifa_rankings=self.fifa_rankings_2026,
        )
        model_features = {"xgboost": features, "lightgbm": features}
        return self.ensemble.predict_match(home, away, max_goals, model_features=model_features)

    def predict_bulk(self, fixtures):
        results = {}
        for fix in fixtures:
            home = fix.get("home", fix.get("home_team"))
            away = fix.get("away", fix.get("away_team"))
            try:
                pred = self.predict_match(home, away)
                results[f"{home} vs {away}"] = pred
            except Exception as e:
                results[f"{home} vs {away}"] = {"error": str(e)}
        return results

    def predict_remaining_group_stage(self, apply_motivation_flag=True):
        predictions = {}
        standings = compute_group_standings() if apply_motivation_flag else None
        for group, home, away in REMAINING_FIXTURES:
            if apply_motivation_flag and standings:
                hf, af = get_motivation(home, away, standings)
                pred = self.predict_match(home, away)
                pred = apply_motivation(pred, hf, af)
            else:
                pred = self.predict_match(home, away)
            pred["group"] = group
            pred["match"] = f"{home} vs {away}"
            predictions[f"{home} vs {away}"] = pred
        return predictions

    def simulate_tournament(self, n_sims=10000):
        standings = simulate_group_stage(self.ensemble)
        champion_probs = simulate_knockout(self.ensemble, standings, n_sims=n_sims)
        return champion_probs, standings

    def analyze_prediction(self, home, away):
        pred = self.predict_match(home, away)
        elo_h = self.elo.get_rating(home)
        elo_a = self.elo.get_rating(away)
        h_form = build_team_form(self.full_df, home, 2027, 5)
        a_form = build_team_form(self.full_df, away, 2027, 5)
        h2h = build_head_to_head(self.full_df, home, away)
        factors = {
            "positive": [],
            "negative": [],
            "elo_impact": f"{home} ({elo_h:.0f}) vs {away} ({elo_a:.0f}) — diff: {elo_h - elo_a:.0f}",
            "form_impact": f"{home}: {h_form['form_pts']}pts last {h_form['n_form']} | {away}: {a_form['form_pts']}pts last {a_form['n_form']}",
            "xg_impact": f"{home} xG: {h_form['form_xg']:.2f} vs {away} xG: {a_form['form_xg']:.2f}",
            "home_advantage": "Neutral venue — no home advantage for World Cup matches",
            "h2h": f"{h2h['h2h_played']} meetings — {home}: {h2h['h2h_home_wins']}, {away}: {h2h['h2h_away_wins']}, draws: {h2h['h2h_draws']}",
        }
        if elo_h > elo_a + 50:
            factors["positive"].append(f"{home} has significantly higher Elo ({elo_h:.0f} vs {elo_a:.0f})")
        if elo_a > elo_h + 50:
            factors["negative"].append(f"{away} has significantly higher Elo ({elo_a:.0f} vs {elo_h:.0f})")
        if h_form["form_pts"] > a_form["form_pts"] + 3:
            factors["positive"].append(f"{home} has better recent form ({h_form['form_pts']}pts vs {a_form['form_pts']}pts)")
        if a_form["form_pts"] > h_form["form_pts"] + 3:
            factors["negative"].append(f"{away} has better recent form ({a_form['form_pts']}pts vs {h_form['form_pts']}pts)")
        if pred["homeWin"] > 0.5:
            factors["positive"].append(f"Home win probability ({pred['homeWin']:.0%}) is above 50%")
        if pred["awayWin"] > 0.4:
            factors["negative"].append(f"Away win probability ({pred['awayWin']:.0%}) is significant")
        factors["prediction"] = pred
        return factors

    def get_rankings(self, top_n=50):
        return self.elo.get_rankings(top_n)

    def model_comparison(self):
        if not self._fitted or self.features_df is None:
            return {"error": "Models not fitted"}
        if self.features_df is not None and len(self.features_df) > 100:
            test = self.features_df.sample(min(200, len(self.features_df)), random_state=42)
            return {"note": "Model comparison available on test set", "n_samples": len(test)}
        return {"note": "Not enough data for comparison"}


def load_predictor(force_retrain=False):
    predictor = WorldCupPredictor()
    predictor.load_and_fit()
    predictor.calibrate()
    return predictor
