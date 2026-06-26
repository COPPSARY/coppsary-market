import pandas as pd
import xgboost as xgb

class XGBPredictor:
    def __init__(self):
        self.model_hw = None
        self.model_draw = None
        self.model_aw = None
        self.model_hg = None
        self.model_ag = None
        self._fitted = False

    def fit(self, features_df):
        cols = [c for c in features_df.columns if c not in
                ["home_score", "away_score", "total_goals", "goal_diff",
                 "home_win", "draw", "away_win"]]
        X = features_df[cols].fillna(0)
        y_hw = features_df["home_win"].values
        y_draw = features_df["draw"].values
        y_aw = features_df["away_win"].values
        y_hg = features_df["home_score"].values
        y_ag = features_df["away_score"].values

        self.model_hw = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                           subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
        self.model_hw.fit(X, y_hw)
        self.model_draw = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                              subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
        self.model_draw.fit(X, y_draw)
        self.model_aw = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                           subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
        self.model_aw.fit(X, y_aw)
        self.model_hg = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1,
                                          subsample=0.8, colsample_bytree=0.8, random_state=42,
                                          objective="count:poisson", verbosity=0)
        self.model_hg.fit(X, y_hg)
        self.model_ag = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1,
                                          subsample=0.8, colsample_bytree=0.8, random_state=42,
                                          objective="count:poisson", verbosity=0)
        self.model_ag.fit(X, y_ag)
        self._fitted = True
        self._cols = cols
        return self

    def predict(self, features_dict):
        if not self._fitted:
            return None
        row = {c: features_dict.get(c, 0) for c in self._cols}
        X = pd.DataFrame([row])[self._cols].fillna(0)
        hw = float(self.model_hw.predict_proba(X)[0, 1])
        dr = float(self.model_draw.predict_proba(X)[0, 1])
        aw = float(self.model_aw.predict_proba(X)[0, 1])
        hg = float(self.model_hg.predict(X)[0])
        ag = float(self.model_ag.predict(X)[0])
        total = hw + dr + aw
        if total > 0:
            hw /= total; dr /= total; aw /= total
        return {
            "homeWin": round(hw, 4), "draw": round(dr, 4), "awayWin": round(aw, 4),
            "expectedGoalsHome": round(hg, 4), "expectedGoalsAway": round(ag, 4),
            "from": "xgboost",
        }

    def feature_importance(self):
        if not self._fitted or self.model_hw is None:
            return {}
        imp = pd.DataFrame({
            "feature": self._cols,
            "importance": self.model_hw.feature_importances_,
        }).sort_values("importance", ascending=False)
        return imp.head(15).to_dict("records")


class LightGBMPredictor:
    def __init__(self):
        self.model_hw = None
        self.model_draw = None
        self.model_aw = None
        self.model_hg = None
        self.model_ag = None
        self._fitted = False

    def fit(self, features_df):
        import lightgbm as lgb
        cols = [c for c in features_df.columns if c not in
                ["home_score", "away_score", "total_goals", "goal_diff",
                 "home_win", "draw", "away_win"]]
        X = features_df[cols].fillna(0)
        y_hw = features_df["home_win"].values
        y_draw = features_df["draw"].values
        y_aw = features_df["away_win"].values
        y_hg = features_df["home_score"].values
        y_ag = features_df["away_score"].values

        self.model_hw = lgb.LGBMClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                            subsample=0.8, colsample_bytree=0.8, random_state=42,
                                            verbose=-1)
        self.model_hw.fit(X, y_hw)
        self.model_draw = lgb.LGBMClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                              subsample=0.8, colsample_bytree=0.8, random_state=42,
                                              verbose=-1)
        self.model_draw.fit(X, y_draw)
        self.model_aw = lgb.LGBMClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                            subsample=0.8, colsample_bytree=0.8, random_state=42,
                                            verbose=-1)
        self.model_aw.fit(X, y_aw)
        self.model_hg = lgb.LGBMRegressor(n_estimators=100, max_depth=3, learning_rate=0.1,
                                            subsample=0.8, colsample_bytree=0.8, random_state=42,
                                            verbose=-1)
        self.model_hg.fit(X, y_hg)
        self.model_ag = lgb.LGBMRegressor(n_estimators=100, max_depth=3, learning_rate=0.1,
                                            subsample=0.8, colsample_bytree=0.8, random_state=42,
                                            verbose=-1)
        self.model_ag.fit(X, y_ag)
        self._fitted = True
        self._cols = cols
        return self

    def predict(self, features_dict):
        if not self._fitted:
            return None
        row = {c: features_dict.get(c, 0) for c in self._cols}
        X = pd.DataFrame([row])[self._cols].fillna(0)
        hw = float(self.model_hw.predict_proba(X)[0, 1])
        dr = float(self.model_draw.predict_proba(X)[0, 1])
        aw = float(self.model_aw.predict_proba(X)[0, 1])
        hg = float(self.model_hg.predict(X)[0])
        ag = float(self.model_ag.predict(X)[0])
        total = hw + dr + aw
        if total > 0:
            hw /= total; dr /= total; aw /= total
        return {
            "homeWin": round(hw, 4), "draw": round(dr, 4), "awayWin": round(aw, 4),
            "expectedGoalsHome": round(hg, 4), "expectedGoalsAway": round(ag, 4),
            "from": "lightgbm",
        }

    def feature_importance(self):
        if not self._fitted or self.model_hw is None:
            return {}
        imp = pd.DataFrame({
            "feature": self._cols,
            "importance": self.model_hw.feature_importances_,
        }).sort_values("importance", ascending=False)
        return imp.head(15).to_dict("records")
