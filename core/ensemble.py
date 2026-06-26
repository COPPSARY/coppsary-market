import numpy as np

class EnsemblePredictor:
    def __init__(self):
        self.models = {}
        self.weights = {}
        self._fitted = False

    def add_model(self, name, predictor, weight=1.0):
        self.models[name] = predictor
        self.weights[name] = weight

    def predict_match(self, home, away, max_goals=8, model_features=None):
        results = {}
        for name, model in self.models.items():
            try:
                if hasattr(model, "predict_match"):
                    r = model.predict_match(home, away, max_goals)
                elif hasattr(model, "predict"):
                    feats = (model_features or {}).get(
                        name, {"elo_home": 1500, "elo_away": 1500, "elo_diff": 0}
                    )
                    r = model.predict(feats)
                    if r is None:
                        continue
                else:
                    continue
                results[name] = r
            except Exception:
                continue

        if not results:
            return self._default_prediction()

        total_w = sum(self.weights.get(n, 1.0) for n in results)
        hw = sum(r.get("homeWin", 0.4) * self.weights.get(n, 1.0) for n, r in results.items()) / total_w
        dr = sum(r.get("draw", 0.2) * self.weights.get(n, 1.0) for n, r in results.items()) / total_w
        aw = sum(r.get("awayWin", 0.4) * self.weights.get(n, 1.0) for n, r in results.items()) / total_w
        egh = sum(r.get("expectedGoalsHome", 1.2) * self.weights.get(n, 1.0) for n, r in results.items()) / total_w
        ega = sum(r.get("expectedGoalsAway", 1.2) * self.weights.get(n, 1.0) for n, r in results.items()) / total_w
        total = hw + dr + aw
        if total > 0:
            hw /= total; dr /= total; aw /= total

        from scipy.stats import poisson
        score_probs = {}
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                sp = 0.0
                for n, r in results.items():
                    sp += r.get("scoreProbs", {}).get(f"{i}-{j}", poisson.pmf(i, egh) * poisson.pmf(j, ega)) * self.weights.get(n, 1.0)
                score_probs[f"{i}-{j}"] = sp / total_w
        total_sp = sum(score_probs.values())
        if total_sp > 0:
            for k in score_probs:
                score_probs[k] /= total_sp

        most_likely = max(score_probs, key=score_probs.get) if score_probs else "1-1"

        result = {
            "homeWin": round(hw, 4),
            "draw": round(dr, 4),
            "awayWin": round(aw, 4),
            "expectedGoalsHome": round(egh, 4),
            "expectedGoalsAway": round(ega, 4),
            "mostLikelyScore": most_likely,
            "scoreProbs": dict(sorted(score_probs.items(), key=lambda x: -x[1])[:10]),
            "modelDetails": results,
        }
        result.update(self._derive_probs(egh, ega, result))
        return result

    def _derive_probs(self, egh, ega, pred):
        from scipy.stats import poisson
        total_g = egh + ega
        total_g = max(total_g, 0.01)
        over05 = 1 - poisson.pmf(0, egh) * poisson.pmf(0, ega)
        under15 = poisson.pmf(0, egh) * poisson.pmf(0, ega) + \
                  poisson.pmf(0, egh) * poisson.pmf(1, ega) + \
                  poisson.pmf(1, egh) * poisson.pmf(0, ega)
        over15 = 1 - under15
        under25 = under15 + \
                  poisson.pmf(0, egh) * poisson.pmf(2, ega) + \
                  poisson.pmf(1, egh) * poisson.pmf(1, ega) + \
                  poisson.pmf(2, egh) * poisson.pmf(0, ega)
        over25 = 1 - under25
        under35 = under25 + \
                  poisson.pmf(0, egh) * poisson.pmf(3, ega) + \
                  poisson.pmf(1, egh) * poisson.pmf(2, ega) + \
                  poisson.pmf(2, egh) * poisson.pmf(1, ega) + \
                  poisson.pmf(3, egh) * poisson.pmf(0, ega)
        over35 = 1 - under35
        under45 = under35 + \
                  poisson.pmf(0, egh) * poisson.pmf(4, ega) + \
                  poisson.pmf(1, egh) * poisson.pmf(3, ega) + \
                  poisson.pmf(2, egh) * poisson.pmf(2, ega) + \
                  poisson.pmf(3, egh) * poisson.pmf(1, ega) + \
                  poisson.pmf(4, egh) * poisson.pmf(0, ega)
        over45 = 1 - under45

        btts_yes = (1 - poisson.pmf(0, egh)) * (1 - poisson.pmf(0, ega))
        cs_h = poisson.pmf(0, ega)
        cs_a = poisson.pmf(0, egh)

        hw, dr, aw = pred["homeWin"], pred["draw"], pred["awayWin"]
        max_p = max(hw, dr, aw)
        confidence = int(min(max_p * 100 + 20, 99))

        return {
            "over05": round(over05, 4),
            "over15": round(over15, 4),
            "over25": round(over25, 4),
            "over35": round(over35, 4),
            "over45": round(over45, 4),
            "under15": round(under15, 4),
            "under25": round(under25, 4),
            "under35": round(under35, 4),
            "under45": round(under45, 4),
            "bttsYes": round(btts_yes, 4),
            "bttsNo": round(1 - btts_yes, 4),
            "cleanSheetHome": round(cs_h, 4),
            "cleanSheetAway": round(cs_a, 4),
            "confidence": confidence,
        }

    def _default_prediction(self):
        return {
            "homeWin": 0.4, "draw": 0.25, "awayWin": 0.35,
            "expectedGoalsHome": 1.2, "expectedGoalsAway": 1.0,
            "mostLikelyScore": "1-1",
            "scoreProbs": {},
            "over05": 0.85, "over15": 0.65, "over25": 0.45, "over35": 0.25, "over45": 0.12,
            "under15": 0.35, "under25": 0.55, "under35": 0.75, "under45": 0.88,
            "bttsYes": 0.50, "bttsNo": 0.50,
            "cleanSheetHome": 0.35, "cleanSheetAway": 0.22,
            "confidence": 50,
        }

    def get_model_details(self):
        return {n: {"weight": w} for n, w in self.weights.items()}
