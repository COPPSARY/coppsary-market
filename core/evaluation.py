import json
import math
import numpy as np
import pandas as pd
from pathlib import Path

def log_loss(y_true, y_pred, eps=1e-15):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred))

def brier_score_multi(y_true, y_pred):
    n = len(y_true)
    return np.mean(np.sum((y_pred - np.eye(y_pred.shape[1])[y_true]) ** 2, axis=1))

def rps(y_true, y_pred, max_goals=8):
    rps_total = 0
    for i in range(len(y_true)):
        cum_true = np.cumsum(y_true[i])
        cum_pred = np.cumsum(y_pred[i])
        rps_total += np.mean((cum_true - cum_pred) ** 2)
    return rps_total / len(y_true)

def calibrate_ou_thresholds(results_path="data/wc2026_results.json", predictions_fn=None):
    """
    Find the optimal probability threshold for each O/U line by testing
    against known results. Returns dict like {"over15": 0.50, "over25": 0.45, ...}
    """
    path = Path(__file__).parent.parent / results_path
    if not path.exists():
        return {"over15": 0.5, "over25": 0.5, "over35": 0.5}
    with open(path) as f:
        results = json.load(f)

    probs = {k: [] for k in ["over15", "over25", "over35"]}
    total_goals = []
    for m in results:
        if predictions_fn:
            p = predictions_fn(m["home"], m["away"])
        else:
            p = {"over15": 0.5, "over25": 0.5, "over35": 0.25}
        for k in probs:
            if p.get(k) is not None:
                probs[k].append(p[k])
        total_goals.append(m["home_score"] + m["away_score"])

    thresholds = {}
    for k, cond in [("over15", lambda g: g >= 2), ("over25", lambda g: g >= 3), ("over35", lambda g: g >= 4)]:
        vals = probs[k]
        if not vals:
            thresholds[k] = 0.5
            continue
        best = max(
            (sum(1 for i, v in enumerate(vals) if (v > t) == cond(total_goals[i])) / len(vals), t)
            for t in [i / 100 for i in range(5, 96)]
        )
        thresholds[k] = round(best[1], 2)
    return thresholds

def evaluate_predictions(predictions_df, outcomes_df, ou_thresholds=None):
    results = {}
    pred_cols = ["homeWin", "draw", "awayWin"]
    out_cols = ["home_win", "draw", "away_win"]
    y_pred = predictions_df[pred_cols].values
    y_true = outcomes_df[out_cols].values
    y_class = np.argmax(y_true, axis=1)
    acc = np.mean(np.argmax(y_pred, axis=1) == y_class)
    ll = log_loss(y_class, y_pred)
    bs = brier_score_multi(y_class, y_pred)
    results = {
        "accuracy": round(acc, 4),
        "log_loss": round(ll, 4),
        "brier_score": round(bs, 4),
        "n_predictions": len(predictions_df),
    }
    if "over25" in predictions_df.columns and "total_goals" in outcomes_df.columns:
        thresh = (ou_thresholds or {}).get("over25", 0.5)
        over_pred = (predictions_df["over25"] > thresh).astype(int).values
        over_actual = (outcomes_df["total_goals"] >= 3).astype(int).values
        over_acc = np.mean(over_pred == over_actual)
        results["over25_accuracy"] = round(over_acc, 4)
        results["over25_threshold"] = thresh
    return results

def rank_predictions(predictions):
    ranked = []
    for m, p in predictions.items():
        max_prob = max(p["homeWin"], p["draw"], p["awayWin"])
        std = np.std([p["homeWin"], p["draw"], p["awayWin"]])
        ranked.append({**p, "match": m, "max_prob": max_prob, "std": std,
                       "expected_total": p["expectedGoalsHome"] + p["expectedGoalsAway"]})
    ranked.sort(key=lambda x: x["max_prob"], reverse=True)
    return {
        "highest_confidence": ranked[:3] if len(ranked) >= 3 else ranked,
        "lowest_confidence": ranked[-3:] if len(ranked) >= 3 else ranked,
        "biggest_upset_risk": [r for r in ranked if r["awayWin"] > r["homeWin"] and r["awayWin"] > r["draw"]][:3],
        "strongest_favorite": [r for r in ranked if r["homeWin"] > r["draw"] and r["homeWin"] > r["awayWin"]][:3],
        "highest_scoring": sorted(ranked, key=lambda x: -x["expected_total"])[:3],
        "lowest_scoring": sorted(ranked, key=lambda x: x["expected_total"])[:3],
    }
