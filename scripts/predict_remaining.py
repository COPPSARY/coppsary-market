#!/usr/bin/env python3
"""Predict all remaining 2026 World Cup group stage fixtures."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.predictor import WorldCupPredictor
from core.simulation import REMAINING_FIXTURES
from core.evaluation import rank_predictions

def main():
    print("=" * 60)
    print("FIFA WORLD CUP 2026 — REMAINING FIXTURE PREDICTIONS")
    print("=" * 60)

    print("\nLoading data and training models (this may take a moment)...")
    predictor = WorldCupPredictor()
    predictor.load_and_fit()

    print("\nGenerating predictions for remaining fixtures...\n")
    predictions = {}
    for group, home, away in REMAINING_FIXTURES:
        pred = predictor.predict_match(home, away)
        predictions[f"{home} vs {away}"] = pred
        top_scores = sorted(pred.get("scoreProbs", {}).items(), key=lambda x: -x[1])[:5]

        print(f"[Group {group}] {home} vs {away}")
        print(f"  {home} Win: {pred['homeWin']:.1%} | Draw: {pred['draw']:.1%} | {away} Win: {pred['awayWin']:.1%}")
        print(f"  Expected: {pred['expectedGoalsHome']:.2f} - {pred['expectedGoalsAway']:.2f}")
        print(f"  Most Likely: {pred['mostLikelyScore']}")
        print(f"  O0.5: {pred['over05']:.0%} | O1.5: {pred['over15']:.0%} | O2.5: {pred['over25']:.0%} | O3.5: {pred['over35']:.0%}")
        print(f"  BTTS Yes: {pred['bttsYes']:.0%} | CS {home}: {pred['cleanSheetHome']:.0%} | CS {away}: {pred['cleanSheetAway']:.0%}")
        print(f"  Confidence: {pred['confidence']}/100")
        print(f"  Top scores: {', '.join(f'{s} ({p:.1%})' for s, p in top_scores)}")
        print()

    analysis = rank_predictions(predictions)

    print("=" * 60)
    print("SELF-EVALUATION & ANALYSIS")
    print("=" * 60)

    print("\nHighest Confidence Picks:")
    for m in analysis["highest_confidence"]:
        fav = max(m["homeWin"], m["draw"], m["awayWin"])
        label = ["Home", "Draw", "Away"][[m["homeWin"], m["draw"], m["awayWin"]].index(fav)]
        print(f"  {m['match']}: {label} at {fav:.1%} (conf: {m['confidence']})")

    print("\nBiggest Upset Risks (Away favored):")
    for m in analysis["biggest_upset_risk"]:
        print(f"  {m['match']}: Away {m['awayWin']:.1%} vs Home {m['homeWin']:.1%}")

    print("\nStrongest Favorites:")
    for m in analysis["strongest_favorite"]:
        print(f"  {m['match']}: Home wins {m['homeWin']:.1%}")

    print("\nHighest Scoring Matches:")
    for m in analysis["highest_scoring"]:
        print(f"  {m['match']}: {m['expectedGoalsHome']:.2f} - {m['expectedGoalsAway']:.2f} (total: {m['expected_total']:.2f})")

    print("\nLowest Scoring Matches:")
    for m in analysis["lowest_scoring"]:
        print(f"  {m['match']}: {m['expectedGoalsHome']:.2f} - {m['expectedGoalsAway']:.2f} (total: {m['expected_total']:.2f})")

    output_path = Path(__file__).parent.parent / "data" / "predictions_2026.json"
    with open(output_path, "w") as f:
        json.dump(predictions, f, indent=2, default=str)
    print(f"\n\nFull predictions saved to {output_path}")

if __name__ == "__main__":
    main()
