#!/usr/bin/env python3
"""
Background model retraining and daily data ingestion pipeline.

Can be run as a cron job or systemd timer:
  0 6 * * * cd /home/sou/Desktop/FIFA-PREDICTION && python scripts/retrain_pipeline.py

Or run as a standalone process with --watch and --interval:
  python scripts/retrain_pipeline.py --watch --interval 3600
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.predictor import WorldCupPredictor
from core.simulation import REMAINING_FIXTURES
from core.evaluation import rank_predictions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("retrain_pipeline")

DATA_DIR = Path(__file__).parent.parent / "data"
PREDICTIONS_PATH = DATA_DIR / "predictions_2026.json"
RESULTS_PATH = DATA_DIR / "wc2026_results.json"


def retrain():
    logger.info("Starting model retraining...")
    start = time.time()
    try:
        predictor = WorldCupPredictor()
        predictor.load_and_fit(include_2026=True)
        elapsed = time.time() - start
        logger.info(f"Retraining complete in {elapsed:.1f}s")
        logger.info(f"Models: {len(predictor.ensemble.models)} ensemble members")
        logger.info(f"Teams: {len(predictor.elo.ratings)}")
        return predictor
    except Exception as e:
        logger.error(f"Retraining failed: {e}")
        return None


def generate_predictions(predictor):
    logger.info("Generating predictions for remaining fixtures...")
    start = time.time()
    try:
        predictions = {}
        for group, home, away in REMAINING_FIXTURES:
            pred = predictor.predict_match(home, away)
            pred["group"] = group
            predictions[f"{home} vs {away}"] = pred
        analysis = rank_predictions(predictions)
        elapsed = time.time() - start
        logger.info(f"Predictions generated in {elapsed:.1f}s ({len(predictions)} fixtures)")

        output = {
            "generated_at": datetime.now().isoformat(),
            "predictions": predictions,
            "analysis": analysis,
        }
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(PREDICTIONS_PATH, "w") as f:
            json.dump(output, f, indent=2, default=str)
        logger.info(f"Predictions saved to {PREDICTIONS_PATH}")

        logger.info(f"Highest confidence: {analysis['highest_confidence'][0]['match'] if analysis['highest_confidence'] else 'N/A'}")
        logger.info(f"Biggest upset risk: {analysis['biggest_upset_risk'][0]['match'] if analysis['biggest_upset_risk'] else 'N/A'}")
        return output
    except Exception as e:
        logger.error(f"Prediction generation failed: {e}")
        return None


def ingest_new_results(results_file: str = None):
    if results_file and Path(results_file).exists():
        with open(results_file) as f:
            new_results = json.load(f)
    else:
        return False

    existing = []
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            existing = json.load(f)

    existing_ids = {(m["home"], m["away"]) for m in existing}
    added = 0
    for match in new_results:
        key = (match["home"], match["away"])
        if key not in existing_ids:
            existing_ids.add(key)
            existing.append(match)
            added += 1

    if added > 0:
        with open(RESULTS_PATH, "w") as f:
            json.dump(existing, f, indent=2)
        logger.info(f"Ingested {added} new results into {RESULTS_PATH}")
    else:
        logger.info("No new results to ingest")

    return added > 0


def run_pipeline(retrain_flag=True, ingest_file=None):
    if ingest_file:
        new_data = ingest_new_results(ingest_file)
    else:
        new_data = False

    if retrain_flag or new_data:
        predictor = retrain()
        if predictor:
            generate_predictions(predictor)
            return predictor
    else:
        logger.info("No new data — retraining skipped")
    return None


def main():
    parser = argparse.ArgumentParser(description="FIFA Prediction Retraining Pipeline")
    parser.add_argument("--watch", action="store_true", help="Run continuously in watch mode")
    parser.add_argument("--interval", type=int, default=3600, help="Watch interval in seconds (default: 3600)")
    parser.add_argument("--ingest", type=str, help="JSON file with new results to ingest")
    parser.add_argument("--no-retrain", action="store_true", help="Skip retraining (predictions only)")
    args = parser.parse_args()

    if args.watch:
        logger.info(f"Starting watch mode — retraining every {args.interval}s")
        while True:
            try:
                run_pipeline(retrain_flag=not args.no_retrain, ingest_file=args.ingest)
            except Exception as e:
                logger.error(f"Pipeline cycle failed: {e}")
            logger.info(f"Sleeping for {args.interval}s...")
            time.sleep(args.interval)
    else:
        run_pipeline(retrain_flag=not args.no_retrain, ingest_file=args.ingest)


if __name__ == "__main__":
    main()
