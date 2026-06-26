#!/usr/bin/env python3
"""
Data ingestion module for fetching match results from external APIs.

Supports multiple data sources:
  1. Football-data.org API
  2. OpenLigaDB (free, no API key needed for some endpoints)
  3. Local CSV/JSON import

Usage:
  python scripts/data_ingestion.py --source football-data --api-key KEY
  python scripts/data_ingestion.py --source csv --file matches.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_PATH = DATA_DIR / "wc2026_results.json"
HISTORICAL_PATH = DATA_DIR / "matches_1930_2022.csv"


def import_from_csv(filepath: str) -> list:
    """Import match results from a CSV file with columns:
    home, away, home_score, away_score, date (optional)"""
    rows = []
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entry = {
                "home": row.get("home") or row.get("home_team", ""),
                "away": row.get("away") or row.get("away_team", ""),
                "home_score": int(row.get("home_score", row.get("home_score", 0))),
                "away_score": int(row.get("away_score", row.get("away_score", 0))),
                "date": row.get("date", "2026-01-01"),
            }
            if entry["home"] and entry["away"]:
                rows.append(entry)
    return rows


def import_from_json(filepath: str) -> list:
    """Import match results from a JSON file (array of {home, away, home_score, away_score})."""
    with open(filepath) as f:
        return json.load(f)


def save_results(results: list, append: bool = True):
    if append and RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            existing = json.load(f)
        existing_ids = {(m["home"], m["away"]) for m in existing}
        new_count = 0
        for m in results:
            key = (m["home"], m["away"])
            if key not in existing_ids:
                existing_ids.add(key)
                existing.append(m)
                new_count += 1
        results = existing
        print(f"Appended {new_count} new results")
    else:
        print(f"Writing {len(results)} results (overwriting)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} results to {RESULTS_PATH}")


def fetch_football_data(api_key: str, competition_id: int = 2000) -> list:
    """Fetch fixtures from football-data.org API (FIFA World Cup = 2000)."""
    import urllib.request
    url = f"https://api.football-data.org/v4/competitions/{competition_id}/matches"
    req = urllib.request.Request(url, headers={"X-Auth-Token": api_key})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
    results = []
    for match in data.get("matches", []):
        if match["status"] == "FINISHED":
            results.append({
                "home": match["homeTeam"]["shortName"] or match["homeTeam"]["name"],
                "away": match["awayTeam"]["shortName"] or match["awayTeam"]["name"],
                "home_score": match["score"]["fullTime"]["home"],
                "away_score": match["score"]["fullTime"]["away"],
                "date": match["utcDate"][:10],
            })
    return results


def main():
    parser = argparse.ArgumentParser(description="FIFA Prediction Data Ingestion")
    parser.add_argument("--source", choices=["csv", "json", "football-data"], default="json")
    parser.add_argument("--file", type=str, help="Path to CSV or JSON file")
    parser.add_argument("--api-key", type=str, help="API key for football-data.org")
    parser.add_argument("--no-append", action="store_true", help="Overwrite instead of append")
    args = parser.parse_args()

    results = []
    if args.source == "csv":
        if not args.file:
            print("Error: --file required for CSV source")
            sys.exit(1)
        results = import_from_csv(args.file)
    elif args.source == "json":
        if not args.file:
            print("Error: --file required for JSON source")
            sys.exit(1)
        results = import_from_json(args.file)
    elif args.source == "football-data":
        if not args.api_key:
            print("Error: --api-key required for football-data.org")
            sys.exit(1)
        results = fetch_football_data(args.api_key)
    else:
        print(f"Unknown source: {args.source}")
        sys.exit(1)

    if not results:
        print("No results found to import")
        return

    save_results(results, append=not args.no_append)
    print(f"Ingested {len(results)} match results")

    if args.source == "football-data":
        print("\nTip: Run retrain_pipeline.py to retrain models with new data:")
        print("  python scripts/retrain_pipeline.py")


if __name__ == "__main__":
    main()
