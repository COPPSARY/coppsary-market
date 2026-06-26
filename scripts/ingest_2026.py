#!/usr/bin/env python3
"""Ingest 2026 World Cup results into a JSON file for the predictor."""
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT = DATA_DIR / "wc2026_results.json"

RESULTS_2026 = [
    {"home": "Mexico", "away": "South Africa", "home_score": 2, "away_score": 0, "date": "2026-06-11"},
    {"home": "Korea Republic", "away": "Czechia", "home_score": 2, "away_score": 1, "date": "2026-06-11"},
    {"home": "Czechia", "away": "South Africa", "home_score": 1, "away_score": 1, "date": "2026-06-16"},
    {"home": "Mexico", "away": "Korea Republic", "home_score": 1, "away_score": 0, "date": "2026-06-16"},
    {"home": "Mexico", "away": "Czechia", "home_score": 3, "away_score": 0, "date": "2026-06-21"},
    {"home": "South Africa", "away": "Korea Republic", "home_score": 1, "away_score": 0, "date": "2026-06-21"},
    {"home": "Canada", "away": "Bosnia and Herzegovina", "home_score": 1, "away_score": 1, "date": "2026-06-12"},
    {"home": "Qatar", "away": "Switzerland", "home_score": 1, "away_score": 1, "date": "2026-06-12"},
    {"home": "Switzerland", "away": "Bosnia and Herzegovina", "home_score": 4, "away_score": 1, "date": "2026-06-17"},
    {"home": "Canada", "away": "Qatar", "home_score": 6, "away_score": 0, "date": "2026-06-17"},
    {"home": "Switzerland", "away": "Canada", "home_score": 2, "away_score": 1, "date": "2026-06-22"},
    {"home": "Bosnia and Herzegovina", "away": "Qatar", "home_score": 3, "away_score": 1, "date": "2026-06-22"},
    {"home": "Brazil", "away": "Morocco", "home_score": 1, "away_score": 1, "date": "2026-06-13"},
    {"home": "Haiti", "away": "Scotland", "home_score": 0, "away_score": 1, "date": "2026-06-13"},
    {"home": "Scotland", "away": "Morocco", "home_score": 0, "away_score": 1, "date": "2026-06-18"},
    {"home": "Brazil", "away": "Haiti", "home_score": 3, "away_score": 0, "date": "2026-06-18"},
    {"home": "Scotland", "away": "Brazil", "home_score": 0, "away_score": 3, "date": "2026-06-23"},
    {"home": "Morocco", "away": "Haiti", "home_score": 4, "away_score": 2, "date": "2026-06-23"},
    {"home": "USA", "away": "Paraguay", "home_score": 4, "away_score": 1, "date": "2026-06-12"},
    {"home": "Australia", "away": "Türkiye", "home_score": 2, "away_score": 0, "date": "2026-06-12"},
    {"home": "USA", "away": "Australia", "home_score": 2, "away_score": 0, "date": "2026-06-17"},
    {"home": "Türkiye", "away": "Paraguay", "home_score": 0, "away_score": 1, "date": "2026-06-17"},
    {"home": "Germany", "away": "Curaçao", "home_score": 7, "away_score": 1, "date": "2026-06-14"},
    {"home": "Côte d'Ivoire", "away": "Ecuador", "home_score": 1, "away_score": 0, "date": "2026-06-14"},
    {"home": "Germany", "away": "Côte d'Ivoire", "home_score": 2, "away_score": 1, "date": "2026-06-19"},
    {"home": "Ecuador", "away": "Curaçao", "home_score": 0, "away_score": 0, "date": "2026-06-19"},
    {"home": "Netherlands", "away": "Japan", "home_score": 2, "away_score": 2, "date": "2026-06-13"},
    {"home": "Sweden", "away": "Tunisia", "home_score": 5, "away_score": 1, "date": "2026-06-13"},
    {"home": "Netherlands", "away": "Sweden", "home_score": 5, "away_score": 1, "date": "2026-06-18"},
    {"home": "Tunisia", "away": "Japan", "home_score": 0, "away_score": 4, "date": "2026-06-18"},
    {"home": "Belgium", "away": "Egypt", "home_score": 1, "away_score": 1, "date": "2026-06-14"},
    {"home": "IR Iran", "away": "New Zealand", "home_score": 2, "away_score": 2, "date": "2026-06-14"},
    {"home": "Belgium", "away": "IR Iran", "home_score": 0, "away_score": 0, "date": "2026-06-19"},
    {"home": "New Zealand", "away": "Egypt", "home_score": 1, "away_score": 3, "date": "2026-06-19"},
    {"home": "Spain", "away": "Cabo Verde", "home_score": 0, "away_score": 0, "date": "2026-06-15"},
    {"home": "Saudi Arabia", "away": "Uruguay", "home_score": 1, "away_score": 1, "date": "2026-06-15"},
    {"home": "Spain", "away": "Saudi Arabia", "home_score": 4, "away_score": 0, "date": "2026-06-20"},
    {"home": "Uruguay", "away": "Cabo Verde", "home_score": 2, "away_score": 2, "date": "2026-06-20"},
    {"home": "France", "away": "Senegal", "home_score": 3, "away_score": 1, "date": "2026-06-15"},
    {"home": "Norway", "away": "Iraq", "home_score": 4, "away_score": 1, "date": "2026-06-15"},
    {"home": "France", "away": "Iraq", "home_score": 3, "away_score": 0, "date": "2026-06-20"},
    {"home": "Norway", "away": "Senegal", "home_score": 3, "away_score": 2, "date": "2026-06-20"},
    {"home": "Argentina", "away": "Algeria", "home_score": 3, "away_score": 0, "date": "2026-06-13"},
    {"home": "Austria", "away": "Jordan", "home_score": 3, "away_score": 1, "date": "2026-06-13"},
    {"home": "Argentina", "away": "Austria", "home_score": 2, "away_score": 0, "date": "2026-06-18"},
    {"home": "Jordan", "away": "Algeria", "home_score": 1, "away_score": 2, "date": "2026-06-18"},
    {"home": "Portugal", "away": "Congo DR", "home_score": 1, "away_score": 1, "date": "2026-06-14"},
    {"home": "Colombia", "away": "Uzbekistan", "home_score": 3, "away_score": 1, "date": "2026-06-14"},
    {"home": "Portugal", "away": "Uzbekistan", "home_score": 5, "away_score": 0, "date": "2026-06-19"},
    {"home": "Colombia", "away": "Congo DR", "home_score": 1, "away_score": 0, "date": "2026-06-19"},
    {"home": "England", "away": "Croatia", "home_score": 4, "away_score": 2, "date": "2026-06-12"},
    {"home": "Ghana", "away": "Panama", "home_score": 1, "away_score": 0, "date": "2026-06-12"},
    {"home": "England", "away": "Ghana", "home_score": 0, "away_score": 0, "date": "2026-06-17"},
    {"home": "Croatia", "away": "Panama", "home_score": 1, "away_score": 0, "date": "2026-06-17"},
]

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(RESULTS_2026, f, indent=2)
    print(f"Ingested {len(RESULTS_2026)} 2026 World Cup results to {OUTPUT}")

if __name__ == "__main__":
    main()
