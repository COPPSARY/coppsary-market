import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

API_KEY = os.environ.get("FOOTBALL_API_KEY", "ft_cmarket_667754284d1a8d2605cc3cca2877b1362cc2de1c")
BASE_URL = os.environ.get("FOOTBALL_API_BASE", "https://api.kickoffapi.com")

WC_LEAGUE_ID = int(os.environ.get("WC_LEAGUE_ID", "1"))
WC_SEASON = int(os.environ.get("WC_SEASON", "2026"))


_HEADERS = {
    "x-api-key": API_KEY,
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
}


def _fetch(path: str, params: dict | None = None) -> dict:
    url = f"{BASE_URL}{path}"
    if params:
        qs = []
        for k, v in params.items():
            if v is not None and v != "":
                qs.append(f"{k}={urllib.parse.quote(str(v))}")
        if qs:
            url = f"{url}?{'&'.join(qs)}"
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode())


def get_live_fixtures(league: int | None = None) -> list[dict]:
    params = {"live": "all"}
    if league is not None:
        params["league"] = league
    data = _fetch("/api/v1/fixtures", params)
    return data.get("data", data.get("response", []))


def get_today_fixtures(league: int | None = None) -> list[dict]:
    params = {"date": datetime.now().strftime("%Y-%m-%d")}
    if league is not None:
        params["league"] = league
    data = _fetch("/api/v1/fixtures", params)
    return data.get("data", data.get("response", []))


def get_recent_fixtures(days: int = 3, league: int | None = None) -> list[dict]:
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    params = {"from": from_date, "to": to_date}
    if league is not None:
        params["league"] = league
    data = _fetch("/api/v1/fixtures", params)
    return data.get("data", data.get("response", []))


def get_upcoming_fixtures(days: int = 5, league: int | None = None) -> list[dict]:
    from_date = datetime.now().strftime("%Y-%m-%d")
    to_date = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")
    params = {"from": from_date, "to": to_date}
    if league is not None:
        params["league"] = league
    data = _fetch("/api/v1/fixtures", params)
    return data.get("data", data.get("response", []))


def get_fixture_by_id(fixture_id: int) -> dict | None:
    data = _fetch("/api/v1/fixtures", {"id": fixture_id})
    items = data.get("data", data.get("response", []))
    return items[0] if items else None


def get_predictions(fixture_id: int) -> dict | None:
    data = _fetch("/api/v1/predictions", {"fixture": fixture_id})
    items = data.get("data", data.get("response", []))
    return items[0] if items else None


def get_standings(league: int, season: int) -> list[dict]:
    data = _fetch("/api/v1/standings", {"league": league, "season": season})
    return data.get("data", data.get("response", []))

def get_account_status() -> dict:
    return _fetch("/api/v1/account/status")
