"""Real match results for a whole season, normalised into one season-agnostic shape.

The predictor (ratings.py) and its validation harness (backtest.py) both need every official match
of a season in time order, with the six teams, the two scores and whatever per-component numbers
the season's score breakdown carries. Two public sources provide that:

  * Statbotics (`api.statbotics.io/v3/matches`, no key) -- results *and* Statbotics' own pre-match
    prediction for every match, which is the baseline we have to beat. Paginated, ~20 requests per
    season.
  * The Blue Alliance (`/event/<key>/matches`, needs TBA_API_KEY) -- the authoritative results with
    the full score breakdown. One request per event.

Nothing here knows what game is being played. A "component" is any numeric field of an alliance's
result (auto points, fuel counted, tower points...), discovered from the data, so next season's
game is picked up with no code change. Booleans (ranking-point flags) are kept as 0/1.

Every download is cached as JSON under `data/cache/` so a backtest re-runs offline in seconds.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
STATBOTICS = "https://api.statbotics.io/v3"
TBA = "https://www.thebluealliance.com/api/v3"
LEVELS = ("qm", "ef", "qf", "sf", "f")
USER_AGENT = "tengen-strategy/1.0 (FRC scouting research)"


# --------------------------------------------------------------------------- normalisation

def _team(value) -> int | None:
    if isinstance(value, int):
        return value
    text = str(value or "")
    if text.startswith("frc"):
        text = text[3:]
    return int(text) if text.isdigit() else None


def _numeric_fields(prefix: str, result: dict) -> dict[str, float]:
    """Every numeric field of one alliance in a Statbotics result (`red_auto_fuel` -> `auto_fuel`)."""
    out: dict[str, float] = {}
    for key, value in result.items():
        if not key.startswith(prefix):
            continue
        name = key[len(prefix):]
        if isinstance(value, bool):
            out[name] = 1.0 if value else 0.0
        elif isinstance(value, (int, float)):
            out[name] = float(value)
    return out


def _flatten(prefix: str, value, out: dict[str, float]) -> None:
    if isinstance(value, bool):
        out[prefix] = 1.0 if value else 0.0
    elif isinstance(value, (int, float)):
        out[prefix] = float(value)
    elif isinstance(value, dict):
        for key, inner in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), inner, out)


def match_sort_key(match: dict):
    """Chronological order: actual time when known, else event start + level + number."""
    level = LEVELS.index(match["comp_level"]) if match.get("comp_level") in LEVELS else 9
    return (match.get("time") or 0, match.get("event") or "", level,
            match.get("set_number") or 0, match.get("match_number") or 0)


def from_statbotics(raw: dict) -> dict | None:
    """One Statbotics v3 match -> the normalised shape, or None if it was not played."""
    result = raw.get("result") or {}
    alliances = raw.get("alliances") or {}
    red = [t for t in (_team(x) for x in (alliances.get("red") or {}).get("team_keys", [])) if t]
    blue = [t for t in (_team(x) for x in (alliances.get("blue") or {}).get("team_keys", [])) if t]
    red_score, blue_score = result.get("red_score"), result.get("blue_score")
    if raw.get("status") != "Completed" or red_score is None or blue_score is None or not red or not blue:
        return None
    pred = raw.get("pred") or {}
    return {
        "key": raw["key"],
        "event": raw.get("event"),
        "week": raw.get("week"),
        "elim": bool(raw.get("elim")),
        "comp_level": raw.get("comp_level"),
        "set_number": raw.get("set_number"),
        "match_number": raw.get("match_number"),
        "time": raw.get("time") or raw.get("predicted_time") or 0,
        "red": red,
        "blue": blue,
        "red_score": float(red_score),
        "blue_score": float(blue_score),
        "winner": result.get("winner") or ("red" if red_score > blue_score else "blue" if blue_score > red_score else "tie"),
        "red_components": _numeric_fields("red_", result),
        "blue_components": _numeric_fields("blue_", result),
        "baseline": {  # Statbotics' own pre-match prediction, kept only to benchmark against.
            "red_win_prob": pred.get("red_win_prob"),
            "red_score": pred.get("red_score"),
            "blue_score": pred.get("blue_score"),
            **{k: v for k, v in pred.items() if k.startswith(("red_rp_", "blue_rp_"))},
        },
    }


def from_tba(raw: dict, event: dict | None = None) -> dict | None:
    """One TBA match -> the normalised shape (no baseline), or None if it was not played."""
    alliances = raw.get("alliances") or {}
    red_raw, blue_raw = alliances.get("red") or {}, alliances.get("blue") or {}
    red_score, blue_score = red_raw.get("score"), blue_raw.get("score")
    if not isinstance(red_score, int) or not isinstance(blue_score, int) or red_score < 0 or blue_score < 0:
        return None
    breakdown = raw.get("score_breakdown") or {}
    red_c: dict[str, float] = {}
    blue_c: dict[str, float] = {}
    _flatten("", breakdown.get("red") or {}, red_c)
    _flatten("", breakdown.get("blue") or {}, blue_c)
    winner = raw.get("winning_alliance") or ("red" if red_score > blue_score else "blue" if blue_score > red_score else "tie")
    return {
        "key": raw["key"],
        "event": raw.get("event_key"),
        "week": (event or {}).get("week"),
        "elim": raw.get("comp_level") != "qm",
        "comp_level": raw.get("comp_level"),
        "set_number": raw.get("set_number"),
        "match_number": raw.get("match_number"),
        "time": raw.get("actual_time") or raw.get("time") or raw.get("predicted_time") or 0,
        "red": [t for t in (_team(k) for k in red_raw.get("team_keys", [])) if t],
        "blue": [t for t in (_team(k) for k in blue_raw.get("team_keys", [])) if t],
        "red_score": float(red_score),
        "blue_score": float(blue_score),
        "winner": winner,
        "red_components": red_c,
        "blue_components": blue_c,
        "baseline": {},
    }


# --------------------------------------------------------------------------- fetching

def _get_json(url: str, headers: dict | None = None, retries: int = 4):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                                                   **(headers or {})})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(1.5 * (attempt + 1))
    return None


def fetch_statbotics_season(year: int, cache_dir: Path = CACHE_DIR, refresh: bool = False) -> list[dict]:
    """Every completed match of `year` from Statbotics, normalised and in time order."""
    path = cache_dir / "statbotics" / f"matches-{year}.json"
    if path.exists() and not refresh:
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        raw, offset, page = [], 0, 1000
        while True:
            batch = _get_json(f"{STATBOTICS}/matches?year={year}&limit={page}&offset={offset}") or []
            raw.extend(batch)
            if len(batch) < page:
                break
            offset += page
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(raw), encoding="utf-8")
    matches = [m for m in (from_statbotics(r) for r in raw) if m]
    return sorted(matches, key=match_sort_key)


def _paged(url: str, cache: Path, refresh: bool) -> list[dict]:
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    out, offset, page = [], 0, 1000
    while True:
        joiner = "&" if "?" in url else "?"
        batch = _get_json(f"{url}{joiner}limit={page}&offset={offset}") or []
        out.extend(batch)
        if len(batch) < page:
            break
        offset += page
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def fetch_statbotics_events(year: int, cache_dir: Path = CACHE_DIR, refresh: bool = False) -> dict[str, dict]:
    """Event key -> {name, week, type, start_date} for a season."""
    raw = _paged(f"{STATBOTICS}/events?year={year}", cache_dir / "statbotics" / f"events-{year}.json", refresh)
    return {e["key"]: {"name": e.get("name"), "week": e.get("week"), "type": e.get("type"),
                       "start_date": e.get("start_date")} for e in raw}


def fetch_statbotics_team_names(cache_dir: Path = CACHE_DIR, refresh: bool = False) -> dict[int, str]:
    raw = _paged(f"{STATBOTICS}/teams", cache_dir / "statbotics" / "teams.json", refresh)
    return {int(t["team"]): t.get("name") or "" for t in raw if str(t.get("team", "")).isdigit()}


def fetch_tba_season(year: int, api_key: str | None = None, cache_dir: Path = CACHE_DIR,
                     refresh: bool = False, official_only: bool = True) -> list[dict]:
    """Every played match of `year` from TBA (needs TBA_API_KEY), normalised and in time order."""
    key = api_key or os.environ.get("TBA_API_KEY", "")
    if not key:
        raise RuntimeError("TBA_API_KEY is not set")
    headers = {"X-TBA-Auth-Key": key}
    folder = cache_dir / "tba" / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    events_path = folder / "_events.json"
    if events_path.exists() and not refresh:
        events = json.loads(events_path.read_text(encoding="utf-8"))
    else:
        events = _get_json(f"{TBA}/events/{year}", headers) or []
        events_path.write_text(json.dumps(events), encoding="utf-8")
    if official_only:  # regional, district, district champs, champs division/finals
        events = [e for e in events if e.get("event_type") in (0, 1, 2, 3, 4, 5)]
    by_key = {e["key"]: e for e in events}

    def load(event_key: str):
        path = folder / f"{event_key}.json"
        if path.exists() and not refresh:
            return json.loads(path.read_text(encoding="utf-8"))
        data = _get_json(f"{TBA}/event/{event_key}/matches", headers) or []
        path.write_text(json.dumps(data), encoding="utf-8")
        return data

    with ThreadPoolExecutor(max_workers=8) as pool:
        raw_lists = list(pool.map(load, sorted(by_key)))
    matches = []
    for event_key, raw_list in zip(sorted(by_key), raw_lists):
        for raw in raw_list:
            normalised = from_tba(raw, by_key.get(event_key))
            if normalised:
                matches.append(normalised)
    return sorted(matches, key=match_sort_key)


def load_season(year: int, source: str = "statbotics", **kwargs) -> list[dict]:
    if source == "statbotics":
        return fetch_statbotics_season(year, **kwargs)
    if source == "tba":
        return fetch_tba_season(year, **kwargs)
    raise ValueError(f"unknown source {source!r}")
