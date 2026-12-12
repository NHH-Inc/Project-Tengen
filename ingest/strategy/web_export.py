"""Export the outcome model for the web app, which runs predictions client-side.

    python -m ingest.strategy export-web --year 2026

Writes `web/src/data/outcome-<year>.json`: the trained ratings (compact: one array per team in
component order), the learned spread / ranking-point models, every event's teams and estimated
ranking for the draft copilot, team names, and the validation report so the site can show how
accurate the model is next to every prediction it makes. `web/src/lib/outcome.ts` reads it and
mirrors `ratings.py` / `planner.py` / `copilot.py` -- change the Python first, then the TS.
"""

from __future__ import annotations

import json
import time

from .backtest import load_config, run_season
from .matchdata import ROOT, fetch_statbotics_events, fetch_statbotics_team_names, load_season
from .ratings import TeamRatings, is_rp_flag

WEB_DATA = ROOT / "web" / "src" / "data"


def rp_names(matches: list[dict], flags: list[str]) -> dict[str, str]:
    """Generic flags (rp_1, rp_2...) -> the season's own name for each, found by matching values."""
    named = sorted({k for m in matches[:2000] for k in m["red_components"] if is_rp_flag(k) and not k.startswith("rp_")})
    out = {}
    for flag in flags:
        for name in named:
            if all(m["red_components"].get(flag) == m["red_components"].get(name) for m in matches[:2000]
                   if flag in m["red_components"] and name in m["red_components"]):
                out[flag] = name.replace("_rp", "").replace("_", " ")
                break
    return out


def estimated_ranking(matches: list[dict], event: str) -> list[int]:
    from .season_cli import event_ranking
    return event_ranking(matches, event)


def build(year: int, prior_year: int | None = None, source: str = "statbotics") -> dict:
    config = load_config()
    prior_z = None
    if prior_year:
        prior_report = run_season(load_season(prior_year, source), config)
        prior_z = prior_report["model"].z_scores()
    matches = load_season(year, source)
    report = run_season(matches, config, prior_z)
    model: TeamRatings = report["model"]
    events_meta = fetch_statbotics_events(year)
    names = fetch_statbotics_team_names()

    teams_by_event: dict[str, set[int]] = {}
    for m in matches:
        teams_by_event.setdefault(m["event"], set()).update(m["red"] + m["blue"])
    events = {}
    for key, teams in teams_by_event.items():
        meta = events_meta.get(key, {})
        if len(teams) < 24:  # too small for an 8-alliance draft (offseason scrimmages etc.)
            continue
        events[key] = {"name": meta.get("name") or key, "week": meta.get("week"),
                       "type": meta.get("type"), "teams": sorted(teams),
                       "ranking": estimated_ranking(matches, key)}
    rated = {t for t, n in model.played.items() if n > 0}
    return {
        "year": year,
        "generated": time.strftime("%Y-%m-%d"),
        "matches": len(matches),
        "prior_year": prior_year,
        "model": {
            "total": model.total,
            "components": model.components,
            "rp_flags": model.rp_flags,
            "rp_names": rp_names(matches, model.rp_flags),
            "sigma": round(model.margin_sigma(), 3),
            "foul_mean": round(model.foul_mean, 3),
            "mean": {k: round(v, 3) for k, v in model.mean.items()},
            "rp_models": {f: {"bias": round(m.bias, 4),
                              "weights": [round(m.weights.get(c, 0.0), 4) for c in model.components]}
                          for f, m in model.rp_models.items()},
        },
        "teams": {str(t): [model.played[t]] + [round(model.ratings[t][c], 2) for c in model.components]
                  for t in sorted(rated)},
        "names": {str(t): names.get(t, "") for t in sorted(rated) if names.get(t)},
        "events": dict(sorted(events.items(), key=lambda kv: ((kv[1]["week"] or 0), kv[0]))),
        "validation": {
            "ours": {k: v for k, v in report["ours"].items()},
            "baseline": report["baseline"],
            "by_week": {w: {"matches": s["matches"], "accuracy": s.get("accuracy"), "brier": s.get("brier")}
                        for w, s in report["by_week"].items()},
            "by_level": {k: {"matches": s["matches"], "accuracy": s.get("accuracy"), "brier": s.get("brier")}
                         for k, s in report["by_level"].items()},
            "config": {k: v for k, v in vars(config).items()},
        },
    }


def write(year: int, prior_year: int | None = None) -> dict:
    data = build(year, prior_year)
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    path = WEB_DATA / f"outcome-{year}.json"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    data["_path"] = str(path)
    return data
