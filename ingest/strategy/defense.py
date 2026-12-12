"""Defense value: points denied, measured from the video instead of guessed.

Every scouting system can say a robot "played defense". Nobody says how much it cost the other
side. This does, from tracks we already have: for each opponent a defender marks, compare that
opponent's scoring rate while marked against its rate while free in the same match. The shortfall
times the time spent marked is the scoring the defender took away.

    denied launches = (free rate - marked rate) x marked seconds

Converted to points with a points-per-launch figure (from the season config, or measured from the
scoreboard by scoring_attribution.py). Summed per defender across its matches, it gives

  * denied points per match  -- the defense column a pick list has been missing, and
  * effectiveness            -- the share of a target's scoring it removes while marking, which
                                the match planner (planner.py) uses to cost a defense plan.

Matches are noisy (a target may be marked exactly when it was going to reload anyway), so
effectiveness is pooled over every target-second a defender marked and shrunk toward a league
prior until there is enough evidence. Nothing here is game-specific: it needs positions, launch
times and a radius.
"""

from __future__ import annotations

import math

from .features import DEFENSE_RADIUS_FT

#: Effectiveness a defender is assumed to have before we have watched it (share of scoring removed).
PRIOR_EFFECTIVENESS = 0.30
#: Marked target-seconds of evidence that count as much as the prior.
PRIOR_SECONDS = 60.0
TELEOP_PHASES = ("teleop", "endgame")


def _instant(t: float, rate_hz: float) -> int:
    """Rows are resampled on a fixed clock (timeline.RATE_HZ), so an instant is a tick of it."""
    return int(round(t * rate_hz))


def match_marking(timelines: list[dict], rows: dict[str, list[dict]], geometry: dict,
                  radius_ft: float = DEFENSE_RADIUS_FT) -> list[dict]:
    """For every robot in one match: which teleop instants it was marked, by whom, and its launches.

    A target is "marked" at an instant when an opposing robot is within `radius_ft` of it while that
    opposing robot is in its own offensive half (the target's scoring end) -- the same definition
    features.py uses for a defender's time near an opponent, seen from the target's side.
    """
    half = geometry["field_length_ft"] / 2
    by_key = {t["robot_key"]: t for t in timelines}
    rate = float(next((t.get("rate_hz") for t in timelines if t.get("rate_hz")), 10.0))
    located = {key: {_instant(r["t"], rate): r for r in rws if r.get("x") is not None and r["phase"] in TELEOP_PHASES}
               for key, rws in rows.items()}
    out = []
    for key, timeline in by_key.items():
        alliance = timeline.get("alliance")
        mine = located.get(key, {})
        marked: dict[int, list[str]] = {}
        if alliance is not None:
            for other_key, other in by_key.items():
                if other.get("alliance") in (None, alliance):
                    continue
                theirs = located.get(other_key, {})
                for instant, r in mine.items():
                    o = theirs.get(instant)
                    if o is None or o.get("ax") is None or o["ax"] <= half:
                        continue
                    if math.dist((r["x"], r["y"]), (o["x"], o["y"])) <= radius_ft:
                        label = str(other["team"]) if other.get("team") else other_key
                        marked.setdefault(instant, []).append(label)
        launches = [_instant(l["t"], rate) for l in timeline.get("launches", []) if l.get("phase") in TELEOP_PHASES]
        out.append({"robot_key": key, "team": timeline.get("team"), "alliance": alliance,
                    "teleop_instants": len(mine), "marked": marked, "launches": launches,
                    "step": 1.0 / rate})
    return out


def denied_in_match(timelines: list[dict], rows: dict[str, list[dict]], geometry: dict,
                    points_per_launch: float = 1.0) -> list[dict]:
    """One row per (defender, target) pair in a match: marked seconds, the target's two rates, and
    the launches/points the defender denied. When two defenders mark one target at once, the denial
    for those instants is split between them."""
    rows_out: dict[tuple, dict] = {}
    for target in match_marking(timelines, rows, geometry):
        step = target["step"]
        total = target["teleop_instants"]
        marked_instants = set(target["marked"])
        free = total - len(marked_instants)
        launch_set = target["launches"]
        marked_launches = sum(1 for i in launch_set if i in marked_instants)
        free_launches = len(launch_set) - marked_launches
        if free <= 0 or not marked_instants:
            continue
        free_rate = free_launches / (free * step)
        marked_rate = marked_launches / (len(marked_instants) * step)
        for instant, defenders in target["marked"].items():
            share = 1.0 / len(defenders)
            for defender in defenders:
                key = (defender, target["team"] or target["robot_key"])
                row = rows_out.setdefault(key, {"defender": defender, "target": key[1],
                                                "marked_s": 0.0, "free_rate": free_rate,
                                                "marked_rate": marked_rate, "denied_launches": 0.0})
                row["marked_s"] += share * step
                row["denied_launches"] += share * step * (free_rate - marked_rate)
    for row in rows_out.values():
        row["marked_s"] = round(row["marked_s"], 2)
        row["denied_launches"] = round(row["denied_launches"], 3)
        row["denied_points"] = round(row["denied_launches"] * points_per_launch, 3)
        row["free_rate"] = round(row["free_rate"], 4)
        row["marked_rate"] = round(row["marked_rate"], 4)
    return sorted(rows_out.values(), key=lambda r: -r["denied_points"])


def defender_summary(pair_rows_by_match: dict[str, list[dict]]) -> dict[str, dict]:
    """Aggregate per defender across matches: denied points per match and shrunk effectiveness.

    `pair_rows_by_match` maps match id -> denied_in_match() rows.
    """
    agg: dict[str, dict] = {}
    for match_id, rows in pair_rows_by_match.items():
        for row in rows:
            entry = agg.setdefault(row["defender"], {"defender": row["defender"], "matches": set(),
                                                     "marked_s": 0.0, "denied_points": 0.0,
                                                     "expected": 0.0, "denied_launches": 0.0})
            entry["matches"].add(match_id)
            entry["marked_s"] += row["marked_s"]
            entry["denied_points"] += row["denied_points"]
            entry["denied_launches"] += row["denied_launches"]
            entry["expected"] += row["free_rate"] * row["marked_s"]  # launches the target would have made
    out = {}
    for name, entry in agg.items():
        n = len(entry["matches"])
        raw = entry["denied_launches"] / entry["expected"] if entry["expected"] > 0 else 0.0
        weight = entry["marked_s"] / (entry["marked_s"] + PRIOR_SECONDS)
        effectiveness = weight * raw + (1 - weight) * PRIOR_EFFECTIVENESS
        out[name] = {
            "defender": name,
            "matches_defending": n,
            "marked_s_per_match": round(entry["marked_s"] / n, 1),
            "denied_points_per_match": round(entry["denied_points"] / n, 2),
            "raw_effectiveness": round(raw, 3),
            "effectiveness": round(min(max(effectiveness, 0.0), 0.95), 3),
            "evidence_s": round(entry["marked_s"], 1),
        }
    return out


def effectiveness_of(team, summary: dict[str, dict] | None) -> float:
    """The planner's input: a defender's share of a target's teleop scoring it removes."""
    row = (summary or {}).get(str(team))
    return row["effectiveness"] if row else PRIOR_EFFECTIVENESS
