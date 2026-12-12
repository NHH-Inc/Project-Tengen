"""Opponent-adaptive auto: pick our auto knowing where the other five robots will drive.

Most teams run two or three autos, and the profile already clusters each team's auto paths into
routines with how often each one ran (profile.py `tendencies.auto.routines`). So for any auto in
our library we can estimate, second by second, how likely it is to run into:

  * a partner (same alliance frame: their path as recorded), and
  * an opponent (their alliance frame rotated 180 degrees about the field centre into ours).

An auto's adjusted value is its expected points times the chance it runs clean, minus a penalty for
every opponent it is *expected* to disrupt (contesting their pieces is good -- the engine's
"contest predictable autos" call, now quantified). The best auto is the one to run; the table
shows why.

Paths are lists of [x, y] in feet (alliance frame), one point per second from match start, None
where unknown -- exactly what features.py writes. Nothing here is specific to one game.
"""

from __future__ import annotations

import math

#: Two robots within this distance at the same second are contesting the same space.
CONTACT_FT = 3.0
#: Fraction of an auto's points lost when it is contested at least once.
CONTEST_LOSS = 0.5
#: Value (points) of disrupting one opponent auto, as a fraction of that opponent's auto value.
DISRUPT_GAIN = 0.35


def rotate(path: list, geometry: dict) -> list:
    """An opponent's alliance-frame path, expressed in our alliance frame."""
    length, width = geometry["field_length_ft"], geometry["field_width_ft"]
    return [[length - p[0], width - p[1]] if p else None for p in path]


def contact_probability(ours: list, theirs: list, radius: float = CONTACT_FT) -> float:
    """1 if the two paths come within `radius` at the same second, else 0 (scaled by overlap known)."""
    for a, b in zip(ours, theirs):
        if a and b and math.dist(a, b) <= radius:
            return 1.0
    return 0.0


def routines_of(profile: dict) -> list[dict]:
    """A team's auto routines with probabilities (Laplace-smoothed run frequency)."""
    routines = ((profile.get("tendencies") or {}).get("auto") or {}).get("routines") or []
    total = sum(r["matches"] for r in routines)
    return [{"path": r["path"], "p": (r["matches"] + 0.5) / (total + 0.5 * len(routines))}
            for r in routines] if total else []


def evaluate_auto(auto: dict, partners: list[dict], opponents: list[dict], geometry: dict,
                  opponent_auto_points: dict | None = None) -> dict:
    """Score one of our autos against the five other robots' likely autos."""
    clean = 1.0
    partner_risk = []
    for profile in partners:
        risk = sum(r["p"] * contact_probability(auto["path"], r["path"]) for r in routines_of(profile))
        clean *= 1.0 - risk
        if risk:
            partner_risk.append({"team": profile.get("team"), "risk": round(risk, 3)})
    disrupted = []
    disrupt_value = 0.0
    for profile in opponents:
        risk = sum(r["p"] * contact_probability(auto["path"], rotate(r["path"], geometry))
                   for r in routines_of(profile))
        clean *= 1.0 - 0.5 * risk  # contact with an opponent costs us too, but less than a partner crash
        if risk:
            team = profile.get("team")
            worth = (opponent_auto_points or {}).get(team, 0.0)
            disrupt_value += risk * DISRUPT_GAIN * worth
            disrupted.append({"team": team, "probability": round(risk, 3)})
    expected = auto.get("points", 0.0) * (clean + (1 - clean) * (1 - CONTEST_LOSS))
    return {"auto": auto.get("name"), "points": auto.get("points", 0.0),
            "clean_probability": round(clean, 3), "expected_points": round(expected, 2),
            "disrupt_value": round(disrupt_value, 2), "value": round(expected + disrupt_value, 2),
            "partner_risk": partner_risk, "disrupts": disrupted}


def choose_auto(library: list[dict], partners: list[dict], opponents: list[dict], geometry: dict,
                opponent_auto_points: dict | None = None) -> dict:
    """Rank our auto library for this match. `library` items: {name, path, points}."""
    rows = [evaluate_auto(a, partners, opponents, geometry, opponent_auto_points) for a in library]
    rows.sort(key=lambda r: -r["value"])
    return {"best": rows[0] if rows else None, "autos": rows}


def split_alliance_autos(libraries: dict[int, list[dict]], opponents: list[dict], geometry: dict,
                         opponent_auto_points: dict | None = None) -> dict:
    """Choose autos for all three of our robots jointly: the combination with the highest total
    value where no two of our chosen paths collide. Libraries are small, so this is exhaustive."""
    teams = list(libraries)
    best, best_value = None, -math.inf

    def walk(index: int, chosen: list[tuple[int, dict]]):
        nonlocal best, best_value
        if index == len(teams):
            total = 0.0
            for team, auto in chosen:
                row = evaluate_auto(auto, [], opponents, geometry, opponent_auto_points)
                total += row["value"]
            if total > best_value:
                best, best_value = list(chosen), total
            return
        team = teams[index]
        for auto in libraries[team] or [{"name": "none", "path": [], "points": 0.0}]:
            if any(contact_probability(auto["path"], other["path"]) for _, other in chosen):
                continue
            walk(index + 1, chosen + [(team, auto)])

    walk(0, [])
    return {"assignment": {str(t): a["name"] for t, a in (best or [])},
            "value": round(best_value, 2) if best else None}
