"""Per-robot scoring: hand the scoreboard's points to the robots that were shooting.

Counting every game piece into a goal from broadcast video is unreliable: pieces are small,
occluded and fast. The scoreboard, on the other hand, is exact -- it just doesn't say *who*. And we
already know who was launching when (launch detection + tracks). So:

  1. Clean the score readings from the broadcast graphic (scoreboard.read_alliance_scores):
     scores never go down, so a reading that drops or leaps impossibly is an OCR error.
  2. Every rise in an alliance's score is shared among that alliance's launches in the moments
     before it (pieces take time to fly and the scoreboard lags the goal), weighted by a timing
     kernel and by each robot's own estimated accuracy.
  3. Iterate (expectation-maximisation): accuracy estimates re-weight the sharing, which refines
     the accuracy estimates. A few rounds converge.

What cannot be explained by a launch (climbs, fouls, auto line points) stays in an explicit
"unattributed" bucket per alliance, so nothing is silently given to a shooter. Points per launch is
a robot's *accuracy* -- the number Parallax says does not exist yet, and the one a pick list needs.

Season-agnostic: it only needs score readings and launch times.
"""

from __future__ import annotations

import math

#: Score updates arrive this long after the launch that caused them (flight + counting + graphic).
MIN_LAG_S = 0.3
MAX_LAG_S = 4.0
PEAK_LAG_S = 1.4
#: A legitimate score cannot rise faster than this (points per second), across one alliance.
MAX_RATE = 40.0
EM_ROUNDS = 8


def clean_scores(readings: list[tuple[float, int | None, int | None]],
                 max_rate: float = MAX_RATE) -> list[tuple[float, int, int]]:
    """Monotone, outlier-free (t, red, blue) series from raw OCR readings (None = unread)."""
    out: list[tuple[float, int, int]] = []
    last: dict[str, int | None] = {"red": None, "blue": None}
    last_t: dict[str, float] = {"red": 0.0, "blue": 0.0}
    for t, red, blue in sorted(readings, key=lambda r: r[0]):
        for side, value in (("red", red), ("blue", blue)):
            if value is None:
                continue
            prev = last[side]
            if prev is None:
                ok = value <= max_rate * max(t, 1.0) + 10
            else:
                # Scores never fall, and cannot leap faster than the game allows: either is a misread.
                ok = prev <= value <= prev + max_rate * max(t - last_t[side], 0.5) + 10
            if ok:
                last[side], last_t[side] = value, t
        if last["red"] is not None and last["blue"] is not None:
            out.append((t, last["red"], last["blue"]))
    return out


def increments(series: list[tuple[float, int, int]]) -> list[dict]:
    """Each rise in either alliance's score as (t, side, points)."""
    rises = []
    for (t0, r0, b0), (t1, r1, b1) in zip(series, series[1:]):
        if r1 > r0:
            rises.append({"t": t1, "side": "red", "points": r1 - r0})
        if b1 > b0:
            rises.append({"t": t1, "side": "blue", "points": b1 - b0})
    return rises


def lag_weight(lag: float) -> float:
    """Timing kernel: zero outside [MIN_LAG, MAX_LAG], peaked at PEAK_LAG."""
    if lag < MIN_LAG_S or lag > MAX_LAG_S:
        return 0.0
    width = (PEAK_LAG_S - MIN_LAG_S) if lag < PEAK_LAG_S else (MAX_LAG_S - PEAK_LAG_S)
    return math.exp(-0.5 * ((lag - PEAK_LAG_S) / (0.6 * width)) ** 2)


def attribute(readings: list[tuple[float, int | None, int | None]], launches: list[dict],
              rounds: int = EM_ROUNDS) -> dict:
    """Share scoreboard points among robots.

    `launches`: [{"t": seconds (same clock as readings), "robot": key or team, "alliance": side}].
    Returns per-robot points, launches and points-per-launch, unattributed points per alliance, and
    `launch_credit`: each launch's share of the points, in the order the launches were given (a
    robot's credits sum to its points), so points can be placed where they were shot from.
    """
    series = clean_scores(readings)
    rises = increments(series)
    robots = sorted({l["robot"] for l in launches}, key=str)
    accuracy = {r: 1.0 for r in robots}
    by_side: dict[str, list[dict]] = {"red": [], "blue": []}
    for launch in launches:
        if launch.get("alliance") in by_side:
            by_side[launch["alliance"]].append(launch)
    for side in by_side:
        by_side[side].sort(key=lambda l: l["t"])

    position = {id(launch): i for i, launch in enumerate(launches)}

    def share(rise: dict) -> list[tuple[int, str, float]]:
        weights = []
        for launch in by_side[rise["side"]]:
            w = lag_weight(rise["t"] - launch["t"])
            if w > 0:
                weights.append((position[id(launch)], launch["robot"], w * accuracy[launch["robot"]]))
        return weights

    points: dict = {}
    credit: list[float] = [0.0] * len(launches)
    unattributed = {"red": 0.0, "blue": 0.0}
    for _ in range(max(rounds, 1)):
        points = {r: 0.0 for r in robots}
        credit = [0.0] * len(launches)
        unattributed = {"red": 0.0, "blue": 0.0}
        for rise in rises:
            weights = share(rise)
            total = sum(w for *_, w in weights)
            if total <= 0:
                unattributed[rise["side"]] += rise["points"]
                continue
            for index, robot, w in weights:
                points[robot] += rise["points"] * w / total
                credit[index] += rise["points"] * w / total
        counts = {r: sum(1 for l in launches if l["robot"] == r) for r in robots}
        league = sum(points.values()) / max(sum(counts.values()), 1)
        # Shrink each robot's accuracy toward the match average so one launch cannot dominate.
        accuracy = {r: (points[r] + 3 * league) / (counts[r] + 3) if (counts[r] + 3) else 1.0 for r in robots}
        accuracy = {r: max(a, 0.05) for r, a in accuracy.items()}

    counts = {r: sum(1 for l in launches if l["robot"] == r) for r in robots}
    final = series[-1] if series else (0.0, 0, 0)
    return {
        "robots": [{"robot": r, "points": round(points[r], 2), "launches": counts[r],
                    "points_per_launch": round(points[r] / counts[r], 3) if counts[r] else None}
                   for r in robots],
        "unattributed": {k: round(v, 2) for k, v in unattributed.items()},
        "launch_credit": [round(c, 3) for c in credit],
        "final_score": {"red": final[1], "blue": final[2]},
        "readings_used": len(series),
        "rises": len(rises),
    }


def reconcile_with_official(result: dict, official: dict | None) -> dict:
    """Compare the scoreboard series' final score with the official one (TBA). A mismatch means the
    OCR missed the end of the match, and the attribution should be read with that in mind."""
    if not official:
        return {"checked": False}
    gaps = {side: official.get(side, 0) - result["final_score"].get(side, 0) for side in ("red", "blue")}
    return {"checked": True, "gap": gaps, "ok": all(abs(g) <= 3 for g in gaps.values())}
