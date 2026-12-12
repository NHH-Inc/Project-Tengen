"""Behaviour features: what one robot did in one match, from its timeline.

Everything is computed in the alliance frame (see `timeline.py`), so "left lane" and "shooting
spot at (12, 20)" mean the same thing whichever alliance the team was on. A feature that needs
field positions is `None` when the match had none, never zero: "it never moved" and "we could not
see where it was" must stay distinguishable, exactly as `unknown` stays distinct from a miss.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from statistics import median

from .timeline import samples_as_rows

#: Below this a robot counts as stopped. Homography jitter on a parked robot reads ~0.3-0.6 ft/s.
STATIONARY_FTPS = 1.0
#: Launches within this distance of each other belong to one shooting spot.
SPOT_RADIUS_FT = 4.0
#: Launches separated by less than this are one volley (one visit to a spot).
VOLLEY_GAP_S = 3.0
#: An opponent this close, in the opponent's half, counts as being defended / defending.
DEFENSE_RADIUS_FT = 6.0
#: The starting position is read from samples this close to match time zero.
START_WINDOW_S = 1.5
#: The auto path is summarised as one point per second.
AUTO_STEP_S = 1.0
#: A sample is matched to another robot's sample at the same instant within this tolerance.
SAME_INSTANT_S = 0.051
#: Centre-to-centre distance at which two robots are touching: two bumpered frames (~3 ft across)
#: plus homography error. Closer than any deliberate spacing.
CONTACT_FT = 3.5
#: ...held at least this long, so two robots crossing paths in one frame are not a contact.
CONTACT_MIN_S = 0.5
#: A contact this long with a robot stopped is a possible pin: worth a look on video, not a call.
PIN_S = 3.0
#: Stopped this long in teleop, before the endgame and without firing, is an immobile period --
#: a disabled robot, a jam, a brownout. Shooting dwell (it fires) and endgame parking are excluded.
DEAD_S = 10.0
#: A launch this far from the alliance's own hub is a pass toward its zone, not a shot at the hub.
FEED_DISTANCE_FT = 20.0
#: Another robot this close when a volley starts makes it a crowded volley.
CROWD_RADIUS_FT = 6.0
#: Teleop seconds close to an opponent in its half from which a robot played defense that match.
DEFENDER_S = 20.0
#: Fewer teleop launches than this and the robot was not a scorer (or feeder) that match.
ROLE_MIN_LAUNCHES = 5
#: A volley-to-volley interval counts as defended when an opponent was close this share of it.
DEFENDED_SHARE = 0.3
RESPONSE_MIN_INTERVALS = 2  # a ratio of one defended interval to one free one is noise
#: Trimmed off each end of a trip between volleys, so driving off the spot is not its source.
SOURCE_MARGIN_S = 1.0
#: A trip needs this many positioned samples (0.5 s at 10 Hz) to say where it went.
SOURCE_MIN_SAMPLES = 5

MATCH_PHASES = ("auto", "transition", "teleop", "endgame")
TELEOP_PHASES = ("teleop", "endgame")


def match_features(timelines: list[dict], geometry: dict, season: dict) -> list[dict]:
    """Features for every robot in one match. Robots see each other for defense measures."""
    rows = {t["robot_key"]: samples_as_rows(t) for t in timelines}
    return [robot_features(t, rows[t["robot_key"]], timelines, rows, geometry, season)
            for t in timelines]


def robot_features(timeline, rows, all_timelines, all_rows, geometry, season) -> dict:
    # Doc 0: teleop_seconds already includes the endgame.
    match_seconds = float(season.get("auto_seconds", 0)) + float(season.get("teleop_seconds", 0))
    # The pause between auto and teleop is part of the match (robots sit or drift), but it is
    # neither phase, so it counts toward coverage and movement and not toward teleop zones.
    in_match = [r for r in rows if r["phase"] in ("auto", "transition", "teleop", "endgame")]
    positioned = [r for r in in_match if r["ax"] is not None]
    step = 1.0 / timeline["rate_hz"]

    features = {
        "job_id": timeline.get("job_id"),
        "match_id": timeline.get("match_id"),
        "robot_key": timeline["robot_key"],
        "team": timeline.get("team"),
        "alliance": timeline.get("alliance"),
        "identity_issues": timeline.get("identity_issues", []),
        "coverage": {
            "match_seconds": match_seconds,
            "observed_s": round(len(in_match) * step, 1),
            "positioned_s": round(len(positioned) * step, 1),
            "positioned_share": _share(len(positioned) * step, match_seconds),
        },
        "launches": _launch_counts(timeline["launches"]),
    }
    if not positioned:
        # No calibration: where it went is unknown, but when it shot is not. A broadcast that
        # cannot be calibrated (Space Coast Showdown's top view, at 720p) still gives volley
        # timing and when the robot stopped scoring, so those are kept and only places are null.
        features["positions"] = None
        features["shooting"] = _shooting(timeline["launches"], rows, geometry)
        features["made"] = _made(timeline["launches"])
        features["cycling"] = _cycling(timeline["launches"], season, match_seconds)
        features["endgame"] = _endgame(timeline["launches"], positioned, season, match_seconds,
                                       timeline.get("official"))
        features["role"] = _role(timeline["launches"], None, geometry)
        return features

    teleop = [r for r in positioned if r["phase"] in ("teleop", "endgame")]
    auto = [r for r in positioned if r["phase"] == "auto"]
    features["movement"] = _movement(positioned, step)
    features["zones"] = {
        "auto": _distribution(r["zone"] for r in auto),
        "teleop": _distribution(r["zone"] for r in teleop),
        "teleop_lanes": _distribution(r["lane"] for r in teleop),
        "own_half_share": _share(sum(1 for r in teleop if r["ax"] < geometry["field_length_ft"] / 2),
                                 len(teleop)),
    }
    features["start"] = _start(rows)
    features["auto_path"] = _auto_path(rows, season)
    features["shooting"] = _shooting(timeline["launches"], rows, geometry)
    features["made"] = _made(timeline["launches"])
    features["cycling"] = _cycling(timeline["launches"], season, match_seconds)
    features["sources"] = _sources(timeline["launches"], rows)
    features["defense"] = _defense(timeline, rows, all_timelines, all_rows, geometry, step)
    partners, opponents = _neighbours(timeline, all_timelines, all_rows)
    features["defended"] = _response(timeline["launches"], rows, opponents, step)
    features["contact"] = _contacts(rows, opponents, step)
    features["immobile"] = _immobile(rows, timeline["launches"], step)
    features["endgame"] = _endgame(timeline["launches"], positioned, season, match_seconds,
                                   timeline.get("official"))
    features["role"] = _role(timeline["launches"], features["defense"], geometry)
    features["alliance_spacing"] = _spacing(rows, partners)
    features["crowding"] = _crowding(timeline["launches"], rows, partners, opponents)
    return features


# ----------------------------------------------------------------------------- pieces

def _share(part, whole):
    return round(part / whole, 3) if whole else None


def _distribution(values) -> dict:
    counts: dict[str, int] = {}
    for value in values:
        if value is not None:
            counts[value] = counts.get(value, 0) + 1
    total = sum(counts.values())
    return {key: round(count / total, 3) for key, count in sorted(counts.items())} if total else {}


def _launch_counts(launches) -> dict:
    by_phase: dict[str, int] = {}
    for launch in launches:
        by_phase[launch["phase"]] = by_phase.get(launch["phase"], 0) + 1
    return {"total": sum(by_phase.values()), "by_phase": by_phase}


def _movement(positioned, step) -> dict:
    speeds = [r["speed"] for r in positioned if r["speed"] is not None]
    moving = [s for s in speeds if s >= STATIONARY_FTPS]
    longest = current = 0
    previous_t = None
    for r in positioned:
        still = r["speed"] is not None and r["speed"] < STATIONARY_FTPS
        contiguous = previous_t is not None and abs(r["t"] - previous_t - step) < 1e-6
        current = current + 1 if still and contiguous else (1 if still else 0)
        longest = max(longest, current)
        previous_t = r["t"]
    return {
        # Smoothed speed x time; summing raw step distances would count jitter as driving.
        "distance_ft": round(sum(moving) * step, 1),
        "median_moving_speed_ftps": round(median(moving), 2) if moving else None,
        "top_speed_ftps": round(_percentile(speeds, 0.95), 2) if speeds else None,
        "stationary_share": _share(len(speeds) - len(moving), len(speeds)),
        "longest_stop_s": round(longest * step, 1),
    }


def _percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


def _nearest(rows, match_time, tolerance):
    best = None
    for r in rows:
        if r["ax"] is None:
            continue
        gap = abs(r["mt"] - match_time)
        if gap <= tolerance and (best is None or gap < abs(best["mt"] - match_time)):
            best = r
    return best


def _start(rows) -> dict | None:
    """Where the robot stood when the match began: the positioned sample nearest time zero."""
    sample = _nearest(rows, 0.0, START_WINDOW_S)
    if sample is None:
        return None
    return {"ax": sample["ax"], "ay": sample["ay"], "zone": sample["zone"], "lane": sample["lane"]}


def _auto_path(rows, season) -> dict:
    auto_seconds = int(season.get("auto_seconds", 0))
    points = []
    for second in range(0, auto_seconds + 1, int(AUTO_STEP_S)):
        sample = _nearest(rows, float(second), 0.3)
        points.append([sample["ax"], sample["ay"]] if sample else None)
    known = [p for p in points if p]
    distance = sum(math.dist(a, b) for a, b in zip(points, points[1:]) if a and b)
    return {"points": points, "observed_share": _share(len(known), len(points)),
            "distance_ft": round(distance, 1)}


def cluster_points(points, radius=SPOT_RADIUS_FT) -> list[dict]:
    """Greedy leader clustering, then one centroid refinement. Deterministic for a given order.

    Shooting spots are few and well separated in practice, so a simple method that a person can
    check by eye beats a tuned one nobody can explain.
    """
    clusters: list[dict] = []
    for point in points:
        home = next((c for c in clusters if math.dist(c["centre"], point) <= radius), None)
        if home is None:
            clusters.append({"centre": list(point), "members": [point]})
        else:
            home["members"].append(point)
            n = len(home["members"])
            home["centre"] = [sum(p[0] for p in home["members"]) / n,
                              sum(p[1] for p in home["members"]) / n]
    return sorted(clusters, key=lambda c: -len(c["members"]))


def _volleys(launches) -> list[list[dict]]:
    volleys: list[list[dict]] = []
    for launch in launches:
        if volleys and launch["t"] - volleys[-1][-1]["t"] <= VOLLEY_GAP_S:
            volleys[-1].append(launch)
        else:
            volleys.append([launch])
    return volleys


def _dwell(volley, rows, radius) -> float | None:
    """How long the robot stayed at the spot it fired this volley from, before and during it."""
    located = [l for l in volley if l["ax"] is not None]
    if not located:
        return None
    centre = (sum(l["ax"] for l in located) / len(located), sum(l["ay"] for l in located) / len(located))
    times = [r["t"] for r in rows]
    first, last = volley[0]["t"], volley[-1]["t"]
    inside = [i for i, r in enumerate(rows)
              if r["ax"] is not None and math.dist((r["ax"], r["ay"]), centre) <= radius]
    if not inside:
        return None
    inside_set = set(inside)
    # Expand outward from the sample nearest the first launch while the robot stays in radius.
    anchor = min(inside, key=lambda i: abs(times[i] - first))
    lo = hi = anchor
    while lo - 1 in inside_set:
        lo -= 1
    while hi + 1 in inside_set:
        hi += 1
    # A volley fired while driving through the radius still lasted until its last launch.
    return round(max(times[hi], last) - min(times[lo], first), 1)


def _shooting(launches, rows, geometry) -> dict:
    hub = geometry["hubs"]["own_hub"]
    located = [l for l in launches if l["ax"] is not None]
    spots = []
    for cluster in cluster_points([(l["ax"], l["ay"]) for l in located]):
        cx, cy = cluster["centre"]
        spots.append({"ax": round(cx, 2), "ay": round(cy, 2), "launches": len(cluster["members"]),
                      "share": _share(len(cluster["members"]), len(located)),
                      "distance_to_hub_ft": round(math.dist((cx, cy), (hub["x"], hub["y"])), 1)})
    for spot in spots:
        spot.update(_made([l for l in located if _home_spot(l, spots) is spot]))
    volleys = _volleys(launches)
    starts = [v[0]["t"] for v in volleys]
    dwell = [d for d in (_dwell(v, rows, SPOT_RADIUS_FT) for v in volleys) if d is not None]
    speeds = [l["speed"] for l in located if l["speed"] is not None]
    distances = [math.dist((l["ax"], l["ay"]), (hub["x"], hub["y"])) for l in located]
    return {
        "launches": len(launches),
        "located_launches": len(located),
        "points": [[l["ax"], l["ay"], l["mt"]] for l in located],
        "spots": spots,
        "volleys": len(volleys),
        "median_launches_per_volley": median(len(v) for v in volleys) if volleys else None,
        # Start-to-start time between visits to shoot. Not a Doc 0 "cycle", which is reload to
        # reload and needs intake events; this needs only launches.
        "median_volley_interval_s": round(median(b - a for a, b in zip(starts, starts[1:])), 1)
        if len(starts) > 1 else None,
        "median_dwell_s": round(median(dwell), 1) if dwell else None,
        "on_the_move_share": _share(sum(1 for s in speeds if s >= STATIONARY_FTPS), len(speeds)),
        "median_distance_to_hub_ft": round(median(distances), 1) if distances else None,
    }


def _home_spot(launch, spots):
    """The spot a launch belongs to: the nearest centre within the spot radius."""
    best = min(spots, key=lambda s: math.dist((s["ax"], s["ay"]), (launch["ax"], launch["ay"])), default=None)
    if best and math.dist((best["ax"], best["ay"]), (launch["ax"], launch["ay"])) <= SPOT_RADIUS_FT:
        return best
    return None


def _made(launches) -> dict:
    """Does it go in. Two independent answers, kept apart:

    * `made` / `missed`: ball tracking's own outcome, counted only where it decided (it says
      `unknown` when it cannot see the ball reach the goal, which is most launches today);
    * `points` / `points_per_launch`: each launch's share of the scoreboard's score rises
      (ingest/fuel.py), available for every launch of a match with a legible scoreboard.
    """
    outcomes = Counter(l.get("outcome") for l in launches)
    credited = [l["points"] for l in launches if l.get("points") is not None]
    decided = outcomes["made"] + outcomes["missed"]
    return {
        "made": outcomes["made"], "missed": outcomes["missed"],
        "made_share": _share(outcomes["made"], decided),
        "credited_launches": len(credited),
        "points": round(sum(credited), 1) if credited else None,
        "points_per_launch": round(sum(credited) / len(credited), 2) if credited else None,
    }


def _cycling(launches, season, match_seconds) -> dict:
    """Cycles per match and whether they slow down late: the volley-to-volley time in the first and
    second halves of teleop. A robot that tires -- a hot motor, a loosening mechanism, a draining
    battery -- shows it here before it shows in the score."""
    middle = (float(season.get("auto_seconds", 0)) + match_seconds) / 2
    volleys = _volleys([l for l in launches if l["phase"] in TELEOP_PHASES and l["mt"] is not None])
    starts = [v[0]["mt"] for v in volleys]
    early = [b - a for a, b in zip(starts, starts[1:]) if a < middle]
    late = [b - a for a, b in zip(starts, starts[1:]) if a >= middle]
    early_s = round(median(early), 1) if len(early) >= 2 else None
    late_s = round(median(late), 1) if len(late) >= 2 else None
    return {
        "teleop_volleys": len(volleys),
        "early_interval_s": early_s,
        "late_interval_s": late_s,
        # Above 1: slower late in the match.
        "late_slowdown": round(late_s / early_s, 2) if early_s and late_s else None,
    }


def _top(counts: dict):
    """Most common key, ties broken by name so the answer never depends on hash order."""
    return min(counts, key=lambda k: (-counts[k], str(k))) if counts else None


def _sources(launches, rows) -> dict:
    """Where the robot goes between volleys -- where it collects game pieces.

    Each trip from one volley to the next is summarised as the area (zone and lane) the robot
    spent most of it in, after trimming the drive off and back onto the spot. This needs no
    intake detection, so it works on any footage with positions; what it cannot do is tell a
    floor pickup from a human-player feed in the same area.
    """
    volleys = _volleys([l for l in launches if l["phase"] in TELEOP_PHASES])
    trips = []
    for before, after in zip(volleys, volleys[1:]):
        lo, hi = before[-1]["t"] + SOURCE_MARGIN_S, after[0]["t"] - SOURCE_MARGIN_S
        areas = Counter(f"{r['zone']}/{r['lane']}" for r in rows
                        if lo <= r["t"] <= hi and r["zone"] and r["lane"])
        if sum(areas.values()) >= SOURCE_MIN_SAMPLES:
            trips.append(_top(areas))
    distribution = _distribution(trips)
    return {"trips": len(trips), "areas": distribution, "top": _top(distribution)}


def _index(rows) -> dict:
    return {round(r["t"], 1): r for r in rows if r["x"] is not None}


def _label(timeline) -> str:
    return str(timeline["team"]) if timeline.get("team") else timeline["robot_key"]


def _neighbours(timeline, all_timelines, all_rows):
    """The other robots' positioned samples by instant, as (partners, opponents). A robot whose
    alliance is unknown is neither: calling it a partner or an opponent would be a guess."""
    side = timeline.get("alliance")
    partners, opponents = [], []
    if side is None:
        return partners, opponents
    for other in all_timelines:
        if other["robot_key"] == timeline["robot_key"] or other.get("alliance") is None:
            continue
        entry = (other, _index(all_rows[other["robot_key"]]))
        (partners if other["alliance"] == side else opponents).append(entry)
    return partners, opponents


def _response(launches, rows, opponents, step) -> dict:
    """Cycle time when defended: the volley-to-volley time with an opponent close for much of the
    interval, against the same robot's undefended intervals in the same match. A ratio above 1 is
    what defense on this robot is worth."""
    near: set = set()
    times = []
    for r in rows:
        if r["phase"] not in TELEOP_PHASES or r["x"] is None:
            continue
        key = round(r["t"], 1)
        times.append(key)
        for _, index in opponents:
            other = index.get(key)
            if other and math.dist((r["x"], r["y"]), (other["x"], other["y"])) <= DEFENSE_RADIUS_FT:
                near.add(key)
                break
    starts = [v[0]["t"] for v in _volleys([l for l in launches if l["phase"] in TELEOP_PHASES])]
    defended, free = [], []
    for a, b in zip(starts, starts[1:]):
        inside = times[bisect_left(times, round(a, 1)):bisect_left(times, round(b, 1) + 1e-9)]
        if inside:
            share = sum(1 for t in inside if t in near) / len(inside)
            (defended if share >= DEFENDED_SHARE else free).append(b - a)
    d = round(median(defended), 1) if defended else None
    f = round(median(free), 1) if free else None
    return {
        "defended_s": round(len(near) * step, 1),
        "defended_intervals": len(defended),
        "free_intervals": len(free),
        "median_interval_defended_s": d,
        "median_interval_free_s": f,
        "slowdown": (round(d / f, 2) if d and f and min(len(defended), len(free)) >= RESPONSE_MIN_INTERVALS
                     else None),
    }


def _runs(flags, step):
    """Contiguous runs of flagged rows, as lists of (row, payload). A time jump ends a run."""
    out, current, last_t = [], [], None
    for row, payload in flags:
        if payload is None or (current and row["t"] - last_t > 1.5 * step):
            if current:
                out.append(current)
            current = []
        if payload is not None:
            current.append((row, payload))
        last_t = row["t"]
    if current:
        out.append(current)
    return out


def _contacts(rows, opponents, step) -> dict:
    """Contact with opponents: centres within CONTACT_FT for CONTACT_MIN_S or more. A long contact
    with either robot stopped is counted as a possible pin -- a moment to check on video, since a
    pin is a referee's call this cannot make. Each robot reports its own contacts, so one contact
    appears in both robots' features."""
    kept, pins, label_counts = [], 0, Counter()
    for other, index in opponents:
        flags = []
        for r in rows:
            o = index.get(round(r["t"], 1)) if r["phase"] in MATCH_PHASES and r["x"] is not None else None
            close = o is not None and math.dist((r["x"], r["y"]), (o["x"], o["y"])) <= CONTACT_FT
            flags.append((r, o if close else None))
        for run in _runs(flags, step):
            seconds = len(run) * step
            if seconds < CONTACT_MIN_S:
                continue
            kept.append(seconds)
            label_counts[_label(other)] += 1
            mine = [r["speed"] for r, _ in run if r["speed"] is not None]
            theirs = [o["speed"] for _, o in run if o.get("speed") is not None]
            stopped = ((mine and median(mine) < STATIONARY_FTPS)
                       or (theirs and median(theirs) < STATIONARY_FTPS))
            if seconds >= PIN_S and stopped:
                pins += 1
    return {"contacts": len(kept), "contact_s": round(sum(kept), 1), "possible_pins": pins,
            "with": dict(sorted(label_counts.items()))}


def _immobile(rows, launches, step) -> dict:
    """Immobile periods: stopped DEAD_S or more in teleop (before the endgame) without firing.
    Shooting dwell is excluded because the robot fires; endgame parking because of the window."""
    shots = sorted(l["t"] for l in launches)
    flags = [(r, True if (r["phase"] == "teleop" and r["speed"] is not None
                          and r["speed"] < STATIONARY_FTPS) else None) for r in rows]
    periods = []
    for run in _runs(flags, step):
        t0, t1 = run[0][0]["t"], run[-1][0]["t"]
        if t1 - t0 + step < DEAD_S:
            continue
        i = bisect_left(shots, t0)
        if i < len(shots) and shots[i] <= t1:
            continue  # it fired from here: a shooting spot, not a dead robot
        periods.append((run[0][0]["mt"], run[-1][0]["mt"], t1 - t0 + step))
    return {"periods": [[round(a, 1), round(b, 1)] for a, b, _ in periods],
            "immobile_s": round(sum(s for *_, s in periods), 1)}


def _role(launches, defense, geometry) -> dict:
    """The job it did this match: scorer, feeder (launches mostly from far out, passing toward its
    zone), defender, mixed (scored and defended), or unclear (little of either seen)."""
    hub = geometry["hubs"]["own_hub"]
    teleop = [l for l in launches if l["phase"] in TELEOP_PHASES]
    located = [l for l in teleop if l["ax"] is not None]
    feeds = sum(1 for l in located if math.dist((l["ax"], l["ay"]), (hub["x"], hub["y"])) > FEED_DISTANCE_FT)
    feed_share = _share(feeds, len(located))
    near = (defense or {}).get("near_opponent_s")
    defending = near is not None and near >= DEFENDER_S
    shooting = len(teleop) >= ROLE_MIN_LAUNCHES
    if shooting and defending:
        role = "mixed"
    elif shooting:
        role = "feeder" if feed_share is not None and feed_share >= 0.5 else "scorer"
    elif defending:
        role = "defender"
    else:
        role = "unclear"
    return {"role": role, "teleop_launches": len(teleop), "feed_share": feed_share, "near_opponent_s": near}


def _spacing(rows, partners) -> dict:
    """How an alliance shares the field: the distance to the nearest partner through teleop, and
    how often a partner is in the same area (zone and lane) -- two robots doing one job in one
    place, which is coordination going wrong."""
    distances, same = [], 0
    for r in rows:
        if r["phase"] not in TELEOP_PHASES or r["x"] is None:
            continue
        key = round(r["t"], 1)
        here = [o for _, index in partners if (o := index.get(key))]
        if not here:
            continue
        distances.append(min(math.dist((r["x"], r["y"]), (o["x"], o["y"])) for o in here))
        if r["zone"] and any(o["zone"] == r["zone"] and o["lane"] == r["lane"] for o in here):
            same += 1
    return {"instants": len(distances),
            "median_partner_distance_ft": round(median(distances), 1) if distances else None,
            "same_area_share": _share(same, len(distances))}


def _crowding(launches, rows, partners, opponents) -> dict:
    """Congestion where it shoots: the share of its volleys started with another robot within
    CROWD_RADIUS_FT, and which partners fired from one of its spots in the same match."""
    index = _index(rows)
    checked = crowded = 0
    for volley in _volleys(launches):
        key = round(volley[0]["t"], 1)
        me = index.get(key)
        if me is None:
            continue
        checked += 1
        others = [i.get(key) for _, i in partners + opponents]
        if any(o and math.dist((me["x"], me["y"]), (o["x"], o["y"])) <= CROWD_RADIUS_FT for o in others):
            crowded += 1
    mine = [c["centre"] for c in cluster_points([(l["ax"], l["ay"]) for l in launches if l["ax"] is not None])]
    sharing = sorted({_label(other) for other, _ in partners for l in other["launches"]
                      if l["ax"] is not None
                      and any(math.dist(c, (l["ax"], l["ay"])) <= SPOT_RADIUS_FT for c in mine)})
    return {"volleys_checked": checked, "crowded_share": _share(crowded, checked),
            "partners_sharing_a_spot": sharing}


def _defense(timeline, rows, all_timelines, all_rows, geometry, step) -> dict:
    """Time spent in the opponent's half close to an opponent robot, and whom it was."""
    alliance = timeline.get("alliance")
    half = geometry["field_length_ft"] / 2
    deep = sum(1 for r in rows if r["phase"] in ("teleop", "endgame") and r["ax"] is not None
               and r["ax"] > half)
    if alliance is None:
        return {"opponent_half_s": round(deep * step, 1), "near_opponent_s": None, "marked": None}
    opponents = [t for t in all_timelines if t.get("alliance") not in (None, alliance)]
    indexed = {t["robot_key"]: {round(r["t"], 1): r for r in all_rows[t["robot_key"]] if r["x"] is not None}
               for t in opponents}
    close: dict[str, int] = {}
    for r in rows:
        if r["phase"] not in ("teleop", "endgame") or r["ax"] is None or r["ax"] <= half:
            continue
        for opponent in opponents:
            other = indexed[opponent["robot_key"]].get(round(r["t"], 1))
            if other and math.dist((r["x"], r["y"]), (other["x"], other["y"])) <= DEFENSE_RADIUS_FT:
                label = str(opponent["team"]) if opponent.get("team") else opponent["robot_key"]
                close[label] = close.get(label, 0) + 1
    marked = max(close, key=close.get) if close else None
    return {
        "opponent_half_s": round(deep * step, 1),
        "near_opponent_s": round(sum(close.values()) * step, 1),
        "marked": marked,
        "marked_s": round(close[marked] * step, 1) if marked else None,
    }


def _endgame(launches, positioned, season, match_seconds, official=None) -> dict:
    endgame_from = match_seconds - float(season.get("endgame_seconds", 0))
    last = max((l["mt"] for l in launches if l["mt"] is not None), default=None)
    final = positioned[-1] if positioned else None
    # The climb is the official per-robot result (TBA, via official.json): video from the stands
    # cannot see how high a robot hangs. Where it ended up is the video's part.
    official = official or {}
    no_climb = set(season.get("no_climb_values", []))
    level = official.get("endgame_climb")
    return {
        "last_launch_mt": last,
        "stopped_scoring_before_endgame_s": round(endgame_from - last, 1) if last is not None else None,
        "final_position": {"ax": final["ax"], "ay": final["ay"], "zone": final["zone"],
                           "lane": final["lane"], "mt": final["mt"]} if final else None,
        "climb": level,
        "climbed": None if level is None else level not in no_climb,
        "auto_climb": official.get("auto_climb"),
        "climb_points": _climb_points(season, official) if official else None,
    }


def _climb_points(season, official) -> int | None:
    """Tower points from the official per-robot levels and the season's measured climb values."""
    values = season.get("climb_points") or {}
    total, known = 0, False
    for phase, field in (("auto", "auto_climb"), ("endgame", "endgame_climb")):
        level = official.get(field)
        if level is not None:
            known = True
            total += int((values.get(phase) or {}).get(level, 0))
    return total if known else None
