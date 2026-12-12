"""Hindsight relabel: name every robot after the match, using the whole match as evidence.

Live identity has to commit with what it has seen so far, so a bad read early in a track, or two
robots trading places behind a third, becomes minutes of a wrong team. After the match there is no
such pressure. This pass throws the live labels away and starts again:

  1. **Windows.** Every track is cut into short windows (<= WINDOW_S), splitting wherever the
     track has a gap or jumps further than a robot can move. A window is short enough that it is
     almost certainly one robot -- which a whole track is not.
  2. **Read each window.** Bumper colour gives its alliance; every digit read in it votes for one
     of that alliance's three teams (the roster turns open OCR into a three-way choice).
  3. **Lineup card.** Windows whose vote is decisive become anchors: known photos of known teams.
  4. **Fill in the rest**, each step only where the evidence is unambiguous:
       - continuity: an unsure window between anchors of the same team on the same track, with
         no jump in between, is that team;
       - elimination: if the other two robots of its alliance are named at the same moment, it is
         the third;
       - appearance (optional): closest anchor in embedding space, by a clear margin.
  5. **One robot per team per moment.** Concurrent windows claiming the same team are resolved
     by evidence weight; the loser goes back to unknown rather than becoming a duplicate.

Then tracks are split wherever the label changes, so an identity swap *inside* a track becomes two
correctly named tracks. Anything still unsure stays unnamed: a blank is one click for a human, a
confident wrong name is invisible.

Pure Python over plain dicts, so it runs anywhere and every rule is tested on its own.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..team_id import score_read

WINDOW_S = 4.0            #: longest window
GAP_S = 0.6               #: a hole this long in a track starts a new window
JUMP_PX_PER_S = 1800.0    #: faster than this across the image is a different robot, not motion
JUMP_FT_PER_S = 22.0      #: same, in field coordinates (top robot speeds are ~18 ft/s)
ANCHOR_MIN_VOTES = 2.0
ANCHOR_MIN_SHARE = 0.75
ANCHOR_MIN_MARGIN = 0.4
CONTINUITY_MAX_GAP_S = 12.0  #: an unsure stretch longer than this between anchors is not bridged
APPEARANCE_MIN_SIM = 0.80
APPEARANCE_MIN_MARGIN = 0.06


@dataclass
class Window:
    track_id: int
    index: int
    start: float
    end: float
    boxes: list[dict]
    alliance: str | None = None
    votes: dict[int, float] = field(default_factory=dict)
    team: int | None = None
    confidence: float = 0.0
    source: str = "none"   # anchor | continuity | elimination | appearance | none
    embedding: list[float] | None = None

    def overlaps(self, other: "Window") -> bool:
        return min(self.end, other.end) - max(self.start, other.start) > 0.05


def _centre(box: dict) -> tuple[float, float] | None:
    """Field position in feet, when this box has one (null when the homography did not cover it)."""
    x, y = box.get("field_x"), box.get("field_y")
    if x is None or y is None:
        return None
    return float(x), float(y)


#: Pixel jump threshold for boxes in normalised (0-1) image coordinates: a frame-width per second.
JUMP_SHARE_PER_S = 1.0


def _pixel_centre(box: dict) -> tuple[float, float, bool] | None:
    """(cx, cy, normalised?) from either box convention in this repo."""
    if all(box.get(k) is not None for k in ("x1", "y1", "x2", "y2")):
        return (float(box["x1"]) + float(box["x2"])) / 2, (float(box["y1"]) + float(box["y2"])) / 2, False
    if all(box.get(k) is not None for k in ("x", "y", "w", "h")):
        cx, cy = float(box["x"]) + float(box["w"]) / 2, float(box["y"]) + float(box["h"]) / 2
        return cx, cy, max(abs(float(box["w"])), abs(float(box["h"]))) <= 1.0


def _jumped(a: dict, b: dict) -> bool:
    dt = max(float(b["t"]) - float(a["t"]), 1e-3)
    fa, fb = _centre(a), _centre(b)
    if fa and fb:
        return math.dist(fa, fb) / dt > JUMP_FT_PER_S
    pa, pb = _pixel_centre(a), _pixel_centre(b)
    if pa and pb:
        limit = JUMP_SHARE_PER_S if (pa[2] and pb[2]) else JUMP_PX_PER_S
        return math.dist(pa[:2], pb[:2]) / dt > limit
    return False


def cut_windows(track: dict, window_s: float = WINDOW_S) -> list[Window]:
    """Split one track into windows at gaps, jumps and every `window_s` seconds."""
    boxes = sorted(track.get("boxes", []), key=lambda b: float(b["t"]))
    # Tracks are sampled at whatever rate the analyzer ran (0.5 s steps are common), so a "gap" is
    # relative to this track's own sampling interval, never shorter than GAP_S.
    steps = sorted(float(b["t"]) - float(a["t"]) for a, b in zip(boxes, boxes[1:]) if float(b["t"]) > float(a["t"]))
    gap = max(GAP_S, 1.6 * steps[len(steps) // 2]) if steps else GAP_S
    windows: list[Window] = []
    current: list[dict] = []
    for box in boxes:
        if current:
            prev = current[-1]
            if (float(box["t"]) - float(prev["t"]) > gap or _jumped(prev, box)
                    or float(box["t"]) - float(current[0]["t"]) >= window_s):
                windows.append(current)
                current = []
        current.append(box)
    if current:
        windows.append(current)
    return [Window(track_id=int(track["track_id"]), index=i, start=float(w[0]["t"]), end=float(w[-1]["t"]), boxes=w)
            for i, w in enumerate(windows)]


def read_windows(windows: list[Window], reads: dict[int, list[tuple[float, str | None, list[str]]]],
                 roster: dict[str, list[int]]) -> None:
    """Attach alliance + roster votes to each window from timed reads.

    `reads`: track_id -> [(t, alliance observation or None, [digit strings])]."""
    by_track: dict[int, list[Window]] = defaultdict(list)
    for w in windows:
        by_track[w.track_id].append(w)
    for track_id, track_windows in by_track.items():
        for t, colour, digits in reads.get(track_id, []):
            w = next((w for w in track_windows if w.start - 0.05 <= t <= w.end + 0.05), None)
            if w is None:
                continue
            w.__dict__.setdefault("_colours", []).append(colour)
            w.__dict__.setdefault("_digits", []).extend(digits)
    for w in windows:
        colours = Counter(c for c in w.__dict__.pop("_colours", []) if c)
        if colours:
            winner, count = colours.most_common(1)[0]
            w.alliance = winner if count >= 0.6 * sum(colours.values()) else None
        candidates = roster.get(w.alliance) if w.alliance else None
        if not candidates:
            candidates = sorted({t for teams in roster.values() for t in teams})
        votes: dict[int, float] = defaultdict(float)
        for digits in w.__dict__.pop("_digits", []):
            chosen = score_read(digits, candidates)
            if chosen is not None:
                votes[chosen[0]] += chosen[1]
        w.votes = dict(votes)


def _decisive(votes: dict[int, float]) -> tuple[int | None, float]:
    total = sum(votes.values())
    if total < ANCHOR_MIN_VOTES:
        return None, 0.0
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    share = ranked[0][1] / total
    margin = share - (ranked[1][1] / total if len(ranked) > 1 else 0.0)
    if share >= ANCHOR_MIN_SHARE and margin >= ANCHOR_MIN_MARGIN:
        return ranked[0][0], share
    return None, share


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def relabel(windows: list[Window], roster: dict[str, list[int]]) -> list[Window]:
    """Steps 3-5: anchors, continuity, elimination, appearance, then one-robot-per-team."""
    team_alliance = {t: side for side, teams in roster.items() for t in teams}
    # 3. anchors
    for w in windows:
        team, share = _decisive(w.votes)
        if team is not None and (w.alliance is None or team_alliance.get(team) == w.alliance):
            w.team, w.confidence, w.source = team, round(share, 3), "anchor"
            w.alliance = w.alliance or team_alliance.get(team)
    _resolve_duplicates(windows)

    # 4a. continuity within a track: bridge unsure windows between two anchors of the same team
    by_track: dict[int, list[Window]] = defaultdict(list)
    for w in windows:
        by_track[w.track_id].append(w)
    for track_windows in by_track.values():
        track_windows.sort(key=lambda w: w.start)
        named = [i for i, w in enumerate(track_windows) if w.team is not None]
        for a, b in zip(named, named[1:]):
            left, right = track_windows[a], track_windows[b]
            if left.team != right.team or right.start - left.end > CONTINUITY_MAX_GAP_S:
                continue
            between = track_windows[a + 1:b]
            if any(_jumped(x.boxes[-1], y.boxes[0]) for x, y in zip([left, *between], [*between, right])):
                continue
            for w in between:
                if w.team is None:
                    w.team, w.confidence, w.source = left.team, round(min(left.confidence, right.confidence) * 0.9, 3), "continuity"
                    w.alliance = w.alliance or left.alliance
        # Track ends: one unsure window right before the first / after the last name, joined
        # without a gap or jump and with no votes for anyone else, is the same robot.
        for i, w in enumerate(track_windows):
            if w.team is not None:
                continue
            for j in (i - 1, i + 1):
                if not 0 <= j < len(track_windows):
                    continue
                other = track_windows[j]
                if other.team is None or other.source not in ("anchor", "continuity"):
                    continue
                first, second = (other, w) if j < i else (w, other)
                if second.start - first.end > GAP_S or _jumped(first.boxes[-1], second.boxes[0]):
                    continue
                if any(team != other.team for team in w.votes):
                    continue
                w.team, w.confidence, w.source = other.team, round(other.confidence * 0.8, 3), "continuity"
                w.alliance = w.alliance or other.alliance
                break
    _resolve_duplicates(windows)

    # 4b. elimination: two of an alliance named at this moment -> the third
    for w in windows:
        if w.team is not None or w.alliance not in roster:
            continue
        concurrent = {o.team for o in windows if o is not w and o.team is not None and o.alliance == w.alliance and o.overlaps(w)}
        remaining = [t for t in roster[w.alliance] if t not in concurrent]
        if len(concurrent) >= 2 and len(remaining) == 1:
            w.team, w.confidence, w.source = remaining[0], 0.7, "elimination"
    _resolve_duplicates(windows)

    # 4c. appearance against the lineup card -- only if the embedder proves itself on this match
    card: dict[int, list[list[float]]] = defaultdict(list)
    for w in windows:
        if w.source == "anchor" and w.embedding:
            card[w.team].append(w.embedding)
    if card and appearance_check(windows, roster)["trusted"]:
        for w in windows:
            if w.team is not None or not w.embedding:
                continue
            candidates = roster.get(w.alliance) if w.alliance in roster else list(card)
            team = _appearance_pick(w, card, candidates)
            if team is not None:
                busy = any(o.team == team and o.overlaps(w) for o in windows if o is not w)
                if not busy:
                    best = max(_cosine(w.embedding, e) for e in card[team])
                    w.team, w.confidence, w.source = team, round(best * 0.8, 3), "appearance"
    _resolve_duplicates(windows)
    return windows


APPEARANCE_CHECK_MIN = 5          #: anchors the embedder must name in the self-check
APPEARANCE_CHECK_PRECISION = 0.9  #: ...and how many of them it must get right


def _appearance_pick(w: "Window", card: dict[int, list[list[float]]], candidates) -> int | None:
    scored = sorted(((max(_cosine(w.embedding, e) for e in card[t]), t) for t in candidates if card.get(t)),
                    reverse=True)
    if not scored:
        return None
    best, team = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    return team if best >= APPEARANCE_MIN_SIM and best - second >= APPEARANCE_MIN_MARGIN else None


def appearance_check(windows: list["Window"], roster: dict[str, list[int]]) -> dict:
    """Leave-one-track-out on this match's anchors: would appearance have named them correctly?

    An embedder that cannot separate this match's robots (the classical descriptor on real
    broadcast footage: same-team and other-team similarity both ~0.94) must not name anything.
    Measured per match, because lighting, zoom and robot designs change what is separable."""
    anchors = [w for w in windows if w.source == "anchor" and w.embedding]
    named = right = 0
    for w in anchors:
        card: dict[int, list[list[float]]] = defaultdict(list)
        for o in anchors:
            if o.track_id != w.track_id:
                card[o.team].append(o.embedding)
        candidates = roster.get(w.alliance) if w.alliance in roster else list(card)
        pick = _appearance_pick(w, card, candidates)
        if pick is not None:
            named += 1
            right += pick == w.team
    precision = right / named if named else 0.0
    return {"anchors": len(anchors), "named": named, "right": right, "precision": round(precision, 3),
            "trusted": named >= APPEARANCE_CHECK_MIN and precision >= APPEARANCE_CHECK_PRECISION}


def _weight(w: Window) -> float:
    order = {"anchor": 3.0, "continuity": 2.0, "elimination": 1.5, "appearance": 1.0}
    return order.get(w.source, 0.0) + w.confidence + 0.01 * sum(w.votes.values())


def _resolve_duplicates(windows: list[Window]) -> None:
    """A team cannot be two robots at once: keep the best-evidenced claim, blank the rest."""
    by_team: dict[int, list[Window]] = defaultdict(list)
    for w in windows:
        if w.team is not None:
            by_team[w.team].append(w)
    for claims in by_team.values():
        claims.sort(key=_weight, reverse=True)
        kept: list[Window] = []
        for w in claims:
            if any(w.overlaps(k) and w.track_id != k.track_id for k in kept):
                w.team, w.confidence, w.source = None, 0.0, "none"
            else:
                kept.append(w)


def split_tracks(tracks: list[dict], windows: list[Window]) -> list[dict]:
    """New tracks, split wherever the hindsight label changes along a track."""
    next_id = max((int(t["track_id"]) for t in tracks), default=0) + 1
    by_track: dict[int, list[Window]] = defaultdict(list)
    for w in windows:
        by_track[w.track_id].append(w)
    out = []
    for track in tracks:
        tws = sorted(by_track.get(int(track["track_id"]), []), key=lambda w: w.start)
        if not tws:
            out.append(dict(track))
            continue
        runs: list[list[Window]] = []
        for w in tws:
            if runs and runs[-1][-1].team == w.team:
                runs[-1].append(w)
            else:
                runs.append([w])
        for k, run in enumerate(runs):
            piece = {key: value for key, value in track.items() if key != "boxes"}
            if k > 0:
                piece["track_id"] = next_id
                next_id += 1
            piece["split_from"] = int(track["track_id"]) if len(runs) > 1 else None
            piece["boxes"] = [b for w in run for b in w.boxes]
            team = run[0].team
            piece["team"] = team
            piece["alliance"] = next((w.alliance for w in run if w.alliance), track.get("alliance"))
            seconds = sum(max(w.end - w.start, 0.1) for w in run)
            piece["team_confidence"] = (round(sum(w.confidence * max(w.end - w.start, 0.1) for w in run) / seconds, 3)
                                        if team is not None else None)
            piece["identity_status"] = "hindsight" if team is not None else "review"
            piece["identity_sources"] = dict(Counter(w.source for w in run))
            out.append(piece)
    return sorted(out, key=lambda t: (min((float(b["t"]) for b in t["boxes"]), default=0.0), int(t["track_id"])))


def hindsight(tracks: list[dict], reads: dict[int, list[tuple[float, str | None, list[str]]]],
              roster: dict[str, list[int]], embeddings: dict[tuple[int, int], list[float]] | None = None) -> dict:
    """The whole pass. Returns the relabelled tracks and a summary of how each second was named."""
    windows = [w for track in tracks for w in cut_windows(track)]
    read_windows(windows, reads, roster)
    for w in windows:
        if embeddings and (w.track_id, w.index) in embeddings:
            w.embedding = embeddings[(w.track_id, w.index)]
    relabel(windows, roster)
    check = appearance_check(windows, roster) if any(w.embedding for w in windows) else None
    seconds: dict[str, float] = defaultdict(float)
    for w in windows:
        seconds[w.source] += max(w.end - w.start, 0.1)
    total = sum(seconds.values()) or 1.0
    return {
        "tracks": split_tracks(tracks, windows),
        "windows": windows,
        "named_share": round(1.0 - seconds.get("none", 0.0) / total, 3),
        "seconds_by_source": {k: round(v, 1) for k, v in seconds.items()},
        "appearance_check": check,
    }


class IdentityLock:
    """Live identity for one track, Parallax-style hysteresis: a team locks after LOCK agreeing
    reads and unlocks only after UNLOCK reads that contradict it, so one bad read cannot flip a
    robot's name and one good read cannot name it."""

    LOCK = 3
    UNLOCK = 2

    def __init__(self) -> None:
        self.team: int | None = None
        self._streak: tuple[int | None, int] = (None, 0)
        self._against = 0

    def observe(self, team: int | None) -> int | None:
        if team is None:
            return self.team
        if self.team is None:
            candidate, count = self._streak
            count = count + 1 if candidate == team else 1
            self._streak = (team, count)
            if count >= self.LOCK:
                self.team, self._against = team, 0
        elif team == self.team:
            self._against = 0
        else:
            self._against += 1
            if self._against >= self.UNLOCK:
                self.team, self._against = None, 0
                self._streak = (team, self._against + 1)
        return self.team
