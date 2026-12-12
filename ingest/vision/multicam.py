"""Fuse several camera views into one set of robots on the field.

One broadcast camera loses robots behind each other, behind field elements and off the edge of a
zoomed shot. Two or three calibrated views of the same moment rarely all lose the same robot. Once
each view's boxes are in field coordinates (ingest/collection/homography.py), "the same robot seen
twice" is simply "two points within a robot-width of each other", which is what this does:

  * **health** -- a camera that was bumped or re-zoomed still produces confident field positions,
    just wrong ones. Each camera is checked against the consensus of the others; one that is
    consistently offset is dropped for the rest of the clip instead of poisoning the fusion.
  * **fuse** -- per instant, detections from different cameras within MERGE_FT are clustered into
    one robot (one camera never contributes two detections to one robot: those are two robots).
    The fused position is a confidence- and accuracy-weighted mean; team and alliance reads from
    every view vote together, so a number legible in only one view names the robot in all.
  * **panels** -- some broadcasts show two or three camera feeds side by side or stacked in one
    frame. `find_panels` finds the seams so each panel can be calibrated as its own camera.

Pure Python + numpy; works on plain dicts so it runs anywhere and is tested on its own.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

MERGE_FT = 3.0            #: detections closer than this (one robot's width) are the same robot
BUCKET_S = 0.1            #: detections within one bucket are "the same instant"
HEALTH_MIN_PAIRS = 20     #: matches needed before a camera can be judged
HEALTH_MAX_OFFSET_FT = 2.5  #: median disagreement with the other cameras above this -> moved


@dataclass
class Detection:
    camera: str
    t: float
    x: float
    y: float
    confidence: float = 1.0
    team: int | None = None
    alliance: str | None = None
    error_ft: float = 0.5   #: the camera's calibration error; worse calibration, less weight

    @property
    def weight(self) -> float:
        return max(self.confidence, 1e-3) / (0.25 + self.error_ft ** 2)


@dataclass
class FusedRobot:
    t: float
    x: float
    y: float
    confidence: float
    cameras: list[str]
    team: int | None = None
    alliance: str | None = None
    team_votes: dict[int, float] = field(default_factory=dict)


def _bucket(t: float) -> int:
    return int(round(t / BUCKET_S))


def _cluster(dets: list[Detection]) -> list[list[Detection]]:
    """Greedy agglomerative clustering, nearest pairs first, never two detections of one camera."""
    clusters: list[list[Detection]] = [[d] for d in dets]

    def centre(c):
        w = sum(d.weight for d in c)
        return sum(d.x * d.weight for d in c) / w, sum(d.y * d.weight for d in c) / w

    while True:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a, b = clusters[i], clusters[j]
                if {d.camera for d in a} & {d.camera for d in b}:
                    continue
                dist = math.dist(centre(a), centre(b))
                if dist <= MERGE_FT and (best is None or dist < best[0]):
                    best = (dist, i, j)
        if best is None:
            return clusters
        _, i, j = best
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]


def camera_health(dets: list[Detection]) -> dict[str, dict]:
    """Per camera: median offset to the nearest detection of the other cameras at the same instant.

    With three or more cameras, a moved camera stands out because the others still agree; with two,
    the one with the worse stated calibration error takes the blame."""
    by_instant: dict[int, list[Detection]] = defaultdict(list)
    for d in dets:
        by_instant[_bucket(d.t)].append(d)
    offsets: dict[str, list[float]] = defaultdict(list)
    for group in by_instant.values():
        cams = {d.camera for d in group}
        if len(cams) < 2:
            continue
        for d in group:
            others = [o for o in group if o.camera != d.camera]
            nearest = min(math.dist((d.x, d.y), (o.x, o.y)) for o in others)
            if nearest <= 3 * HEALTH_MAX_OFFSET_FT + MERGE_FT:  # ignore robots only this camera sees
                offsets[d.camera].append(nearest)
    cameras = sorted({d.camera for d in dets})
    report = {}
    for cam in cameras:
        values = sorted(offsets.get(cam, []))
        median = values[len(values) // 2] if values else None
        report[cam] = {"pairs": len(values), "median_offset_ft": None if median is None else round(median, 2),
                       "healthy": True}
    judged = [c for c in cameras if report[c]["pairs"] >= HEALTH_MIN_PAIRS]
    if len(judged) >= 3:
        for cam in judged:
            report[cam]["healthy"] = report[cam]["median_offset_ft"] <= HEALTH_MAX_OFFSET_FT
        # If every camera "disagrees", the scene is just busy: keep them all.
        if not any(report[c]["healthy"] for c in judged):
            for c in judged:
                report[c]["healthy"] = True
    elif len(judged) == 2:
        a, b = judged
        if max(report[a]["median_offset_ft"], report[b]["median_offset_ft"]) > HEALTH_MAX_OFFSET_FT:
            error = {c: max((d.error_ft for d in dets if d.camera == c), default=0.0) for c in judged}
            worse = max(judged, key=lambda c: error[c])
            if error[a] != error[b]:
                report[worse]["healthy"] = False
    return report


def fuse(dets: list[Detection], health: dict[str, dict] | None = None) -> list[FusedRobot]:
    """One FusedRobot per robot per instant, from every healthy camera's detections."""
    health = health if health is not None else camera_health(dets)
    usable = [d for d in dets if health.get(d.camera, {}).get("healthy", True)]
    by_instant: dict[int, list[Detection]] = defaultdict(list)
    for d in usable:
        by_instant[_bucket(d.t)].append(d)
    out: list[FusedRobot] = []
    for bucket in sorted(by_instant):
        for cluster in _cluster(by_instant[bucket]):
            w = sum(d.weight for d in cluster)
            votes: dict[int, float] = defaultdict(float)
            for d in cluster:
                if d.team is not None:
                    votes[d.team] += d.confidence
            colours = Counter(d.alliance for d in cluster if d.alliance)
            team = max(votes, key=votes.get) if votes else None
            if team is not None and len(votes) > 1:
                ranked = sorted(votes.values(), reverse=True)
                if ranked[0] < 1.5 * ranked[1]:
                    team = None  # views disagree: leave it to hindsight / a human
            out.append(FusedRobot(
                t=round(bucket * BUCKET_S, 3),
                x=round(sum(d.x * d.weight for d in cluster) / w, 3),
                y=round(sum(d.y * d.weight for d in cluster) / w, 3),
                confidence=round(1 - math.prod(1 - min(d.confidence, 0.999) for d in cluster), 3),
                cameras=sorted({d.camera for d in cluster}),
                team=team,
                alliance=colours.most_common(1)[0][0] if colours else None,
                team_votes=dict(votes),
            ))
    return out


def coverage(dets: list[Detection], fused: list[FusedRobot], expected: int = 6) -> dict:
    """How much of the robot-time each camera alone, and the fusion, accounts for."""
    instants = {_bucket(d.t) for d in dets}
    if not instants:
        return {}
    per_cam: dict[str, int] = defaultdict(int)
    for d in dets:
        per_cam[d.camera] += 1
    total = expected * len(instants)
    report = {cam: round(min(n / total, 1.0), 3) for cam, n in per_cam.items()}
    report["fused"] = round(min(len(fused) / total, 1.0), 3)
    return report


def find_panels(frame, min_share: float = 0.25) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) of each camera panel in a split-screen broadcast frame; the whole frame if none.

    A seam between two feeds is a straight line where the image changes abruptly along its *entire*
    length -- unlike an edge in a scene, which never spans the full frame. Columns (rows) whose
    absolute difference to their neighbour is high in nearly every row (column) are seams."""
    import numpy as np
    g = frame.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    h, w = g.shape

    def seams(diff: np.ndarray, length: int, span: int) -> list[int]:
        # diff: (length-1, span) abs differences between neighbouring lines
        strong = (diff > 25).mean(axis=1)
        cuts = [i + 1 for i, s in enumerate(strong) if s > 0.9]
        merged: list[int] = []
        for c in cuts:
            if not merged or c - merged[-1] > 3:
                merged.append(c)
        return [e for e in merged if all(abs(e - o) >= min_share * length for o in (0, length))]

    vertical = seams(np.abs(np.diff(g, axis=1)).T, w, h)
    horizontal = seams(np.abs(np.diff(g, axis=0)), h, w)
    xs, ys = [0, *vertical, w], [0, *horizontal, h]
    return [(xs[i], ys[j], xs[i + 1] - xs[i], ys[j + 1] - ys[j])
            for j in range(len(ys) - 1) for i in range(len(xs) - 1)]
