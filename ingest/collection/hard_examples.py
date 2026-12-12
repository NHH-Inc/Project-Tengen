"""Turn every analysed match into labelling work: the frames the detector got wrong.

`label_pack.py` samples frames evenly, which was right when the detector was blind everywhere.
v3 is not blind any more (0 of 400 held-out frames empty), so an even sample is now mostly frames
it already gets right, and a person's labelling time is spent confirming. The frames that still
teach are the ones where tracking shows the detector failed, and an analysed match already
records where those are:

  * **vanished**: a track ends, or begins, away from the edges of the view and away from the clip
    boundaries. A robot does not teleport, so the detector lost it (or invented it).
  * **hole**: a track goes unobserved for a stretch inside its own lifetime with no camera cut
    listed. The robot was there and was missed.
  * **count_drop**: fewer robots are being tracked than usual for this match. Several were
    missed at once, usually a crowd or an occlusion the model has not learned.
  * **flicker**: a track shorter than a second. Almost always a false positive on a field
    element, a person, or a bumper reflection.
  * **undersized**: a track whose boxes are far smaller than this match's robots. On a real
    Championship match one sat at the alliance wall for 70 s at a fifth of a robot's width,
    holding one of the six identity slots while a real robot went untracked.
  * **static**: a robot-sized track that does not move for twenty seconds or more. On Space
    Coast Showdown three tracks sat on the roof trusses for most of the match. A robot that
    truly parks that long is rare, and a frame of it costs a labeller one box.

Moments are ranked, spread out in time (consecutive frames teach one thing many times), and
written as an ordinary label pack. The same rule applies as for every pack: every robot boxed, or
the frame skipped.

    python -m ingest.collection.hard_examples data/desktop/runs --out data/label-packs/hard-1 \\
        --per-match 25 --model data/robot-v3.onnx
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from .label_pack import PROPOSAL_CONFIDENCE, PackStats, build

#: A box centre this close to the edge of the analysed view may simply have left it.
EDGE_MARGIN = 0.08
#: Ignore track starts and ends this close to the clip boundaries: that is the clip, not the model.
CLIP_MARGIN_S = 2.0
#: An unobserved stretch inside a track at least this long is a hole worth a frame.
HOLE_S = 0.8
#: A track shorter than this is a flicker.
FLICKER_S = 1.0
#: Robot count this far below the match's median count is a drop.
COUNT_DROP = 2
#: A track whose median box width is below this share of the match's median is not a robot.
UNDERSIZED_SHARE = 0.4
#: A track whose box centre stays within this distance (frame shares) for STATIC_S is static.
STATIC_SPREAD = 0.02
STATIC_S = 20.0
#: Frames chosen from one match are at least this far apart.
MIN_GAP_S = 2.0

#: Higher first: a missed robot that later reappears is the clearest lesson.
#: A box this far outside the field (feet, via the homography) is not on the field.
OFF_FIELD_MARGIN_FT = 2.0
#: ...and a track must spend this long out there: one bad projection is the homography, not the model.
OFF_FIELD_S = 1.5

PRIORITY = {"hole": 0, "vanished": 1, "off_field": 2, "undersized": 3, "static": 4, "count_drop": 5,
            "flicker": 6}


@dataclass(frozen=True)
class Moment:
    t: float
    reason: str
    track_id: int | None
    severity: float


def _near_edge(box: dict) -> bool:
    cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
    return min(cx, cy, 1 - cx, 1 - cy) < EDGE_MARGIN


def _in_gap(a: float, b: float, gaps) -> bool:
    return any(g.get("start", 0) < b and g.get("end", 0) > a for g in gaps)


def _off_field(box: dict, field: tuple[float, float], margin: float = OFF_FIELD_MARGIN_FT) -> bool:
    x, y = box.get("field_x"), box.get("field_y")
    if x is None or y is None:
        return False
    length, width = field
    return x < -margin or y < -margin or x > length + margin or y > width + margin


def _off_field_spans(boxes: list[dict], field: tuple[float, float]) -> list[tuple[float, float]]:
    """Stretches of at least OFF_FIELD_S where the box maps outside the field."""
    spans, start, last = [], None, None
    for box in boxes:
        if _off_field(box, field):
            start = box["t"] if start is None else start
            last = box["t"]
        elif start is not None:
            if last - start >= OFF_FIELD_S:
                spans.append((start, last))
            start = None
    if start is not None and last - start >= OFF_FIELD_S:
        spans.append((start, last))
    return spans


def find_moments(tracks: list[dict], duration: float, sample_rate: float | None = None,
                 field: tuple[float, float] | None = None) -> list[Moment]:
    """Every moment worth a human look in one match, unranked.

    `field` is (length, width) in feet from the season config. With it, a robot-labelled box the
    homography puts outside the field -- a drive team, field staff, a spectator -- is a false
    positive worth a frame (`off_field`): a hard negative the next model learns to leave alone."""
    moments: list[Moment] = []
    sightings = []
    widths = sorted(b["w"] for track in tracks for b in track.get("boxes", []))
    typical_width = widths[len(widths) // 2] if widths else 0.0
    for track in tracks:
        boxes = sorted(track.get("boxes", []), key=lambda b: b["t"])
        if not boxes:
            continue
        gaps = track.get("gaps", [])
        first, last = boxes[0], boxes[-1]
        sightings.append([b["t"] for b in boxes])
        length = last["t"] - first["t"]
        if length < FLICKER_S:
            moments.append(Moment(first["t"], "flicker", track.get("track_id"), FLICKER_S - length))
            continue
        own_width = sorted(b["w"] for b in boxes)[len(boxes) // 2]
        if typical_width and own_width < UNDERSIZED_SHARE * typical_width:
            # One frame per ten seconds of its life: the lesson is the same object, so a few will do.
            for k in range(max(1, int(length // 10))):
                moments.append(Moment(round(first["t"] + (k + 0.5) * length / max(1, int(length // 10)), 3),
                                      "undersized", track.get("track_id"), 1 - own_width / typical_width))
            continue
        if field:
            for start, end in _off_field_spans(boxes, field):
                moments.append(Moment(round((start + end) / 2, 3), "off_field", track.get("track_id"), end - start))
        for start, end in _still_spans(boxes):
            moments.append(Moment(round((start + end) / 2, 3), "static", track.get("track_id"),
                                  end - start))
        if first["t"] > CLIP_MARGIN_S and not _near_edge(first):
            moments.append(Moment(first["t"], "vanished", track.get("track_id"), 1.0))
        if last["t"] < duration - CLIP_MARGIN_S and not _near_edge(last):
            moments.append(Moment(last["t"] + 0.2, "vanished", track.get("track_id"), 1.0))
        for a, b in zip(boxes, boxes[1:]):
            hole = b["t"] - a["t"]
            if hole >= HOLE_S and not _in_gap(a["t"], b["t"], gaps):
                # Just after the last sighting: the robot is still where it was, unboxed.
                moments.append(Moment(round(a["t"] + min(0.3, hole / 2), 3), "hole",
                                      track.get("track_id"), hole))

    if sightings and duration > 0:
        # Count robots actually seen near each instant, not robots whose track merely spans it:
        # a track with a hole is exactly the robot the detector failed to see.
        def seen(times, t):
            i = bisect_left(times, t - 0.5)
            return i < len(times) and times[i] <= t + 0.5

        counts = []
        t = CLIP_MARGIN_S
        while t < duration - CLIP_MARGIN_S:
            counts.append((t, sum(1 for times in sightings if seen(times, t))))
            t += 1.0
        typical = median(c for _, c in counts) if counts else 0
        for t, count in counts:
            if typical - count >= COUNT_DROP:
                moments.append(Moment(t, "count_drop", None, float(typical - count)))
    return moments


def _still_spans(boxes: list[dict]) -> list[tuple[float, float]]:
    """Stretches of at least STATIC_S where the box centre stays within STATIC_SPREAD."""
    spans, anchor = [], 0
    centres = [(b["x"] + b["w"] / 2, b["y"] + b["h"] / 2) for b in boxes]
    for i in range(1, len(boxes) + 1):
        moved = i == len(boxes) or max(abs(centres[i][0] - centres[anchor][0]),
                                       abs(centres[i][1] - centres[anchor][1])) > STATIC_SPREAD
        if moved:
            if boxes[i - 1]["t"] - boxes[anchor]["t"] >= STATIC_S:
                spans.append((boxes[anchor]["t"], boxes[i - 1]["t"]))
            anchor = i
    return spans


def select(moments: list[Moment], limit: int, gap: float = MIN_GAP_S) -> list[Moment]:
    """Up to `limit` moments, never two within `gap` seconds, taking the reasons in turn.

    Strict priority filled whole packs with one kind of mistake (on a real match, 25 of 25 were
    holes). Taking the best remaining moment of each reason in turn keeps every failure mode in
    front of a labeller, which is what the next model needs to learn from.
    """
    queues = {reason: sorted((m for m in moments if m.reason == reason), key=lambda m: (-m.severity, m.t))
              for reason in sorted(PRIORITY, key=PRIORITY.get)}
    chosen: list[Moment] = []
    while len(chosen) < limit and any(queues.values()):
        for reason, queue in queues.items():
            while queue:
                moment = queue.pop(0)
                if all(abs(moment.t - other.t) >= gap for other in chosen):
                    chosen.append(moment)
                    break
            if len(chosen) >= limit:
                break
    return sorted(chosen, key=lambda m: m.t)


def _field_size(job: dict) -> tuple[float, float] | None:
    """(length, width) in feet from the job's season config, if there is one."""
    season = job.get("season")
    path = Path(__file__).resolve().parents[2] / "contracts" / "seasons" / f"{season}.json"
    if not season or not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("field_length_ft") and config.get("field_width_ft"):
        return float(config["field_length_ft"]), float(config["field_width_ft"])
    return None


def _video_for(run: Path, job: dict) -> Path | None:
    for candidate in (run / "segment.mp4", Path(job.get("local_path") or "")):
        if candidate and candidate.is_file():
            return candidate
    return None


def frames_at(video: Path, name: str, times: list[float]):
    """Decode the requested instants by reading forward, never seeking (see label_pack)."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    targets = {int(round(t * fps)): t for t in times}
    index, last = 0, max(targets) if targets else -1
    while index <= last:
        ok, frame = capture.read()
        if not ok:
            break
        if index in targets:
            yield name, targets[index], frame
        index += 1
    capture.release()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path,
                        help="analysed match folders, or folders containing them")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--per-match", type=int, default=25)
    parser.add_argument("--model", type=Path, help="ONNX detector for pre-filled proposals")
    args = parser.parse_args(argv)

    runs = []
    for path in args.runs:
        runs.extend([path] if (path / "tracks.jsonl").exists()
                    else sorted(p.parent for p in path.glob("*/tracks.jsonl")))

    detector = None
    if args.model:
        from .detect_runner import OnnxDetector
        detector = OnnxDetector(model_path=str(args.model), confidence_threshold=PROPOSAL_CONFIDENCE)
    from .frame_quality import measure_image

    stats = PackStats(segments=len(runs))
    reasons: dict[str, dict] = {}
    frames = []
    for run in runs:
        job = json.loads((run / "job.json").read_text(encoding="utf-8")) if (run / "job.json").exists() else {}
        video = _video_for(run, job)
        if video is None:
            print(f"  {run.name}: video not found, skipped")
            continue
        tracks = [json.loads(line) for line in (run / "tracks.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        duration = float(job.get("duration") or max((b["t"] for t in tracks for b in t["boxes"]), default=0))
        chosen = select(find_moments(tracks, duration, field=_field_size(job)), args.per_match)
        name = f"{job.get('match_id') or run.name}".replace("/", "_")
        by_reason: dict[str, int] = {}
        for moment in chosen:
            by_reason[moment.reason] = by_reason.get(moment.reason, 0) + 1
            reasons[f"{name}_{int(round(moment.t * 1000)):08d}"] = {
                "reason": moment.reason, "track_id": moment.track_id, "t_seconds": moment.t,
                "run": str(run)}
        print(f"  {name}: {len(chosen)} frames " + ", ".join(f"{k} {v}" for k, v in sorted(by_reason.items())))
        frames.append(frames_at(video, name, [m.t for m in chosen]))

    def chained():
        for source in frames:
            yield from source

    build(chained(), args.out, detector=detector, stats=stats, quality_check=measure_image)
    (args.out / "hard_examples.json").write_text(json.dumps(reasons, indent=1), encoding="utf-8")
    print(f"\nwrote {stats.frames_written} frames to {args.out}; reasons in hard_examples.json")
    if stats.rejected_reasons:
        print("  rejected: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.rejected_reasons.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
