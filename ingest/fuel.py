"""Per-robot scoring for one analysed match: the scoreboard's points, shared among the shooters.

Counting game pieces into a goal from broadcast video is unreliable. The scoreboard is exact but
anonymous; launch detection knows who shot when but not whether it scored. This joins the two
(ingest/strategy/scoring_attribution.py): every rise in an alliance's score is shared among that
alliance's launches in the seconds before it, iterated so each robot's estimated accuracy
re-weights the sharing. What no launch explains (climbs, fouls, auto line points) stays in an
explicit "unattributed" bucket rather than being handed to a shooter.

    python -m ingest.fuel --run data/desktop/runs/<id>
    python -m ingest.fuel --run data/jobs/<id> --tracks tracks.attributed.jsonl --out fuel.json

Reads the scoreboard straight from the video (the same reader that finds the roster). Launches
come from shots.jsonl when present, else the shot_attempt events. A robot is its team number when
the track is attributed, else "track N" -- the split is still right, the name comes later.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .strategy.scoring_attribution import attribute, reconcile_with_official

SAMPLE_HZ = 2.0


def read_score_series(video: Path, fps: float, sample_hz: float = SAMPLE_HZ,
                      start: float = 0.0, end: float | None = None) -> list[tuple[float, int | None, int | None]]:
    """(t, red, blue) from the broadcast scoreboard, sampled in one sequential pass."""
    import cv2

    from .scoreboard import read_alliance_scores
    capture = cv2.VideoCapture(str(video))
    step = max(1, int(round(fps / sample_hz)))
    readings, index = [], 0
    first = int(start * fps)
    last = int(end * fps) if end else None
    while True:
        if last is not None and index > last:
            break
        if index >= first and (index - first) % step == 0:
            ok, frame = capture.read()
            if not ok:
                break
            red, blue = read_alliance_scores(frame)
            readings.append((round(index / fps, 3), red, blue))
        elif not capture.grab():  # skipped frames are not decoded into images
            break
        index += 1
    capture.release()
    return readings


def launches_from(run: Path, tracks: list[dict]) -> tuple[list[dict], Counter]:
    """Launch list for attribution, plus counts of what had to be dropped and why."""
    by_track = {int(t["track_id"]): t for t in tracks}
    for track in tracks:  # a merged/split track answers for every raw id it absorbed
        for raw in track.get("merged_track_ids", []) or []:
            by_track.setdefault(int(raw), track)
    dropped: Counter = Counter()
    shots_path = run / "shots.jsonl"
    rows: list[tuple[float, int | None, str | None]] = []
    if shots_path.is_file():
        for line in shots_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                shot = json.loads(line)
                rows.append((float(shot["launch_t_seconds"]), shot.get("robot_track_id"), shot.get("shot_id")))
    else:
        events_path = run / "events.jsonl"
        for line in events_path.read_text(encoding="utf-8").splitlines() if events_path.is_file() else []:
            if line.strip():
                event = json.loads(line)
                if event.get("event_type") == "shot_attempt":
                    rows.append((float(event["t_seconds"]), event.get("track_id"), None))
    launches = []
    for t, track_id, shot_id in rows:
        track = by_track.get(int(track_id)) if track_id is not None else None
        if track is None:
            dropped["no_robot"] += 1
            continue
        alliance = track.get("alliance")
        if alliance not in ("red", "blue"):
            dropped["no_alliance"] += 1
            continue
        robot = track.get("team") or f"track {track['track_id']}"
        launches.append({"t": t, "robot": robot, "alliance": alliance, "shot_id": shot_id})
    return launches, dropped


def run_fuel(run: Path, tracks_name: str | None = None, sample_hz: float = SAMPLE_HZ,
             readings: list | None = None) -> dict:
    job = json.loads((run / "job.json").read_text(encoding="utf-8"))
    candidates = [tracks_name] if tracks_name else ["tracks.attributed.jsonl", "tracks.jsonl"]
    tracks_path = next((run / n for n in candidates if n and (run / n).is_file()), None)
    if tracks_path is None:
        raise SystemExit(f"no tracks file in {run}")
    tracks = [json.loads(l) for l in tracks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    launches, dropped = launches_from(run, tracks)
    if readings is None:
        video = Path(job["local_path"])
        if not video.is_file():
            raise SystemExit(f"video not found: {video}")
        readings = read_score_series(video, float(job.get("fps") or 30.0), sample_hz)
    result = attribute(readings, launches)
    # Each launch with its share of the points, for the strategy layer's made-per-spot estimate.
    result["launches"] = [{"t": launch["t"], "shot_id": launch["shot_id"], "robot": launch["robot"],
                           "points": points}
                          for launch, points in zip(launches, result.pop("launch_credit"))]
    result["official"] = reconcile_with_official(result, job.get("tba_score"))
    result["readings_total"] = len(readings)
    result["readings_legible"] = sum(1 for _, r, b in readings if r is not None or b is not None)
    result["launches_used"] = len(launches)
    result["launches_dropped"] = dict(dropped)
    result["tracks_file"] = tracks_path.name
    return result


def format_result(result: dict) -> str:
    lines = [f"{'robot':>12} {'points':>7} {'launches':>9} {'pts/launch':>11}"]
    for row in sorted(result["robots"], key=lambda r: -r["points"]):
        ppl = "" if row["points_per_launch"] is None else f"{row['points_per_launch']:.2f}"
        lines.append(f"{str(row['robot']):>12} {row['points']:>7.1f} {row['launches']:>9} {ppl:>11}")
    final, un = result["final_score"], result["unattributed"]
    lines.append(f"\nscoreboard final red {final['red']} blue {final['blue']}  "
                 f"({result['readings_legible']}/{result['readings_total']} readings legible, {result['rises']} rises)")
    lines.append(f"unattributed (climb, fouls, auto line...): red {un['red']:.0f}  blue {un['blue']:.0f}")
    if result["launches_dropped"]:
        lines.append(f"launches without a robot/alliance, not shared: {result['launches_dropped']}")
    official = result["official"]
    if official.get("checked"):
        lines.append(f"official score check: {'ok' if official['ok'] else 'MISMATCH'} {official['gap']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="a run/job folder with job.json")
    parser.add_argument("--tracks", default=None, help="tracks file name inside the run (default: attributed if present)")
    parser.add_argument("--sample-hz", type=float, default=SAMPLE_HZ)
    parser.add_argument("--out", type=Path, default=None, help="default: <run>/fuel.json")
    args = parser.parse_args(argv)
    result = run_fuel(args.run, args.tracks, args.sample_hz)
    out = args.out or args.run / "fuel.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(format_result(result))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
