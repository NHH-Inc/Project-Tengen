"""Per-robot fuel command: launches come from shots (or events), robots are teams or tracks, and the
scoreboard's points are shared by alliance -- run without a video by injecting the readings."""

import json
import tempfile
import unittest
from pathlib import Path

from ingest.fuel import launches_from, run_fuel


def write(path: Path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class FuelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        (self.run / "job.json").write_text(json.dumps({"fps": 30, "local_path": "missing.mp4",
                                                       "tba_score": {"red": 12, "blue": 0}}), encoding="utf-8")
        write(self.run / "tracks.jsonl", [
            {"track_id": 1, "team": 254, "alliance": "red", "boxes": []},
            {"track_id": 2, "team": None, "alliance": "red", "boxes": []},
            {"track_id": 3, "team": None, "alliance": None, "boxes": []},
        ])

    def tearDown(self):
        self.tmp.cleanup()

    def test_shots_are_preferred_and_unplaceable_launches_are_counted_not_shared(self):
        write(self.run / "shots.jsonl", [
            {"launch_t_seconds": 1.0, "robot_track_id": 1},
            {"launch_t_seconds": 2.0, "robot_track_id": 2},
            {"launch_t_seconds": 3.0, "robot_track_id": 3},
            {"launch_t_seconds": 4.0, "robot_track_id": None},
        ])
        write(self.run / "events.jsonl", [{"event_type": "shot_attempt", "t_seconds": 9.0, "track_id": 1}])
        launches, dropped = launches_from(self.run, [json.loads(l) for l in (self.run / "tracks.jsonl").read_text().splitlines()])
        self.assertEqual([l["robot"] for l in launches], [254, "track 2"])
        self.assertEqual(dropped, {"no_alliance": 1, "no_robot": 1})

    def test_events_are_used_without_shots(self):
        write(self.run / "events.jsonl", [{"event_type": "shot_attempt", "t_seconds": 5.0, "track_id": 1},
                                          {"event_type": "match_start", "t_seconds": 0.0, "track_id": None}])
        launches, _ = launches_from(self.run, [json.loads(l) for l in (self.run / "tracks.jsonl").read_text().splitlines()])
        self.assertEqual(len(launches), 1)

    def test_points_follow_the_launch_before_each_rise(self):
        write(self.run / "shots.jsonl", [{"launch_t_seconds": 10.0, "robot_track_id": 1},
                                         {"launch_t_seconds": 30.0, "robot_track_id": 2}])
        readings = [(t / 2, 0 if t / 2 < 11.5 else (6 if t / 2 < 31.5 else 12), 0) for t in range(0, 80)]
        result = run_fuel(self.run, readings=readings)
        points = {r["robot"]: r["points"] for r in result["robots"]}
        self.assertAlmostEqual(points[254], 6.0, places=1)
        self.assertAlmostEqual(points["track 2"], 6.0, places=1)
        self.assertTrue(result["official"]["ok"])
        self.assertEqual(result["tracks_file"], "tracks.jsonl")


if __name__ == "__main__":
    unittest.main()
