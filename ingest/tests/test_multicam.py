"""Multi-camera fusion: merge the same robot across views, never merge two robots, drop a bumped
camera, let a number legible in one view name the robot in all, and find split-screen seams."""

import random
import unittest

import numpy as np

from ingest.vision.multicam import Detection, camera_health, coverage, find_panels, fuse

ROBOTS = {254: (10.0, 5.0), 1678: (30.0, 20.0), 971: (45.0, 8.0)}


def views(n_instants=40, moved=None, offset=(6.0, 0.0), noise=0.3, hide=None):
    rng = random.Random(3)
    dets = []
    for k in range(n_instants):
        t = k * 0.1
        for cam in ("left", "centre", "right"):
            for team, (x, y) in ROBOTS.items():
                if hide and (cam, team) in hide:
                    continue
                dx, dy = offset if cam == moved else (0.0, 0.0)
                dets.append(Detection(cam, t, x + dx + rng.gauss(0, noise), y + dy + rng.gauss(0, noise),
                                      confidence=0.8, team=team if cam == "centre" else None))
    return dets


class FusionTests(unittest.TestCase):
    def test_same_robot_across_cameras_is_one(self):
        fused = fuse(views())
        at0 = [f for f in fused if f.t == 0.0]
        self.assertEqual(len(at0), 3)
        self.assertTrue(all(len(f.cameras) == 3 for f in at0))
        # the number read only by the centre camera names the fused robot
        self.assertEqual({f.team for f in at0}, set(ROBOTS))

    def test_two_robots_close_together_stay_two_when_one_camera_sees_both(self):
        dets = [Detection("left", 0, 10, 5), Detection("left", 0, 12, 5), Detection("right", 0, 11, 5)]
        fused = fuse(dets, health={})
        self.assertEqual(len(fused), 2)

    def test_bumped_camera_is_dropped(self):
        dets = views(moved="right")
        health = camera_health(dets)
        self.assertFalse(health["right"]["healthy"])
        self.assertTrue(health["left"]["healthy"] and health["centre"]["healthy"])
        fused = fuse(dets, health)
        self.assertTrue(all("right" not in f.cameras for f in fused))
        self.assertEqual(len([f for f in fused if f.t == 0.0]), 3)

    def test_occluded_in_one_view_still_fused(self):
        dets = views(hide={("left", 254), ("centre", 254)})
        fused = [f for f in fuse(dets) if f.t == 0.0]
        self.assertEqual(len(fused), 3)
        report = coverage(dets, fuse(dets), expected=3)
        self.assertGreater(report["fused"], report["left"])

    def test_disagreeing_reads_leave_team_open(self):
        dets = [Detection("a", 0, 10, 5, 0.8, team=254), Detection("b", 0, 10.5, 5, 0.8, team=1678)]
        fused = fuse(dets, health={})
        self.assertEqual(len(fused), 1)
        self.assertIsNone(fused[0].team)


class PanelTests(unittest.TestCase):
    def test_side_by_side_feeds_split(self):
        rng = np.random.default_rng(0)
        left = rng.integers(20, 60, size=(90, 160))
        right = rng.integers(160, 220, size=(90, 160))
        frame = np.concatenate([left, right], axis=1).astype(np.uint8)
        panels = find_panels(frame)
        self.assertEqual(len(panels), 2)
        self.assertEqual(panels[0], (0, 0, 160, 90))

    def test_single_feed_is_one_panel(self):
        rng = np.random.default_rng(1)
        frame = rng.integers(0, 255, size=(90, 160)).astype(np.uint8)
        frame = (frame // 8 + 100).astype(np.uint8)
        self.assertEqual(find_panels(frame), [(0, 0, 160, 90)])


if __name__ == "__main__":
    unittest.main()
