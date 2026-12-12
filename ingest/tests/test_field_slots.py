"""The fixed-3v3 field-slot tracker: six slots that keep their identity through occlusion.

These pin the behaviour that the old ByteTrack-plus-recovery approach kept getting wrong: a robot
that disappears and comes back should rejoin ITS slot, not spawn a new track, and a reappearing
robot should never be handed a fresh identity.
"""

import unittest

from training.field_slots import Detection, FieldSlotTracker


def det(x, y, alliance):
    return Detection(x=x, y=y, alliance=alliance)


class FieldSlotTests(unittest.TestCase):
    def test_three_per_alliance_make_six_stable_slots(self):
        tracker = FieldSlotTracker(fps=5.0)
        out = {}
        for frame in range(10):
            t = frame / 5.0
            dets = [det(5 + frame, 8, "red"), det(5 + frame, 14, "red"), det(5 + frame, 20, "red"),
                    det(45 - frame, 8, "blue"), det(45 - frame, 14, "blue"), det(45 - frame, 20, "blue")]
            out = tracker.update(dets, t)
        self.assertEqual(len(out), 6)
        self.assertEqual({k[:-1] for k in out}, {"red", "blue"})  # 3 red* + 3 blue*

    def test_parallel_robots_keep_distinct_slots(self):
        tracker = FieldSlotTracker(fps=5.0)
        lane = {}
        for frame in range(12):
            t = frame / 5.0
            out = tracker.update([det(5 + 2 * frame, 8, "red"), det(5 + 2 * frame, 20, "red")], t)
            lane = out
        # Two red slots, one near y=8, one near y=20 -- they never collapsed or swapped lanes.
        ys = sorted(round(v[1]) for v in lane.values())
        self.assertEqual(len(lane), 2)
        self.assertEqual(ys, [8, 20])

    def test_a_robot_that_vanishes_and_returns_keeps_its_slot(self):
        tracker = FieldSlotTracker(fps=5.0)
        # Seen for 1 s moving +x.
        sid = None
        for frame in range(5):
            out = tracker.update([det(10 + frame, 13, "blue")], frame / 5.0)
            sid = next(iter(out))
        self.assertEqual(sid, "blue0")
        # Hidden for 0.8 s (inside the coast budget) -- no detections.
        for frame in range(5, 9):
            tracker.update([], frame / 5.0)
        # Reappears near where it coasted to. Must be the SAME slot, and no second slot woke up.
        out = tracker.update([det(16, 13, "blue")], 9 / 5.0)
        self.assertIn("blue0", out)
        self.assertEqual(len(out), 1)  # blue1/blue2 never activated

    def test_a_far_detection_does_not_steal_a_coasting_slot(self):
        tracker = FieldSlotTracker(fps=5.0)
        for frame in range(5):
            tracker.update([det(10, 13, "red")], frame / 5.0)   # red0 parked at (10,13)
        tracker.update([], 5 / 5.0)                              # one miss -> red0 coasts
        # A detection 30 ft away can't be red0 (beyond the gate); it seeds a different slot.
        out = tracker.update([det(40, 13, "red")], 6 / 5.0)
        self.assertEqual(out["red0"], (10.0, 13.0))             # red0 stayed put, not yanked across
        self.assertEqual(len([k for k in out if k.startswith("red")]), 2)  # the far one is a new slot

    def test_last_assignment_maps_each_detection_to_its_slot(self):
        # The track_yolo wiring reads last_assignment[det_index] -> slot_id to tag each sample.
        tracker = FieldSlotTracker(fps=5.0)
        dets = [det(10, 8, "red"), det(40, 8, "blue"), det(10, 20, "red")]
        tracker.update(dets, 0.0)
        self.assertEqual(set(tracker.last_assignment), {0, 1, 2})          # all three placed
        self.assertTrue(tracker.last_assignment[0].startswith("red"))
        self.assertTrue(tracker.last_assignment[1].startswith("blue"))
        self.assertNotEqual(tracker.last_assignment[0], tracker.last_assignment[2])  # two red slots

    def test_occluded_slot_is_not_reseeded_by_a_different_robot(self):
        # A robot goes behind cover (long occlusion); a different robot appearing elsewhere must not
        # be given the occluded robot's slot -- that was the old identity-swap bug.
        tracker = FieldSlotTracker(fps=5.0, occluded_after_s=1.0)
        for frame in range(6):
            tracker.update([det(12, 10, "blue")], frame / 5.0)  # blue0 established
        for frame in range(6, 14):                              # 1.6 s hidden -> occluded
            tracker.update([], frame / 5.0)
        out = tracker.update([det(40, 22, "blue")], 14 / 5.0)   # a far, clearly different robot
        self.assertNotIn("blue0", {k for k, v in out.items() if v == (40.0, 22.0)})
        self.assertTrue(any(v == (40.0, 22.0) for v in out.values()))  # it got some slot, just not blue0


if __name__ == "__main__":
    unittest.main()
