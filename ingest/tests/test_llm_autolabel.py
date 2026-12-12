"""The auto-labeler's gatekeeping: only confident, on-roster, real-alliance reads become labels."""

import unittest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for tools/
from tools.llm_autolabel import accept, to_label


class AcceptTests(unittest.TestCase):
    roster = {"254", "1678", "971"}

    def test_a_confident_on_roster_read_is_kept(self):
        self.assertTrue(accept({"alliance": "red", "team": "254", "confidence": 0.9}, self.roster, 0.75))

    def test_a_team_not_in_the_match_is_rejected(self):
        # The model can't invent a team: 9999 isn't in this match, so drop it even if "confident".
        self.assertFalse(accept({"alliance": "red", "team": "9999", "confidence": 0.95}, self.roster, 0.75))

    def test_a_low_confidence_read_is_dropped(self):
        self.assertFalse(accept({"alliance": "blue", "team": "971", "confidence": 0.4}, self.roster, 0.75))

    def test_a_bad_alliance_is_rejected(self):
        self.assertFalse(accept({"alliance": "green", "team": "254", "confidence": 0.9}, self.roster, 0.75))

    def test_a_detection_only_read_needs_no_team(self):
        # Confirming "this box is a red robot" (no readable number) is still a useful detection label.
        self.assertTrue(accept({"alliance": "blue", "team": None, "confidence": 0.9}, self.roster, 0.75))


class FormatTests(unittest.TestCase):
    def test_pixels_become_a_normalized_labeler_record(self):
        record = to_label((320, 180, 64, 48), (640, 360), "red", "254")
        box = record["bbox_normalized"]
        self.assertEqual((box["x"], box["y"], box["width"]), (0.5, 0.5, 0.1))
        self.assertAlmostEqual(box["height"], 48 / 360)
        self.assertEqual(record["color"], "red")
        self.assertEqual(record["team"], "254")
        self.assertEqual(record["source"], "llm-autolabel")

    def test_a_label_without_a_team_omits_the_field(self):
        self.assertNotIn("team", to_label((0, 0, 10, 10), (100, 100), "blue", None))


if __name__ == "__main__":
    unittest.main()
