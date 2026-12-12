"""Roster-constrained LLM reader (with a fake client: no network, no key) and ReID embeddings."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ingest.vision.hindsight import Window, hindsight
from ingest.vision.reid import ClassicalEmbedder, cosine
from ingest.vision.roster_reader import (
    ClaudeRosterReader,
    answer_to_reads,
    escalate_unsure,
    merge_reads,
)

ROSTER = {"red": [254, 1678, 971], "blue": [118, 148, 2056]}


class FakeMessages:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if reply == "refuse":
            return SimpleNamespace(stop_reason="refusal", content=[])
        return SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text=json.dumps(reply))])


def fake_client(replies):
    messages = FakeMessages(replies)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


class RosterReaderTests(unittest.TestCase):
    def test_request_is_constrained_to_the_roster(self):
        client, messages = fake_client([{"alliance": "red", "team": "254", "confidence": 0.9}])
        reader = ClaudeRosterReader(client=client)
        answer = reader.read(b"png", ["971", "254", "1678"])
        self.assertEqual(answer["team"], "254")
        schema = messages.requests[0]["output_config"]["format"]["schema"]
        self.assertEqual(schema["properties"]["team"]["enum"], ["254", "971", "1678", "unreadable"])
        self.assertEqual(messages.requests[0]["model"], "claude-opus-5-5")

    def test_unreadable_off_roster_and_refusal_become_no_team(self):
        client, _ = fake_client([{"alliance": "red", "team": "unreadable", "confidence": 0.9},
                                 {"alliance": "blue", "team": "9999", "confidence": 0.99},
                                 "refuse"])
        reader = ClaudeRosterReader(client=client)
        self.assertIsNone(reader.read(b"a", ["254"])["team"])
        self.assertIsNone(reader.read(b"b", ["254"])["team"])
        self.assertIsNone(reader.read(b"c", ["254"])["team"])

    def test_cache_and_budget(self):
        client, messages = fake_client([{"alliance": "red", "team": "254", "confidence": 0.9}])
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache.json"
            reader = ClaudeRosterReader(client=client, cache_path=cache, max_calls=1)
            reader.read(b"x", ["254"])
            reader.read(b"x", ["254"])  # cached: no second request
            self.assertEqual(len(messages.requests), 1)
            self.assertEqual(reader.read(b"y", ["254"]).get("skipped"), "budget")
            again = ClaudeRosterReader(client=client, cache_path=cache)
            self.assertEqual(again.read(b"x", ["254"])["team"], "254")

    def test_strong_answers_vote_twice_weak_ones_not_at_all(self):
        self.assertEqual(len(answer_to_reads(1.0, {"team": "254", "confidence": 0.9, "alliance": "red"})), 2)
        self.assertEqual(len(answer_to_reads(1.0, {"team": "254", "confidence": 0.7, "alliance": "red"})), 1)
        self.assertEqual(answer_to_reads(1.0, {"team": "254", "confidence": 0.3, "alliance": None}), [])

    def test_escalation_names_a_window_hindsight_could_not(self):
        track = {"track_id": 1, "boxes": [{"t": round(i * 0.2, 2), "field_x": 5.0, "field_y": 5.0} for i in range(19)]}
        local = {1: [(0.5, "red", []), (1.5, "red", [])]}  # bumper colour seen, number never legible
        first = hindsight([track], local, ROSTER)
        self.assertIsNone(first["tracks"][0]["team"])
        client, _ = fake_client([{"alliance": "red", "team": "971", "confidence": 0.92}])
        extra = escalate_unsure(first["windows"], lambda w: b"crop", ClaudeRosterReader(client=client), ROSTER)
        second = hindsight([track], merge_reads(local, extra), ROSTER)
        self.assertEqual(second["tracks"][0]["team"], 971)


def robot(body_colour, seed, shift=0):
    rng = np.random.default_rng(seed)
    img = np.full((96, 64, 3), 70, dtype=np.uint8)
    img[10:60, 8:56] = body_colour
    img[20:30, 15 + shift:45 + shift] = (230, 230, 230)
    img[62:80, 4:60] = (40, 40, 200)  # red bumper (BGR), shared by the alliance
    noise = rng.integers(-12, 12, size=img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


class ReidTests(unittest.TestCase):
    def test_same_robot_is_closer_than_a_different_robot_of_the_same_alliance(self):
        e = ClassicalEmbedder()
        a1, a2 = e.embed(robot((200, 120, 30), 1)), e.embed(robot((200, 120, 30), 2, shift=2))
        b = e.embed(robot((30, 200, 200), 3))
        self.assertGreater(cosine(a1, a2), cosine(a1, b) + 0.05)
        self.assertAlmostEqual(float(np.linalg.norm(a1)), 1.0, places=5)

    def test_classical_embeddings_pass_the_self_check_when_robots_look_different(self):
        from ingest.vision.hindsight import appearance_check, relabel
        e = ClassicalEmbedder()
        windows = []
        for k in range(4):
            windows.append(Window(10 + k, 0, 10.0 * k, 10.0 * k + 3.5, [{"t": 10.0 * k}], alliance="red", votes={254: 6.0},
                                  embedding=e.embed(robot((200, 120, 30), 10 + k, shift=k % 3))))
            windows.append(Window(20 + k, 0, 10.0 * k, 10.0 * k + 3.5, [{"t": 10.0 * k}], alliance="red", votes={1678: 6.0},
                                  embedding=e.embed(robot((30, 200, 200), 20 + k, shift=k % 3))))
        unknown = Window(99, 0, 100, 103.5, [{"t": 100}], alliance="red", votes={},
                         embedding=e.embed(robot((200, 120, 30), 99, shift=1)))
        relabel(windows + [unknown], ROSTER)
        self.assertTrue(appearance_check(windows + [unknown], ROSTER)["trusted"])
        self.assertEqual((unknown.team, unknown.source), (254, "appearance"))

if __name__ == "__main__":
    unittest.main()
