"""Hindsight relabel: windows, anchors, continuity, elimination, appearance, one-robot-per-team,
and splitting a track whose identity swapped mid-match."""

import unittest

from ingest.vision.hindsight import (
    IdentityLock,
    appearance_check,
    Window,
    cut_windows,
    hindsight,
    relabel,
)

ROSTER = {"red": [254, 1678, 971], "blue": [118, 148, 2056]}


def track(track_id, start, end, x=10.0, step=0.2, alliance="red"):
    boxes, t = [], start
    while t <= end + 1e-9:
        boxes.append({"t": round(t, 3), "field_x": x, "field_y": 5.0})
        t += step
    return {"track_id": track_id, "alliance": alliance, "boxes": boxes}


def reads_for(track_id, spans, colour="red", every=0.5):
    """spans: [(start, end, team-or-None)] -> timed reads of that team's number."""
    out = []
    for start, end, team in spans:
        t = start
        while t <= end:
            out.append((round(t, 3), colour, [str(team)] if team else []))
            t += every
    return {track_id: out}


class WindowTests(unittest.TestCase):
    def test_windows_split_on_length_gap_and_jump(self):
        tr = track(1, 0, 10)
        tr["boxes"] += [{"t": 12.0, "field_x": 10.0, "field_y": 5.0}]          # gap
        tr["boxes"] += [{"t": 12.2, "field_x": 40.0, "field_y": 5.0}]          # teleport
        ws = cut_windows(tr)
        self.assertTrue(all(w.end - w.start <= 4.0 for w in ws))
        self.assertEqual(ws[-1].start, 12.2)
        self.assertEqual(ws[-2].start, 12.0)


class RelabelTests(unittest.TestCase):
    def test_identity_swap_inside_a_track_is_split_and_named(self):
        # The tracker swapped two red robots at t=20: track 1 is 254 then 1678, track 2 the reverse.
        tracks = [track(1, 0, 40, x=10), track(2, 0, 40, x=30)]
        reads = {**reads_for(1, [(0, 19.5, 254), (20.5, 40, 1678)]),
                 **reads_for(2, [(0, 19.5, 1678), (20.5, 40, 254)])}
        out = hindsight(tracks, reads, ROSTER)
        named = sorted((min(b["t"] for b in t["boxes"]), t["team"]) for t in out["tracks"] if t["team"])
        teams_by_start = {}
        for start, team in named:
            teams_by_start.setdefault(round(start), set()).add(team)
        self.assertEqual(teams_by_start[0], {254, 1678})
        self.assertGreaterEqual(len(out["tracks"]), 4)
        for t in out["tracks"]:
            if t["team"] is None:
                continue
            truth = {1: (254, 1678), 2: (1678, 254)}[t.get("split_from") or t["track_id"]] \
                if t.get("split_from") or t["track_id"] in (1, 2) else None
            if truth:
                start = min(b["t"] for b in t["boxes"])
                self.assertEqual(t["team"], truth[0] if start < 20 else truth[1])

    def test_continuity_bridges_unread_windows_between_same_anchors(self):
        tracks = [track(1, 0, 16)]
        reads = reads_for(1, [(0, 3.5, 254), (4, 11.5, None), (12, 16, 254)])
        out = hindsight(tracks, reads, ROSTER)
        self.assertEqual(len(out["tracks"]), 1)
        self.assertEqual(out["tracks"][0]["team"], 254)
        self.assertIn("continuity", out["tracks"][0]["identity_sources"])

    def test_elimination_names_the_third_robot(self):
        tracks = [track(1, 0, 3.8, x=5), track(2, 0, 3.8, x=15), track(3, 0, 3.8, x=25)]
        reads = {**reads_for(1, [(0, 3.5, 254)]), **reads_for(2, [(0, 3.5, 1678)]), **reads_for(3, [(0, 3.5, None)])}
        out = hindsight(tracks, reads, ROSTER)
        team_of = {t["track_id"]: t["team"] for t in out["tracks"]}
        self.assertEqual(team_of[3], 971)

    def test_no_team_is_two_robots_at_once(self):
        tracks = [track(1, 0, 3.8, x=5), track(2, 0, 3.8, x=25)]
        reads = {**reads_for(1, [(0, 3.5, 254)]), **reads_for(2, [(0, 1.0, 254)])}
        out = hindsight(tracks, reads, ROSTER)
        named = [t["team"] for t in out["tracks"] if t["team"] == 254]
        self.assertEqual(len(named), 1)

    def test_wrong_alliance_read_is_not_an_anchor(self):
        tracks = [track(1, 0, 3.8)]
        reads = {1: [(t / 2, "blue", ["254"]) for t in range(8)]}
        out = hindsight(tracks, reads, ROSTER)
        self.assertIsNone(out["tracks"][0]["team"])

    @staticmethod
    def _card(vec_254, vec_1678, unknown_vec, per_team=4):
        ws = []
        for k in range(per_team):  # anchors on separate tracks and moments: one robot per team per moment
            ws.append(Window(10 + k, 0, 10.0 * k, 10.0 * k + 3.5, [{"t": 10.0 * k}], alliance="red", votes={254: 6.0}, embedding=vec_254(k)))
            ws.append(Window(20 + k, 0, 10.0 * k, 10.0 * k + 3.5, [{"t": 10.0 * k}], alliance="red", votes={1678: 6.0}, embedding=vec_1678(k)))
        unknown = Window(99, 0, 100, 103.5, [{"t": 100}], alliance="red", votes={}, embedding=unknown_vec)
        return ws + [unknown], unknown

    def test_appearance_names_a_window_when_the_embedder_proves_itself(self):
        windows, unknown = self._card(lambda k: [1, 0.02 * k, 0], lambda k: [0.02 * k, 1, 0], [0.98, 0.05, 0])
        relabel(windows, ROSTER)
        self.assertEqual((unknown.team, unknown.source), (254, "appearance"))
        self.assertTrue(appearance_check(windows, ROSTER)["trusted"])

    def test_appearance_is_not_used_when_it_cannot_separate_this_matchs_robots(self):
        # Real broadcast footage with the classical descriptor: everything is ~0.94 similar.
        same = lambda k: [1, 1, 0.01 * k]
        windows, unknown = self._card(same, same, [1, 1, 0.02])
        relabel(windows, ROSTER)
        self.assertIsNone(unknown.team)
        self.assertFalse(appearance_check(windows, ROSTER)["trusted"])

    def test_named_share_reported(self):
        out = hindsight([track(1, 0, 8)], reads_for(1, [(0, 8, 254)]), ROSTER)
        self.assertEqual(out["named_share"], 1.0)


class LockTests(unittest.TestCase):
    def test_locks_after_three_and_unlocks_after_two(self):
        lock = IdentityLock()
        self.assertIsNone(lock.observe(254))
        self.assertIsNone(lock.observe(254))
        self.assertEqual(lock.observe(254), 254)
        self.assertEqual(lock.observe(1678), 254)   # one contradiction: hold
        self.assertEqual(lock.observe(254), 254)    # agreement resets
        lock.observe(1678)
        self.assertIsNone(lock.observe(1678))       # two in a row: unlock
        self.assertEqual(lock.observe(None), None)


if __name__ == "__main__":
    unittest.main()
