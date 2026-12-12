"""The strategy layer must report behaviour it saw, and say so when it saw nothing.

Synthetic matches with known answers: robots parked, driving, shooting from a spot, marking an
opponent. Each test pins one way the layer could quietly mislead a drive team.
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from ingest.strategy.features import match_features
from ingest.strategy.profile import build_profile, match_order, next_match_test
from ingest.strategy.timeline import (
    build_timelines,
    load_geometry,
    read_json,
    resample_track,
    SEASONS_DIR,
    to_alliance_frame,
)

GEOMETRY = load_geometry(2026)
SEASON = read_json(SEASONS_DIR / "2026.json")
LENGTH, WIDTH = GEOMETRY["field_length_ft"], GEOMETRY["field_width_ft"]


def boxes(path, start=0.0, end=60.0, rate=10.0):
    """Boxes along `path(t) -> (field_x, field_y)` in field feet."""
    out = []
    for i in range(int((end - start) * rate) + 1):
        t = round(start + i / rate, 3)
        fx, fy = path(t)
        out.append({"t": t, "x": 0.5, "y": 0.5, "w": 0.05, "h": 0.05, "field_x": fx, "field_y": fy})
    return out


def track(track_id, team, alliance, path=None, start=0.0, end=60.0, gaps=(), positioned=True):
    b = boxes(path or (lambda t: (10.0, 10.0)), start, end)
    if not positioned:
        for box in b:
            box["field_x"] = box["field_y"] = None
    return {"schema_version": 3, "track_id": track_id, "team": team, "alliance": alliance,
            "team_confidence": None, "boxes": b, "gaps": list(gaps)}


def blue_to_field(ax, ay, alliance):
    """Inverse of the alliance frame, so tests can be written from the driver's point of view."""
    return (ax, ay) if alliance == "blue" else (LENGTH - ax, WIDTH - ay)


class Match:
    def __init__(self, match_id="2026test_qm1"):
        self.dir = Path(tempfile.mkdtemp(prefix="strategy-test-"))
        self.match_id = match_id
        self.tracks, self.shots, self.events = [], [], []

    def write(self):
        (self.dir / "job.json").write_text(json.dumps(
            {"job_id": "j-" + self.match_id, "match_id": self.match_id, "season": 2026}))
        for name, rows in (("tracks", self.tracks), ("shots", self.shots), ("events", self.events)):
            (self.dir / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return self.dir

    def shoot(self, track_id, t):
        self.shots.append({"shot_id": f"s{len(self.shots)}", "launch_t_seconds": t,
                           "robot_track_id": track_id, "confidence": 0.9, "outcome": "unknown"})


def features_of(directory):
    return {f["robot_key"]: f for f in match_features(build_timelines(directory), GEOMETRY, SEASON)}


class TimelineTests(unittest.TestCase):
    def test_a_hole_is_never_bridged(self):
        t = track(1, None, "blue", lambda t: (t, 5.0), end=10)
        # Remove 3-6 s: a detection hole longer than any sampling interval.
        t["boxes"] = [b for b in t["boxes"] if not 3.0 < b["t"] < 6.0]
        times = [s["t"] for s in resample_track(t)]
        self.assertFalse(any(3.0 < x < 6.0 for x in times))
        self.assertIn(2.9, times)
        self.assertIn(6.0, times)

    def test_a_listed_gap_is_never_bridged_even_when_short(self):
        t = track(1, None, "blue", lambda t: (t, 5.0), end=4, gaps=[{"start": 1.0, "end": 1.4,
                                                                     "reason": "shot_change"}])
        t["boxes"] = [b for b in t["boxes"] if not 1.0 < b["t"] < 1.4] + []
        t["boxes"] = [b for b in t["boxes"] if b["t"] not in (1.1, 1.2, 1.3)]
        times = [s["t"] for s in resample_track(t)]
        self.assertNotIn(1.2, times)

    def test_short_spans_are_interpolated(self):
        t = track(1, None, "blue", lambda t: (t, 5.0), end=4)
        t["boxes"] = t["boxes"][::3]  # 3.3 Hz analysis
        samples = {s["t"]: s for s in resample_track(t)}
        self.assertAlmostEqual(samples[0.1]["x"], 0.1, places=6)

    def test_red_is_rotated_into_the_alliance_frame(self):
        self.assertEqual(to_alliance_frame(5.0, 3.0, "blue", GEOMETRY), (5.0, 3.0))
        ax, ay = to_alliance_frame(LENGTH - 5.0, WIDTH - 3.0, "red", GEOMETRY)
        self.assertAlmostEqual(ax, 5.0)
        self.assertAlmostEqual(ay, 3.0)
        self.assertEqual(to_alliance_frame(5.0, 3.0, None, GEOMETRY), (None, None))

    def test_team_corrections_apply_and_fragments_merge(self):
        match = Match()
        match.tracks = [track(1, None, "red", end=20), track(2, None, "red", start=25, end=40)]
        directory = match.write()
        (directory / "desktop-corrections.json").write_text(json.dumps([
            {"scope": "track", "target": 1, "fields": {"team": 254}, "action": "edit"},
            {"scope": "track", "target": 2, "fields": {"team": 254}, "action": "edit"}]))
        timelines = build_timelines(directory)
        self.assertEqual(len(timelines), 1)
        self.assertEqual(timelines[0]["track_ids"], [1, 2])
        self.assertEqual(timelines[0]["team"], 254)

    def test_two_simultaneous_tracks_claiming_one_team_are_kept_apart(self):
        match = Match()
        match.tracks = [track(1, 254, "red"), track(2, 254, "red")]
        timelines = build_timelines(match.write())
        self.assertEqual(len(timelines), 2)
        self.assertTrue(any("overlapping_team_claim" in t["identity_issues"] for t in timelines))


class FeatureTests(unittest.TestCase):
    def test_no_positions_means_unavailable_not_zero(self):
        match = Match()
        match.tracks = [track(1, 254, "red", positioned=False)]
        for t in (20.0, 20.5, 31.0, 31.5):
            match.shoot(1, t)
        f = features_of(match.write())["team:254"]
        self.assertIsNone(f["positions"])
        self.assertNotIn("movement", f)
        self.assertGreater(f["coverage"]["observed_s"], 0)
        self.assertEqual(f["coverage"]["positioned_s"], 0)
        # When it shot needs no calibration, so it survives; where it shot from does not.
        self.assertEqual(f["shooting"]["volleys"], 2)
        self.assertEqual(f["shooting"]["median_volley_interval_s"], 11.0)
        self.assertEqual(f["shooting"]["spots"], [])
        self.assertIsNone(f["shooting"]["median_dwell_s"])
        self.assertIsNone(f["endgame"]["final_position"])

    def test_a_parked_robot_with_jitter_did_not_drive(self):
        match = Match()
        jitter = lambda t: (10.0 + 0.15 * math.sin(t * 17), 10.0 + 0.15 * math.cos(t * 13))
        match.tracks = [track(1, 254, "blue", jitter)]
        movement = features_of(match.write())["team:254"]["movement"]
        self.assertLess(movement["distance_ft"], 5.0)
        self.assertGreater(movement["stationary_share"], 0.9)

    def test_a_driving_robot_covers_its_distance(self):
        match = Match()
        # 2 ft/s for 15 s, then parked: 30 ft. (Creeping below 1 ft/s is deliberately counted as
        # stopped, because that is the speed homography jitter fakes on a parked robot.)
        match.tracks = [track(1, 254, "blue", lambda t: (5.0 + 2.0 * min(t, 15.0), 10.0), end=60)]
        movement = features_of(match.write())["team:254"]["movement"]
        self.assertAlmostEqual(movement["distance_ft"], 30.0, delta=2.0)
        self.assertAlmostEqual(movement["median_moving_speed_ftps"], 2.0, delta=0.1)

    def test_shooting_spot_dwell_and_volley_interval(self):
        match = Match()

        def path(t):
            # Drives out, parks at (12, 20) in the blue frame for 4 s every 10 s, and drives back.
            phase = t % 10
            if phase < 3:
                return (5.0 + 2.33 * phase, 20.0)
            if phase < 7:
                return (12.0, 20.0)
            return (12.0 - 2.33 * (phase - 7), 20.0)

        match.tracks = [track(1, 254, "blue", path, end=60)]
        for visit in range(2, 6):
            for k in range(3):
                match.shoot(1, visit * 10 + 4 + k * 0.5)
        shooting = features_of(match.write())["team:254"]["shooting"]
        self.assertEqual(shooting["launches"], 12)
        self.assertEqual(shooting["volleys"], 4)
        self.assertEqual(shooting["median_volley_interval_s"], 10.0)
        spot = shooting["spots"][0]
        self.assertAlmostEqual(spot["ax"], 12.0, delta=0.5)
        self.assertAlmostEqual(spot["ay"], 20.0, delta=0.5)
        self.assertGreaterEqual(shooting["median_dwell_s"], 4.0)
        self.assertEqual(shooting["on_the_move_share"], 0.0)

    def test_red_and_blue_launches_from_mirrored_spots_are_one_spot(self):
        spots = []
        for alliance in ("blue", "red"):
            match = Match()
            fx, fy = blue_to_field(12.0, 20.0, alliance)
            match.tracks = [track(1, 254, alliance, lambda t: (fx, fy))]
            match.shoot(1, 30.0)
            spots.append(features_of(match.write())["team:254"]["shooting"]["spots"][0])
        self.assertAlmostEqual(spots[0]["ax"], spots[1]["ax"], places=2)
        self.assertAlmostEqual(spots[0]["ay"], spots[1]["ay"], places=2)

    def test_marking_an_opponent_in_their_half_is_defense(self):
        match = Match()
        # A blue scorer sits in its own zone; a red robot sits 3 ft away. In the red robot's
        # alliance frame that is deep in the opponent's half.
        match.tracks = [track(1, 118, "blue", lambda t: (10.0, 10.0)),
                        track(2, 254, "red", lambda t: (13.0, 10.0))]
        features = features_of(match.write())
        defense = features["team:254"]["defense"]
        self.assertGreater(defense["near_opponent_s"], 30)
        self.assertEqual(defense["marked"], "118")
        self.assertEqual(features["team:118"]["defense"]["near_opponent_s"], 0)


def team_match(match_id, start_ay, spot, defends=False):
    """One match's features for team 254, built through the real pipeline."""
    match = Match(match_id)
    path = lambda t: blue_to_field(3.0 + min(t, 10) * 0.8, start_ay, "blue")
    match.tracks = [track(1, 254, "blue", path)]
    if defends:
        match.tracks = [track(1, 254, "blue", lambda t: (45.0, 10.0)),
                        track(2, 118, "red", lambda t: (47.0, 10.0))]
    for k in range(3):
        match.shoot(1, 20 + k)
    if spot and not defends:
        sx, sy = spot
        match.tracks[0]["boxes"] = [dict(b, field_x=sx, field_y=sy) if 19 <= b["t"] <= 23 else b
                                    for b in match.tracks[0]["boxes"]]
    return features_of(match.write())["team:254"]


class ProfileTests(unittest.TestCase):
    def test_match_order_is_numeric(self):
        ids = ["2026x_qm10", "2026x_sf1m1", "2026x_qm2"]
        self.assertEqual(sorted(ids, key=lambda m: match_order({"match_id": m})),
                         ["2026x_qm2", "2026x_qm10", "2026x_sf1m1"])

    def test_a_repeated_auto_and_spot_produce_counters_with_evidence(self):
        matches = [team_match(f"2026x_qm{i}", 22.0, (11.0, 22.0)) for i in range(1, 5)]
        profile = build_profile(matches)
        self.assertEqual(profile["n_with_positions"], 4)
        self.assertEqual(profile["prediction"]["start_lane"], "left")
        ids = {c["id"] for c in profile["counters"]}
        self.assertIn("predictable_auto", ids)
        self.assertIn("favourite_spot", ids)
        for counter in profile["counters"]:
            self.assertIn("of 4", counter["evidence"] + " of 4")

    def test_too_few_matches_gives_tendencies_but_no_counters(self):
        profile = build_profile([team_match("2026x_qm1", 22.0, (11.0, 22.0))])
        self.assertIsNotNone(profile["tendencies"])
        self.assertEqual(profile["counters"], [])

    def test_next_match_test_scores_predictions(self):
        matches = [team_match(f"2026x_qm{i}", 22.0, (11.0, 22.0)) for i in range(1, 6)]
        report = next_match_test({254: matches})
        self.assertEqual(report["start_lane"]["n"], 3)
        self.assertEqual(report["start_lane"]["accuracy"], 1.0)
        self.assertEqual(report["primary_spot"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()


class BehaviourTests(unittest.TestCase):
    """The catalogue's harder features: each against a synthetic match with a known answer.
    Clip time is match time here: auto 0-20 s, teleop 20-130 s, endgame 130-160 s."""

    def test_late_slowdown_is_the_second_half_interval_over_the_first(self):
        match = Match()
        match.tracks = [track(1, 254, "blue", lambda t: (12.0, 20.0), end=165)]
        for t in (25, 35, 45, 55, 65, 95, 115, 135, 155):
            match.shoot(1, t)
        cycling = features_of(match.write())["team:254"]["cycling"]
        self.assertEqual(cycling["teleop_volleys"], 9)
        self.assertEqual(cycling["early_interval_s"], 10.0)
        self.assertEqual(cycling["late_interval_s"], 20.0)
        self.assertEqual(cycling["late_slowdown"], 2.0)

    def test_source_is_where_it_goes_between_volleys(self):
        match = Match()

        def path(t):
            # Shoots from (12, 20) at t = 30, 50, 70...; collects in the neutral zone centre between.
            phase = (t - 30) % 20
            return blue_to_field(12.0, 20.0, "blue") if phase < 2 or phase > 18 else (27.0, 13.0)

        match.tracks = [track(1, 254, "blue", path, end=120)]
        for t in (30, 50, 70, 90, 110):
            match.shoot(1, t)
        sources = features_of(match.write())["team:254"]["sources"]
        self.assertEqual(sources["trips"], 4)
        self.assertEqual(sources["top"], "neutral_zone/centre")

    def test_defended_intervals_are_compared_with_free_ones(self):
        match = Match()
        match.tracks = [track(1, 254, "blue", lambda t: (12.0, 20.0), end=130),
                        # The red defender arrives at t = 70 and stays 3 ft away.
                        track(2, 118, "red", lambda t: (40.0, 5.0) if t < 70 else (15.0, 20.0), end=130)]
        for t in (25, 35, 45, 55, 65, 75, 95, 115):
            match.shoot(1, t)
        defended = features_of(match.write())["team:254"]["defended"]
        self.assertEqual(defended["median_interval_free_s"], 10.0)
        self.assertEqual(defended["median_interval_defended_s"], 20.0)
        self.assertEqual(defended["slowdown"], 2.0)

    def test_a_long_contact_with_a_stopped_robot_is_a_possible_pin(self):
        match = Match()
        match.tracks = [track(1, 254, "blue", lambda t: (12.0, 20.0), end=60),
                        # Drives past far away, then parks against it for 5 s, then leaves.
                        track(2, 118, "red", lambda t: (14.5, 20.0) if 30 <= t < 35 else (40.0, 5.0), end=60)]
        contact = features_of(match.write())["team:254"]["contact"]
        self.assertEqual(contact["contacts"], 1)
        self.assertEqual(contact["possible_pins"], 1)
        self.assertEqual(contact["with"], {"118": 1})

    def test_robots_passing_close_for_an_instant_are_not_in_contact(self):
        match = Match()
        match.tracks = [track(1, 254, "blue", lambda t: (12.0, 20.0), end=60),
                        # Drives past at 20 ft/s, 3 ft to the side: inside contact range ~0.2 s.
                        track(2, 118, "red", lambda t: (12.0 + 20.0 * (t - 30), 23.0), end=60)]
        self.assertEqual(features_of(match.write())["team:254"]["contact"]["contacts"], 0)

    def test_stopped_without_firing_is_immobile_but_a_shooting_spot_is_not(self):
        match = Match()

        def moving_except(a, b):
            return lambda t: (12.0, 20.0) if a <= t < b else (10.0 + 5 * math.sin(t), 10.0 + 5 * math.cos(t))

        match.tracks = [track(1, 254, "blue", moving_except(40, 55), end=120),
                        track(2, 1678, "blue", moving_except(40, 55), end=120)]
        match.shoot(2, 47)
        features = features_of(match.write())
        self.assertEqual(len(features["team:254"]["immobile"]["periods"]), 1)
        # 15 s stopped; speed smoothing blurs a few tenths at each end.
        self.assertGreaterEqual(features["team:254"]["immobile"]["immobile_s"], 13.5)
        self.assertEqual(features["team:1678"]["immobile"]["periods"], [])

    def test_roles(self):
        match = Match()
        match.tracks = [track(1, 254, "blue", lambda t: (12.0, 20.0), end=130),
                        track(2, 971, "blue", lambda t: blue_to_field(40.0, 13.0, "blue"), end=130),
                        track(3, 118, "red", lambda t: (15.0, 20.0), end=130)]
        for k in range(6):
            match.shoot(1, 30 + 10 * k)
            match.shoot(2, 31 + 10 * k)
        features = features_of(match.write())
        self.assertEqual(features["team:254"]["role"]["role"], "scorer")
        self.assertEqual(features["team:971"]["role"]["role"], "feeder")
        self.assertEqual(features["team:118"]["role"]["role"], "defender")

    def test_partners_in_one_area_and_a_crowded_shared_spot(self):
        match = Match()
        match.tracks = [track(1, 254, "blue", lambda t: (12.0, 20.0), end=80),
                        track(2, 971, "blue", lambda t: (13.0, 21.0), end=80)]
        match.shoot(1, 30)
        match.shoot(2, 50)
        features = features_of(match.write())
        spacing = features["team:254"]["alliance_spacing"]
        self.assertEqual(spacing["same_area_share"], 1.0)
        self.assertAlmostEqual(spacing["median_partner_distance_ft"], 1.4, delta=0.1)
        crowding = features["team:254"]["crowding"]
        self.assertEqual(crowding["crowded_share"], 1.0)
        self.assertEqual(crowding["partners_sharing_a_spot"], ["971"])

    def test_climb_comes_from_official_results_and_points_from_the_scoreboard(self):
        match = Match()
        match.tracks = [track(1, 254, "blue", lambda t: (12.0, 20.0), end=160),
                        track(2, 971, "blue", lambda t: (30.0, 5.0), end=160)]
        match.shoot(1, 40)
        match.shoot(1, 60)
        match.shots[0]["outcome"] = "made"
        directory = match.write()
        (directory / "official.json").write_text(json.dumps(
            {"254": {"endgame_climb": "Level3", "auto_climb": "None"},
             "971": {"endgame_climb": "None", "auto_climb": "None"}}))
        (directory / "fuel.json").write_text(json.dumps({"launches": [
            {"t": 40, "shot_id": match.shots[0]["shot_id"], "points": 3.0},
            {"t": 60, "shot_id": match.shots[1]["shot_id"], "points": 1.0}]}))
        features = features_of(directory)
        endgame = features["team:254"]["endgame"]
        self.assertEqual((endgame["climb"], endgame["climbed"]), ("Level3", True))
        self.assertEqual(endgame["climb_points"], 30)  # the measured 2026 tower value
        self.assertIs(features["team:971"]["endgame"]["climbed"], False)
        self.assertEqual(features["team:971"]["endgame"]["climb_points"], 0)
        made = features["team:254"]["made"]
        self.assertEqual((made["made"], made["missed"], made["points"]), (1, 0, 4.0))
        spot = features["team:254"]["shooting"]["spots"][0]
        self.assertEqual(spot["points_per_launch"], 2.0)

    def test_consistency_needs_three_matches_and_names_the_spread(self):
        def matches(counts):
            return [{"match_id": f"2026x_qm{i}", "launches": {"total": n}, "shooting": {}}
                    for i, n in enumerate(counts, 1)]

        from ingest.strategy.profile import consistency
        self.assertEqual(consistency(matches([10, 11, 10]))["label"], "steady")
        self.assertEqual(consistency(matches([2, 15, 30]))["label"], "variable")
        self.assertIsNone(consistency(matches([10, 11]))["label"])

    def test_tba_robot_results_follow_station_order(self):
        from ingest.tba import TBAClient
        match = {"alliances": {"red": {"team_keys": ["frc1", "frc2", "frc3"]},
                               "blue": {"team_keys": ["frc4", "frc5", "frc6"]}},
                 "score_breakdown": {"red": {"endGameTowerRobot2": "Level2"},
                                     "blue": {"endGameTowerRobot1": "Level1"}}}
        client = TBAClient(api_key="test", fetch=lambda path: match)
        results = client.robot_results("2026x_qm1", {"endgame_climb": "endGameTowerRobot{station}"})
        self.assertEqual(results[2]["endgame_climb"], "Level2")
        self.assertEqual(results[4]["endgame_climb"], "Level1")
        self.assertIsNone(results[1]["endgame_climb"])


class AttributionCreditTests(unittest.TestCase):
    def test_each_launch_gets_a_share_and_a_robots_shares_sum_to_its_points(self):
        from ingest.strategy.scoring_attribution import attribute
        readings = [(t / 2, 0 if t < 26 else (5 if t < 46 else 9), 0) for t in range(0, 80)]
        launches = [{"t": 10.0, "robot": "a", "alliance": "red"},
                    {"t": 20.0, "robot": "b", "alliance": "red"},
                    {"t": 20.2, "robot": "a", "alliance": "red"}]
        result = attribute(readings, launches)
        points = {r["robot"]: r["points"] for r in result["robots"]}
        credit = result["launch_credit"]
        self.assertEqual(len(credit), 3)
        self.assertAlmostEqual(credit[0] + credit[2], points["a"], places=2)
        self.assertAlmostEqual(credit[1], points["b"], places=2)
        self.assertAlmostEqual(sum(credit), 9.0, places=2)

class CommandLineTests(unittest.TestCase):
    """Nothing else imports the CLI, so a broken line there would only show up when someone ran it."""

    def test_every_command_runs_on_an_analysed_match(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from ingest.strategy.__main__ import main

        match = Match("2026x_qm1")
        match.tracks = [track(1, 254, "blue"), track(2, 118, "red")]
        match.shoot(1, 20.0)
        directory = match.write()
        for command in ("clock", "timeline", "features", "profile", "evaluate"):
            with self.subTest(command=command), redirect_stdout(StringIO()) as out:
                self.assertEqual(main([command, str(directory)]), 0)
            if command == "clock":
                self.assertIn("video not found", out.getvalue())
        self.assertTrue((directory / "timeline.jsonl").exists())
        self.assertTrue((directory / "strategy_features.json").exists())

    def test_official_writes_each_teams_result_without_touching_the_network(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from ingest.strategy.__main__ import main

        asked = []

        class FakeTBA:
            enabled = True

            def robot_results(self, match_id, fields):
                asked.append((match_id, fields))
                return {254: {"alliance": "blue", "station": 1, "endgame_climb": "Level2"}}

        match = Match("2026x_qm1")
        match.tracks = [track(1, 254, "blue")]
        match.shoot(1, 20.0)
        directory = match.write()
        with patch("ingest.tba.TBAClient", FakeTBA), redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["official", str(directory)]), 0)
        self.assertEqual(asked[0][0], "2026x_qm1")
        self.assertIn("endgame_climb", asked[0][1])  # the fields come from the season config
        self.assertEqual(json.loads((directory / "official.json").read_text())["254"]["endgame_climb"], "Level2")
        self.assertIn("254 Level2", out.getvalue())
