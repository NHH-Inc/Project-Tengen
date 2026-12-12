"""The outcome model, its validation harness, and everything built on it: the find-a-win planner,
the alliance-selection copilot, opponent-adaptive autos, defense value and per-robot scoring.

Synthetic leagues with known truth, so each claim is pinned: ratings recover true strengths, win
probabilities are calibrated, a defender that really suppresses scoring is valued, and scoreboard
points land on the robot that was shooting.
"""

import random
import unittest

from ingest.strategy import auto_adapt, copilot, defense, planner, scoring_attribution
from ingest.strategy.backtest import Scorer, run_season
from ingest.strategy.matchdata import from_statbotics, from_tba, match_sort_key
from ingest.strategy.ratings import RatingConfig, TeamRatings, norm_cdf


def league(n_teams=60, n_matches=1500, seed=3, noise=12.0):
    """Teams with true strengths; matches scored as the sum of strengths plus noise, with a
    ranking point flag when an alliance's fuel tops a threshold."""
    rng = random.Random(seed)
    strength = {1000 + i: rng.uniform(5, 45) for i in range(n_teams)}
    teams = list(strength)
    matches = []
    for k in range(n_matches):
        six = rng.sample(teams, 6)
        red, blue = six[:3], six[3:]
        rs = sum(strength[t] for t in red) + rng.gauss(0, noise)
        bs = sum(strength[t] for t in blue) + rng.gauss(0, noise)
        rf, bf = 0.6 * rs, 0.6 * bs
        matches.append({
            "key": f"2099test_qm{k}", "event": "2099test", "week": k // 300, "elim": False,
            "comp_level": "qm", "set_number": 1, "match_number": k, "time": k,
            "red": red, "blue": blue, "red_score": rs, "blue_score": bs,
            "winner": "red" if rs > bs else "blue",
            "red_components": {"no_foul": rs, "fuel": rf, "auto_points": 0.2 * rs, "rp_1": float(rf > 45)},
            "blue_components": {"no_foul": bs, "fuel": bf, "auto_points": 0.2 * bs, "rp_1": float(bf > 45)},
            "baseline": {},
        })
    return strength, matches


class RatingsTests(unittest.TestCase):
    def test_ratings_recover_true_strength_order(self):
        strength, matches = league()
        model = TeamRatings()
        for m in matches:
            model.update(m)
        learned = {t: model.rating(t)["no_foul"] for t in strength}
        top_true = sorted(strength, key=strength.get)[-10:]
        top_learned = sorted(learned, key=learned.get)[-10:]
        self.assertGreaterEqual(len(set(top_true) & set(top_learned)), 7)

    def test_components_are_discovered_not_hardcoded(self):
        _, matches = league(n_matches=5)
        model = TeamRatings()
        model.update(matches[0])
        self.assertEqual(model.total, "no_foul")
        self.assertIn("fuel", model.components)
        self.assertEqual(model.rp_flags, ["rp_1"])

    def test_season_backtest_beats_coin_and_is_calibrated(self):
        _, matches = league(n_matches=2500)
        result = run_season(matches)
        summary = result["ours_all"]
        self.assertGreater(summary["accuracy"], 0.75)
        self.assertLess(summary["brier"], 0.2)
        for row in summary["calibration"]:
            if row["n"] >= 150:
                self.assertAlmostEqual(row["predicted"], row["actual"], delta=0.12)
        self.assertLess(summary["ranking_points"].get("rp_1", {"brier": 0})["brier"] if summary["ranking_points"] else 0, 1)

    def test_rp_flag_probability_tracks_threshold(self):
        strength, matches = league(n_matches=2500)
        model = TeamRatings()
        for m in matches:
            model.update(m)
        strong = sorted(strength, key=strength.get)[-3:]
        weak = sorted(strength, key=strength.get)[:3]
        pred = model.predict(strong, weak)
        self.assertGreater(pred["red_rp"]["rp_1"], 0.7)
        self.assertLess(pred["blue_rp"]["rp_1"], 0.3)

    def test_playoff_zero_flags_do_not_teach_strong_alliances_to_miss_rp(self):
        strength, matches = league(n_matches=2500)
        for m in matches[-600:]:  # the strongest-looking late matches become playoffs: flags forced to 0
            m["elim"] = True
            m["red_components"]["rp_1"] = 0.0
            m["blue_components"]["rp_1"] = 0.0
        model = TeamRatings()
        for m in matches:
            model.update(m)
        strong = sorted(strength, key=strength.get)[-3:]
        weak = sorted(strength, key=strength.get)[:3]
        self.assertGreater(model.predict(strong, weak)["red_rp"]["rp_1"], 0.7)

    def test_prior_z_moves_new_team_start(self):
        _, matches = league(n_matches=400)
        model = TeamRatings(prior_z={77: 2.0, 78: -2.0})
        for m in matches:
            model.update(m)
        self.assertGreater(model.rating(77)["no_foul"], model.rating(78)["no_foul"])

    def test_adjustments_change_prediction_without_touching_ratings(self):
        _, matches = league(n_matches=300)
        model = TeamRatings()
        for m in matches:
            model.update(m)
        red, blue = matches[0]["red"], matches[0]["blue"]
        before = model.predict(red, blue)["red_win_prob"]
        stored = dict(model.rating(red[0]))
        after = model.predict(red, blue, {red[0]: {"no_foul": -40.0}})["red_win_prob"]
        self.assertLess(after, before)
        self.assertEqual(stored, model.rating(red[0]))

    def test_norm_cdf(self):
        self.assertAlmostEqual(norm_cdf(0), 0.5)
        self.assertAlmostEqual(norm_cdf(1.96), 0.975, places=3)


class ScorerTests(unittest.TestCase):
    def test_perfect_and_coinflip(self):
        s = Scorer()
        s.add(1.0, 1.0)
        s.add(0.0, 0.0)
        self.assertEqual(s.summary()["accuracy"], 1.0)
        self.assertLess(s.summary()["brier"], 1e-6)
        c = Scorer()
        c.add(0.5, 1.0)
        self.assertAlmostEqual(c.summary()["brier"], 0.25)

    def test_ties_excluded_from_accuracy(self):
        s = Scorer()
        s.add(0.9, 0.5)
        s.add(0.9, 1.0)
        self.assertEqual(s.summary()["accuracy"], 1.0)


class MatchDataTests(unittest.TestCase):
    def test_statbotics_normalisation(self):
        raw = {"key": "2026x_qm1", "event": "2026x", "week": 1, "elim": False, "comp_level": "qm",
               "set_number": 1, "match_number": 1, "time": 5, "status": "Completed",
               "alliances": {"red": {"team_keys": [1, 2, 3]}, "blue": {"team_keys": [4, 5, 6]}},
               "pred": {"red_win_prob": 0.6, "red_score": 10, "blue_score": 8, "red_rp_1": 0.2},
               "result": {"winner": "red", "red_score": 12, "blue_score": 9, "red_no_foul": 11,
                          "blue_no_foul": 9, "red_energized_rp": True, "blue_energized_rp": False}}
        m = from_statbotics(raw)
        self.assertEqual(m["red"], [1, 2, 3])
        self.assertEqual(m["red_components"]["energized_rp"], 1.0)
        self.assertEqual(m["baseline"]["red_win_prob"], 0.6)
        self.assertIsNone(from_statbotics({**raw, "status": "Upcoming"}))

    def test_tba_normalisation_flattens_breakdown(self):
        raw = {"key": "2026x_sf1m1", "event_key": "2026x", "comp_level": "sf", "set_number": 1,
               "match_number": 1, "actual_time": 9, "winning_alliance": "blue",
               "alliances": {"red": {"score": 5, "team_keys": ["frc1", "frc2", "frc3"]},
                             "blue": {"score": 7, "team_keys": ["frc4", "frc5", "frc6"]}},
               "score_breakdown": {"red": {"hub": {"fuel": 3}, "rp": True}, "blue": {"hub": {"fuel": 4}}}}
        m = from_tba(raw)
        self.assertTrue(m["elim"])
        self.assertEqual(m["red_components"]["hub.fuel"], 3.0)
        self.assertEqual(m["red_components"]["rp"], 1.0)
        self.assertEqual(m["blue"], [4, 5, 6])

    def test_sort_key_orders_by_time(self):
        a = {"time": 2, "comp_level": "qm"}
        b = {"time": 1, "comp_level": "f"}
        self.assertEqual(sorted([a, b], key=match_sort_key)[0], b)


def trained_model():
    strength, matches = league(n_matches=1800)
    model = TeamRatings()
    for m in matches:
        model.update(m)
    return strength, model


class PlannerTests(unittest.TestCase):
    def test_plans_respect_defender_limit(self):
        plans = planner.plans_for([1, 2, 3], [4, 5, 6], max_defenders=1)
        self.assertEqual(len(plans), 1 + 3 * 3)
        self.assertTrue(all(sum(r["role"] == "defend" for r in p.values()) <= 1 for p in plans))

    def test_effective_defense_on_star_beats_all_score_for_weak_defender(self):
        strength, model = trained_model()
        ordered = sorted(strength, key=strength.get)
        weak_def, mid1, mid2 = ordered[0], ordered[30], ordered[31]
        star, mid3, mid4 = ordered[-1], ordered[29], ordered[28]
        lockdown = {str(weak_def): {"effectiveness": 0.9}}
        result = planner.find_a_win(model, [weak_def, mid1, mid2], [star, mid3, mid4], "red",
                                    objective="win", defense=lockdown, opponent_response=False)
        self.assertIn(f"{weak_def} defends {star}", result["best"]["summary"])
        self.assertGreater(result["gain"]["win_prob"], 0)

    def test_useless_defender_never_recommended(self):
        strength, model = trained_model()
        ordered = sorted(strength, key=strength.get)
        ours, theirs = ordered[-3:], ordered[:3]
        useless = {str(t): {"effectiveness": 0.0} for t in ours}
        result = planner.find_a_win(model, ours, theirs, "blue", defense=useless)
        self.assertEqual(result["best"]["summary"], "All three score")

    def test_desperation_surfaces_when_outmatched(self):
        strength, model = trained_model()
        ordered = sorted(strength, key=strength.get)
        result = planner.find_a_win(model, ordered[:3], ordered[-3:], "red", objective="rp",
                                    defense={str(t): {"effectiveness": 0.9} for t in ordered[:3]})
        self.assertLess(result["baseline"]["win_prob"], planner.DESPERATION_BELOW)


class CopilotTests(unittest.TestCase):
    def test_bracket_has_one_champion_and_strongest_wins_most(self):
        strength, model = trained_model()
        ranking = sorted(strength, key=lambda t: -strength[t])
        alliances = copilot.simulate_draft(model, ranking)
        self.assertEqual(len(alliances), 8)
        self.assertTrue(all(len(a) == 3 for a in alliances))
        self.assertEqual(len({t for a in alliances for t in a}), 24)
        odds = copilot.event_odds(model, alliances, sims=1500)
        self.assertAlmostEqual(sum(o["win_event"] for o in odds), 1.0, places=3)
        self.assertAlmostEqual(sum(o["reach_finals"] for o in odds), 2.0, places=3)
        # Snake drafts can make seed 2 stronger than seed 1; the strongest alliance must win most.
        power = [sum(model.rating(t)["no_foul"] for t in a) for a in alliances]
        strongest = max(range(8), key=lambda i: power[i]) + 1
        self.assertEqual(max(odds, key=lambda o: o["win_event"])["seed"], strongest)

    def test_captain_picked_by_higher_seed_promotes_next(self):
        strength, model = trained_model()
        ranking = sorted(strength, key=lambda t: -strength[t])
        alliances = copilot.simulate_draft(model, ranking, forced={1: ranking[1]})
        self.assertEqual(alliances[0][:2], [ranking[0], ranking[1]])
        self.assertEqual(alliances[1][0], ranking[2])

    def test_recommend_pick_returns_ranked_candidates(self):
        strength, model = trained_model()
        ranking = sorted(strength, key=lambda t: -strength[t])
        us = copilot.simulate_draft(model, ranking)[3][0]  # whoever captains alliance 4
        rec = copilot.recommend_pick(model, ranking, us, candidates=5, sims=800)
        self.assertEqual(rec["seed"], 4)
        rows = rec["candidates"]
        self.assertEqual(rows, sorted(rows, key=lambda r: (-r["win_event"], -r["reach_finals"])))
        self.assertIn(us, rec["recommended"]["alliance"])


GEOM = {"field_length_ft": 54.0, "field_width_ft": 27.0}


class AutoAdaptTests(unittest.TestCase):
    def test_partner_collision_lowers_value(self):
        path_a = [[5, 5], [8, 5], [11, 5]]
        partner = {"team": 2, "tendencies": {"auto": {"routines": [{"matches": 5, "path": [[5, 5], [8, 5.5], [11, 5]]}]}}}
        safe = {"name": "safe", "path": [[5, 20], [8, 20], [11, 20]], "points": 10}
        crash = {"name": "crash", "path": path_a, "points": 12}
        best = auto_adapt.choose_auto([safe, crash], [partner], [], GEOM)
        self.assertEqual(best["best"]["auto"], "safe")

    def test_opponent_paths_are_rotated(self):
        self.assertEqual(auto_adapt.rotate([[4, 7], None], GEOM), [[50, 20], None])

    def test_disrupting_opponent_auto_adds_value(self):
        opp = {"team": 9, "tendencies": {"auto": {"routines": [{"matches": 4, "path": [[27, 13.5]]}]}}}
        contest = {"name": "contest", "path": [[27, 13.5]], "points": 5}
        quiet = {"name": "quiet", "path": [[5, 5]], "points": 5}
        res = auto_adapt.choose_auto([quiet, contest], [], [opp], GEOM, {9: 30.0})
        self.assertEqual(res["best"]["auto"], "contest")

    def test_joint_split_avoids_partner_collisions(self):
        libs = {1: [{"name": "mid", "path": [[10, 13]], "points": 9}, {"name": "left", "path": [[10, 3]], "points": 6}],
                2: [{"name": "mid", "path": [[10, 13]], "points": 9}, {"name": "right", "path": [[10, 24]], "points": 6}]}
        res = auto_adapt.split_alliance_autos(libs, [], GEOM)
        self.assertNotEqual(res["assignment"]["1"], res["assignment"]["2"])
        self.assertEqual(res["value"], 15.0)


def timeline(key, team, alliance, launches):
    return {"robot_key": key, "team": team, "alliance": alliance, "rate_hz": 10,
            "launches": [{"t": t, "phase": "teleop"} for t in launches]}


class DefenseTests(unittest.TestCase):
    def test_defender_that_halves_scoring_is_credited(self):
        # Target 254 shoots every second when free, every 4 s when marked (t 50-80) by 118.
        tl = [timeline("r1", 254, "red", [t for t in range(20, 120) if (t < 50 or t >= 80) or t % 4 == 0]),
              timeline("b1", 118, "blue", [])]
        rows = {"r1": [], "b1": []}
        for i in range(200, 1200):
            t = i / 10
            rows["r1"].append({"t": t, "phase": "teleop", "x": 40.0, "y": 10.0, "ax": 14.0})
            near = 50 <= t < 80
            rows["b1"].append({"t": t, "phase": "teleop", "x": 42.0 if near else 10.0, "y": 10.0,
                               "ax": 42.0 if near else 10.0})
        pairs = defense.denied_in_match(tl, rows, GEOM, points_per_launch=2.0)
        self.assertEqual(len(pairs), 1)
        row = pairs[0]
        self.assertEqual((row["defender"], row["target"]), ("118", 254))
        self.assertAlmostEqual(row["marked_s"], 30.0, delta=0.2)
        self.assertGreater(row["denied_launches"], 15)
        summary = defense.defender_summary({"m1": pairs})
        self.assertGreater(summary["118"]["effectiveness"], defense.PRIOR_EFFECTIVENESS)
        self.assertEqual(defense.effectiveness_of(118, summary), summary["118"]["effectiveness"])
        self.assertEqual(defense.effectiveness_of(999, summary), defense.PRIOR_EFFECTIVENESS)


class AttributionTests(unittest.TestCase):
    def test_clean_scores_rejects_drops_and_leaps(self):
        raw = [(0, 0, 0), (1, 2, 0), (2, 1, 0), (3, 900, 0), (4, 5, 3), (5, None, 4)]
        clean = scoring_attribution.clean_scores(raw)
        self.assertEqual([r for _, r, _ in clean], [0, 2, 2, 2, 5, 5])
        self.assertEqual(clean[-1][2], 4)

    def test_points_go_to_the_robot_that_was_shooting(self):
        launches, readings = [], []
        red, blue = 0, 0
        for t10 in range(0, 1500):
            t = t10 / 10
            if t10 % 30 == 0 and t < 100:          # 254 launches every 3 s, scores 2 each
                launches.append({"t": t, "robot": 254, "alliance": "red"})
            if t10 % 50 == 0 and t < 100:          # 1678 launches every 5 s, misses every other
                launches.append({"t": t, "robot": 1678, "alliance": "red"})
            readings.append((t, red, blue))
            # Score arrives 1.4 s after each 254 launch; half of 1678's launches count.
            if t10 >= 14 and (t10 - 14) % 30 == 0 and (t10 - 14) / 10 < 100:
                red += 2
            if t10 >= 14 and (t10 - 14) % 100 == 0 and (t10 - 14) / 10 < 100:
                red += 2
            if t10 == 1400:
                red += 10  # a climb: no launch explains it
        result = scoring_attribution.attribute(readings, launches)
        by_robot = {r["robot"]: r for r in result["robots"]}
        self.assertGreater(by_robot[254]["points_per_launch"], by_robot[1678]["points_per_launch"])
        self.assertEqual(result["unattributed"]["red"], 10.0)
        total = sum(r["points"] for r in result["robots"]) + result["unattributed"]["red"]
        self.assertAlmostEqual(total, result["final_score"]["red"], delta=0.01)
        check = scoring_attribution.reconcile_with_official(result, {"red": red, "blue": 0})
        self.assertTrue(check["ok"])


if __name__ == "__main__":
    unittest.main()
