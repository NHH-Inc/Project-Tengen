"""Find a win: rank every role plan for a match by its chance to win (playoffs) or expected
ranking points (qualifications).

A plan gives each of our robots a role: score, or defend a named opponent. Each plan is scored by
the outcome model (ratings.py) with two adjustments:

  * a defender gives up most of its own teleop scoring (DEFENDER_COST of it), and
  * the opponent it marks loses the share of its teleop scoring that this defender is measured to
    remove (defense.py effectiveness; a league prior until we have watched it).

Opponents get a say too: their plans are enumerated the same way and our plan is scored against
their best response (robust), so a plan that only works if they play into it ranks low. When our
best straight-up chance is poor, the planner says so and surfaces the plan that maximises win
probability even at a ranking-point cost -- the desperation play.

Season-agnostic: auto and endgame components are untouched by defense (it happens in teleop), and
which components those are is read off their names ("auto...", "endgame..."); everything else is
the model's own learned components.
"""

from __future__ import annotations

from itertools import product

from .defense import effectiveness_of
from .ratings import TeamRatings, is_rp_flag

#: Share of its own teleop scoring a robot gives up to play defense.
DEFENDER_COST = 0.85
#: Default teleop share of a team's total when the season has no explicit teleop component.
DEFAULT_TELEOP_SHARE = 0.6
#: Ranking points for a win / tie (2023-2026 rules); seasons can override via `rp_win`.
RP_WIN, RP_TIE = 3.0, 1.0
#: Below this straight-up win chance, the planner looks for a desperation play.
DESPERATION_BELOW = 0.30


def _is_untouched(name: str) -> bool:
    return "auto" in name or "endgame" in name or is_rp_flag(name) or name in ("rp", "tiebreaker_points")


def teleop_share(model: TeamRatings, team: int) -> float:
    rating = model.rating(team)
    total = rating.get(model.total, 0.0)
    if total <= 0:
        return DEFAULT_TELEOP_SHARE
    teleop = next((rating[c] for c in model.components if c.startswith("teleop") and c.endswith("points")), None)
    if teleop is not None:
        return min(max(teleop / total, 0.0), 1.0)
    untouched = sum(rating[c] for c in model.components if c != model.total and "points" in c
                    and ("auto" in c or "endgame" in c))
    return min(max(1.0 - untouched / total, 0.0), 1.0) if untouched else DEFAULT_TELEOP_SHARE


def _reduce(model: TeamRatings, team: int, fraction: float, into: dict[int, dict[str, float]]) -> None:
    """Remove `fraction` of a team's teleop contribution, component by component."""
    rating = model.rating(team)
    adj = into.setdefault(team, {})
    for name in model.components:
        if name == model.total:
            delta = -fraction * teleop_share(model, team) * rating.get(name, 0.0)
        elif _is_untouched(name):
            continue
        else:
            delta = -fraction * max(rating.get(name, 0.0), 0.0)
        adj[name] = adj.get(name, 0.0) + delta


def plans_for(alliance: list[int], opponents: list[int], max_defenders: int = 1) -> list[dict]:
    """Every role assignment with at most `max_defenders` defenders, each marking one opponent."""
    choices = [("score", None)] + [("defend", o) for o in opponents]
    plans = []
    for roles in product(choices, repeat=len(alliance)):
        defenders = [r for r in roles if r[0] == "defend"]
        if len(defenders) > max_defenders:
            continue
        targets = [r[1] for r in defenders]
        if len(set(targets)) != len(targets):  # two robots on one target is double-coverage waste
            continue
        plans.append({team: {"role": role, "target": target} for team, (role, target) in zip(alliance, roles)})
    return plans


def adjustments(model: TeamRatings, plan: dict, defense: dict | None) -> dict[int, dict[str, float]]:
    adj: dict[int, dict[str, float]] = {}
    for team, role in plan.items():
        if role["role"] != "defend":
            continue
        _reduce(model, team, DEFENDER_COST, adj)
        _reduce(model, role["target"], effectiveness_of(team, defense), adj)
    return adj


def _value(pred: dict, our_side: str, model: TeamRatings, rp_win: float) -> dict:
    p_win = pred["red_win_prob"] if our_side == "red" else 1.0 - pred["red_win_prob"]
    bonus = sum(pred[f"{our_side}_rp"].values())
    return {"win_prob": p_win, "expected_rp": rp_win * p_win + bonus,
            "our_score": pred[f"{our_side}_score"],
            "their_score": pred["blue_score" if our_side == "red" else "red_score"],
            "rp_odds": pred[f"{our_side}_rp"]}


def describe(plan: dict) -> str:
    parts = [f"{team} defends {r['target']}" for team, r in plan.items() if r["role"] == "defend"]
    return "All three score" if not parts else "; ".join(parts) + "; others score"


def find_a_win(model: TeamRatings, ours: list[int], theirs: list[int], our_side: str = "red",
               objective: str = "win", defense: dict | None = None, max_defenders: int = 1,
               opponent_response: bool = True, rp_win: float = RP_WIN, limit: int = 8) -> dict:
    """Rank our plans. objective "win" (playoffs) or "rp" (qualifications)."""
    our_plans = plans_for(ours, theirs, max_defenders)
    their_plans = plans_for(theirs, ours, max_defenders) if opponent_response else [
        {t: {"role": "score", "target": None} for t in theirs}]
    red_teams, blue_teams = (ours, theirs) if our_side == "red" else (theirs, ours)
    key = "win_prob" if objective == "win" else "expected_rp"
    ranked = []
    for plan in our_plans:
        worst = None
        for response in their_plans:
            adj = adjustments(model, plan, defense)
            for team, extra in adjustments(model, response, defense).items():
                slot = adj.setdefault(team, {})
                for name, delta in extra.items():
                    slot[name] = slot.get(name, 0.0) + delta
            value = _value(model.predict(red_teams, blue_teams, adj), our_side, model, rp_win)
            value["their_plan"] = describe(response)
            if worst is None or value[key] < worst[key]:
                worst = value
        ranked.append({"plan": {str(t): r for t, r in plan.items()}, "summary": describe(plan), **worst})
    ranked.sort(key=lambda row: -row[key])
    straight = next((r for r in ranked if r["summary"] == "All three score"), ranked[0])
    best = ranked[0]
    by_win = max(ranked, key=lambda r: r["win_prob"])
    result = {
        "objective": objective,
        "our_side": our_side,
        "baseline": straight,
        "best": best,
        "gain": {"win_prob": round(best["win_prob"] - straight["win_prob"], 4),
                 "expected_rp": round(best["expected_rp"] - straight["expected_rp"], 4)},
        "plans": ranked[:limit],
        "desperation": None,
    }
    if straight["win_prob"] < DESPERATION_BELOW and by_win is not best:
        result["desperation"] = by_win
    for row in result["plans"]:
        row["win_prob"] = round(row["win_prob"], 4)
        row["expected_rp"] = round(row["expected_rp"], 3)
        row["our_score"] = round(row["our_score"], 1)
        row["their_score"] = round(row["their_score"], 1)
    return result
