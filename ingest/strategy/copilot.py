"""Alliance-selection copilot: which pick gives us the best chance to win the event?

The pick list (picklist.py) ranks partners by power and conflict. This answers the question a
drive team actually has during selection: *if we pick X, how likely are we to win the event?*

  1. Simulate the rest of the draft. Every other captain takes the best available team by the
     outcome model's rating (override `others_pick` for a smarter guess). Captains follow the real
     rules: alliance N's captain is the best-ranked team still free when its turn comes, so a
     captain picked by a higher seed promotes everyone below.
  2. Play the playoffs many times. The 8-alliance double-elimination bracket FRC has used since
     2023, finals best of three, every match decided by the outcome model's win probability.
  3. Report, for each candidate pick, our chance to win the event and to reach the finals.

It also judges an invitation: accepting a seat on alliance K vs. declining and picking ourselves.
Everything runs on cached ratings, so a full board recomputes in well under a second.
"""

from __future__ import annotations

import random

from .ratings import TeamRatings

#: The double-elimination bracket: match -> (slot a, slot b). Slots are seeds ("s1") or results
#: of earlier matches ("w3" winner of match 3, "l7" loser of match 7).
BRACKET = {
    1: ("s1", "s8"), 2: ("s4", "s5"), 3: ("s2", "s7"), 4: ("s3", "s6"),
    5: ("l1", "l2"), 6: ("l3", "l4"), 7: ("w1", "w2"), 8: ("w3", "w4"),
    9: ("l7", "w6"), 10: ("l8", "w5"), 11: ("w7", "w8"), 12: ("w10", "w9"),
    13: ("l11", "w12"),
}


def value(model: TeamRatings, team: int) -> float:
    return model.rating(team).get(model.total, 0.0)


def simulate_draft(model: TeamRatings, ranking: list[int], alliances: int = 8, rounds: int = 2,
                   forced: dict[int, int] | None = None, others_pick=None) -> list[list[int]]:
    """Alliances (captain first) after a full draft. `forced` maps alliance number (1-based) to the
    team it picks in its next turn (used to try our candidate picks)."""
    forced = dict(forced or {})
    taken: set[int] = set()
    teams: list[list[int]] = []
    choose = others_pick or (lambda alliance, pool: max(pool, key=lambda t: value(model, t)))

    def pool() -> list[int]:
        return [t for t in ranking if t not in taken]

    def pick_for(index: int) -> None:
        available = pool()
        if not available:
            return
        number = index + 1
        team = forced.pop(number, None)
        if team is None or team in taken:
            team = choose(teams[index], available)
        teams[index].append(team)
        taken.add(team)

    for index in range(alliances):  # round 1: captains form in rank order, each picks at once
        available = pool()
        if not available:
            break
        captain = available[0]
        teams.append([captain])
        taken.add(captain)
        pick_for(index)
    for round_number in range(1, rounds):
        order = range(len(teams) - 1, -1, -1) if round_number % 2 == 1 else range(len(teams))
        for index in order:
            pick_for(index)
    return teams


def win_matrix(model: TeamRatings, alliances: list[list[int]]) -> list[list[float]]:
    n = len(alliances)
    matrix = [[0.5] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            p = model.predict(alliances[i], alliances[j])["red_win_prob"]
            matrix[i][j], matrix[j][i] = p, 1.0 - p
    return matrix


def play_bracket(matrix: list[list[float]], rng: random.Random) -> tuple[int, int]:
    """One playoff. Returns (champion seed index, finalist seed index), 0-based."""
    results: dict[str, int] = {}

    def slot(name: str) -> int:
        return int(name[1:]) - 1 if name[0] == "s" else results[name]

    for match, (a_name, b_name) in BRACKET.items():
        a, b = slot(a_name), slot(b_name)
        a_wins = rng.random() < matrix[a][b]
        results[f"w{match}"], results[f"l{match}"] = (a, b) if a_wins else (b, a)
    upper, lower = results["w11"], results["w13"]
    wins = {upper: 0, lower: 0}
    while max(wins.values()) < 2:
        winner = upper if rng.random() < matrix[upper][lower] else lower
        wins[winner] += 1
    champion = max(wins, key=wins.get)
    return champion, lower if champion == upper else upper


def event_odds(model: TeamRatings, alliances: list[list[int]], sims: int = 4000, seed: int = 7) -> list[dict]:
    """Each alliance's chance to win the event and to reach the finals."""
    if len(alliances) < 8:
        raise ValueError("the double-elimination bracket needs 8 alliances")
    matrix = win_matrix(model, alliances)
    rng = random.Random(seed)
    wins = [0] * len(alliances)
    finals = [0] * len(alliances)
    for _ in range(sims):
        champion, finalist = play_bracket(matrix, rng)
        wins[champion] += 1
        finals[champion] += 1
        finals[finalist] += 1
    return [{"seed": i + 1, "teams": alliances[i], "win_event": round(wins[i] / sims, 4),
             "reach_finals": round(finals[i] / sims, 4)} for i in range(len(alliances))]


def recommend_pick(model: TeamRatings, ranking: list[int], us: int, candidates: int = 12,
                   sims: int = 3000, already: list[list[int]] | None = None) -> dict:
    """For our next pick, every plausible candidate scored by the event-win chance it produces.

    `ranking` is the current qualification ranking (best first). We must be a captain in it, or
    already on an alliance listed in `already` (for a second-round pick)."""
    base = simulate_draft(model, ranking)
    seat = next((i for i, a in enumerate(base) if us in a), None)
    if seat is None or base[seat][0] != us:
        return {"error": f"{us} is not an alliance captain in this ranking"}
    taken_before = {t for a in base[:seat] for t in a} | {base[seat][0]}
    pool = [t for t in ranking if t not in taken_before and t != us]
    pool.sort(key=lambda t: -value(model, t))
    rows = []
    for candidate in pool[:candidates]:
        alliances = simulate_draft(model, ranking, forced={seat + 1: candidate})
        odds = event_odds(model, alliances, sims)
        ours = odds[seat]
        rows.append({"pick": candidate, "rating": round(value(model, candidate), 1),
                     "alliance": ours["teams"], "win_event": ours["win_event"],
                     "reach_finals": ours["reach_finals"]})
    rows.sort(key=lambda r: (-r["win_event"], -r["reach_finals"]))
    straight = next((r for r in rows if r["pick"] == pool[0]), None) if pool else None
    return {"seed": seat + 1, "recommended": rows[0] if rows else None, "best_rated": straight,
            "candidates": rows}


def judge_invite(model: TeamRatings, ranking: list[int], us: int, inviter: int, sims: int = 3000) -> dict:
    """An alliance captain invited us. Compare our event-win chance if we accept vs decline."""
    alliances_accept = simulate_draft(model, ranking, forced={_seat_of(model, ranking, inviter): us})
    accept_seat = next((i for i, a in enumerate(alliances_accept) if us in a), None)
    accept = event_odds(model, alliances_accept, sims)[accept_seat] if accept_seat is not None else None
    # Declining: we stay a captain and cannot be picked by anyone; the inviter picks someone else.
    declined_ranking = ranking  # we remain in the ranking as a captain
    alliances_decline = simulate_draft(model, declined_ranking,
                                       others_pick=lambda alliance, pool: max(
                                           [t for t in pool if t != us] or pool, key=lambda t: value(model, t)))
    decline_seat = next((i for i, a in enumerate(alliances_decline) if us in a), None)
    decline = event_odds(model, alliances_decline, sims)[decline_seat] if decline_seat is not None else None
    choice = "accept"
    if decline and (not accept or decline["win_event"] > accept["win_event"]):
        choice = "decline"
    return {"accept": accept, "decline": decline, "recommendation": choice}


def _seat_of(model: TeamRatings, ranking: list[int], captain: int) -> int:
    alliances = simulate_draft(model, ranking)
    for index, alliance in enumerate(alliances):
        if alliance and alliance[0] == captain:
            return index + 1
    raise ValueError(f"{captain} does not captain an alliance in this ranking")
