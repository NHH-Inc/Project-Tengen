# Outcome model and the Strategy workspace

Everything here works from **official match results** (Statbotics / TBA), so it covers every team
at every event from day one, before we have video of anyone. The video-derived tools (team
profiles, match plan, pick list, field sim) sit beside it in the same workspace.

## The model (`ingest/strategy/ratings.py`)

An EPA-style additive rating per team, **per scoring component**, with nothing season-specific in
the code:

* Components are discovered from the result fields (`auto_points`, `teleop_points`,
  `endgame_points`, `no_foul`, the bonus-RP flags, ...). A new game adds new fields; nothing changes.
* After each match the alliance's error on each component is split over its three teams. The
  learning rate starts high and anneals with matches played; playoff matches count less.
* A new season starts from last season's z-score (`carry`), so week 1 is not a cold start.
* Win probability = normal CDF of the predicted margin over an online-estimated spread.
* Each bonus ranking point has its own online logistic model over the predicted components.
  **Playoff matches are excluded from RP learning**: they award no RP, so their flags are always 0,
  and learning from them taught "strong alliances never earn bonus RP".

Hyperparameters were tuned on 2025 (with 2024 priors), frozen in
`contracts/strategy/predictor.json`, and only then scored on 2026.

## Validation (2026, 18,163 matches, predicted before each match was played)

| | Tengen | Statbotics |
|---|---|---|
| Winner called | 79.5% | 79.9% |
| Brier (lower is better) | **0.1444** | 0.1483 |
| Log loss | **0.4456** | 0.4605 |
| Score RMSE | 67.3 | 67.3 |
| Energized RP Brier | **0.1561** | 0.1663 |
| Supercharged RP Brier | **0.0448** | 0.0566 |
| Traversal RP Brier | 0.0020 | **0.0012** |

Statbotics picks the winner slightly more often; ours gives more honest percentages (better
Brier/log loss, calibration chart on the Model accuracy page). Reproduce:

    python -m ingest.strategy backtest --year 2026          # writes data/reports/predictor-2026.json

## Commands

    python -m ingest.strategy predict  --red 254,1678,971 --blue 4414,1690,2056
    python -m ingest.strategy findawin --us 4414,1690,254 --them 7769,1323,6800
    python -m ingest.strategy copilot  --event 2026arc --before 2026arc_sf1m1
    python -m ingest.strategy ratings  --event 2026cmptx --top 8
    python -m ingest.strategy export-web --year 2026         # refreshes web/src/data/outcome-2026.json

* **findawin** (`planner.py`): every role plan (all score / one defends X / ...), scored against
  the opponents' best response; below a 30% win chance it switches to the highest-variance plan.
* **copilot** (`copilot.py`): snake-draft simulation plus Monte Carlo of the 8-alliance double-
  elimination bracket; recommends the pick that maximises *our chance to win the event*.
* `defense.py` (points denied by a defender, from our video) and `auto_adapt.py` (choose an auto
  that avoids or disrupts the opponents' known routines) are libraries ready for the video data.

## Web (`#/strategy/...`)

The TypeScript port (`web/src/lib/outcome.ts`) mirrors the Python and reads the exported JSON
(a lazily-loaded chunk). **Change the Python first**, re-export, then mirror. Checked: the web
predictor and Find-a-win return the same numbers as the CLI for the same teams.

Pages: Match predictor, Find a win, Draft copilot, Team ratings, Model accuracy, plus the
video-derived Team profiles, Match plan, Pick list and Field sim.
