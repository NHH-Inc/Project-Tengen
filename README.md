<p align="center">
  <img src="brand/tengen-logo.svg" width="340" alt="Tengen">
</p>

<p align="center">
  <b>FRC match video in. How every team plays, and how to beat it, out.</b><br>
  Offline on a laptop in the stands, or in the browser.
</p>

<p align="center">
  <a href="https://github.com/NHH-Inc/Project-Tengen/actions/workflows/ci.yml"><img src="https://github.com/NHH-Inc/Project-Tengen/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://nhh-inc.github.io/Project-Tengen/progress.html#project"><img src="docs/status/badge-project.svg" alt="project"></a>
  <a href="https://nhh-inc.github.io/Project-Tengen/progress.html#features"><img src="docs/status/badge-features.svg" alt="features"></a>
  <a href="https://nhh-inc.github.io/Project-Tengen/progress.html"><img src="docs/status/badge-heldout.svg" alt="held-out"></a>
  <a href="https://nhh-inc.github.io/Project-Tengen/progress.html#models"><img src="docs/status/badge-tracking.svg" alt="tracked"></a>
</p>

<p align="center">
  <a href="https://nhh-inc.github.io/Project-Tengen/app/"><b>Open the app</b></a> ·
  <a href="https://nhh-inc.github.io/Project-Tengen/">Website</a> ·
  <a href="docs/DESKTOP.md">Run it</a> ·
  <a href="docs/HOW-TENGEN-WORKS.md">How it works</a> ·
  <a href="docs/OUTCOME-MODEL.md">Predictions</a> ·
  <a href="docs/VISION-UPGRADES.md">Vision</a> ·
  <a href="docs/MODELS.md">Models</a>
</p>

![Tengen on a 2026 Championship match: tracked robots, and every path and shot of the match from above](docs/assets/hero.jpg)

<sub>2026 Championship, Curie qualification 10. Left: the six robots Tengen tracks. Right: every
path and shot (yellow) of the match from above, from the field's own AprilTags.</sub>

## At a glance

| **18,163** | **0.1444** | **64.5%** | **68%** | **29 / 29** | **698** |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 2026 matches predicted, each before it was played | win-probability Brier score (Statbotics: 0.1483) | held-out frames where the detector finds all six robots | of a Championship match with all six robots tracked (was 25%) | scouting features built from real robot data | automated tests |

## What it does

- **See.** Finds and follows all six robots in a broadcast, a phone recording or a webcam, through
  occlusion. Puts them on the field in feet from the field's own AprilTags, and reads the match
  clock off the scoreboard so auto, teleop and endgame are where the referees had them.
- **Know who is who.** Reads team numbers off bumpers, constrained to the match roster, then
  re-identifies every robot after the match, window by window: decisive reads anchor it, continuity
  and elimination fill the gaps.
- **Score each robot.** Splits each rise on the broadcast scoreboard among the robots that launched
  just before it, so every robot gets points, not just shots.
- **Measure behaviour.** 29 features: shooting spots and dwell, volleys, made and missed, cycle
  times and late-match slowdown, pick-up sources, auto starts and paths, defense given and taken,
  contact and pins, dead time, climbs, role, alliance spacing and crowding.
- **Predict.** Win probability and bonus ranking-point odds for any match, from per-component team
  ratings validated on every 2026 match. A field simulator for blocking and scoring.
- **Plan.** Team profiles where every claim carries its evidence. Counters, a match plan, the best
  role plan against the opponents' best response, an alliance-pick engine, and a draft copilot that
  gives event-win odds for every pick.

## Predictions, measured

Every 2026 match predicted before it was played, from data available at the time, and scored
against what happened. Statbotics is the public baseline.

<p align="center">
  <img src="docs/assets/readme/calibration.svg" width="49%" alt="Win probability calibration, Tengen vs Statbotics">
  <img src="docs/assets/readme/bonus-rp.svg" width="49%" alt="Bonus ranking-point Brier scores, Tengen vs Statbotics">
</p>

| | Tengen | Statbotics |
|---|---:|---:|
| Winner called | 79.5% | 79.9% |
| Brier (lower is better) | **0.1444** | 0.1483 |
| Log loss | **0.4456** | 0.4605 |
| Energized RP Brier | **0.1561** | 0.1663 |
| Supercharged RP Brier | **0.0448** | 0.0566 |
| Traversal RP Brier | 0.0020 | **0.0012** |

Tengen's probabilities are better calibrated: a side Tengen gives 65% wins 70% of the time, where
a side Statbotics gives 65% wins 77%, so Statbotics is underconfident. Tengen calls the winner
slightly less often, and Traversal is rare enough that both are near zero. Method and caveats: [OUTCOME-MODEL.md](docs/OUTCOME-MODEL.md).

## Vision, measured

<p align="center">
  <img src="docs/assets/readme/models.svg" width="49%" alt="Held-out score of every Tengen detector">
</p>

| | Before | Now |
|---|---:|---:|
| Held-out frames, all six robots found | 41.0% (v1) | **64.5%** (v3) |
| Championship match, all six tracked at once | 25% | **68%** |
| Teams named on a real match (2026tuis_qm29) | 2 of 6 | **4 of 6** |
| Scoreboard read on Curie qm10 vs official | — | 465–430 vs 479–441 |

Held-out frames come from 25 events no model has trained on, and the same 400 frames score every
model. Details: [MODELS.md](docs/MODELS.md), [VISION-UPGRADES.md](docs/VISION-UPGRADES.md).

## Progress

[![status](docs/status/status.svg)](https://nhh-inc.github.io/Project-Tengen/progress.html)

<sub>Held-out: one cell per frame, one block per event. Scouting features: the
[feature catalogue](docs/FEATURES.md), one cell each. Whole
project: everything Tengen is meant to do, from seeing robots to shipping the app; an item counts
when it is on main and has run on real data, and the open ones say what they need. All of it is
generated from [`training/registry`](training/registry) and
[`catalogue.py`](ingest/strategy/catalogue.py) by `python -m tools.status`, never typed in.
[Progress page](https://nhh-inc.github.io/Project-Tengen/progress.html) ·
[History](https://nhh-inc.github.io/Project-Tengen/history.html)</sub>

## How it works

```mermaid
flowchart LR
  V[Match video] --> D[Detect and track<br/>YOLO11, six identities]
  D --> F[Field position<br/>AprilTags]
  D --> K[Match clock<br/>scoreboard]
  D --> B[Who is who<br/>bumpers, hindsight]
  F --> T[Timeline<br/>10 Hz per robot]
  K --> T
  B --> T
  S[Scoreboard rises] --> P[Points per robot]
  T --> X[Behaviour features]
  P --> X
  X --> R[Team profiles<br/>and counters]
  A[(TBA and Statbotics)] --> O[Outcome model]
  R --> M[Match plan, picks,<br/>draft copilot]
  O --> M
```

## Quick start

The desktop app needs no server, browser or database.

```powershell
py -3.13 -m venv .venv-desktop
.venv-desktop\Scripts\python -m pip install -r requirements-desktop.txt
.venv-desktop\Scripts\python tengen.py
```

Then double-click **`Launch Tengen.cmd`** next time (on a Mac, `./setup-desktop.sh` and
**`Launch Tengen.command`**). **Open video…**, then **Analyze video…**, then the **Strategy** tab.
Details: [DESKTOP.md](docs/DESKTOP.md). The web app and ingest service:
[WEB-AND-API.md](docs/WEB-AND-API.md).

## Documentation

| | |
|---|---|
| [How Tengen works](docs/HOW-TENGEN-WORKS.md) | The whole system in plain words |
| [Doc 0](docs/frc-scouting-0-contract.md) | The shared contract. Read before changing a data format. |
| [Outcome model](docs/OUTCOME-MODEL.md) · [Vision upgrades](docs/VISION-UPGRADES.md) | What was measured, and how |
| [Features](docs/FEATURES.md) | The 29 behaviours Tengen measures, and how they become counters |
| [Models](docs/MODELS.md) · [Improving the model](docs/IMPROVING-THE-MODEL.md) | Every detector, and how to beat the current one |
| [Desktop](docs/DESKTOP.md) · [Web and API](docs/WEB-AND-API.md) · [Running](docs/RUNNING.md) | Using it |
| [Training](docs/TRAINING.md) · [Labelling](docs/LABELLING.md) | Building models |

## Team

Built by FRC students: Justin ([@ComplexKing](https://github.com/ComplexKing)), Robert
([@rtrod](https://github.com/rtrod)) and Nathaniel ([@shenjiatv-jpg](https://github.com/shenjiatv-jpg)).
Questions, footage and help are welcome in [GitHub issues](https://github.com/NHH-Inc/Project-Tengen/issues).

## License

Tengen's own source code and documentation are licensed under the [MIT License](LICENSE).

Tengen builds on open-source projects that keep their own licenses; see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). In particular, the robot detector is trained and
run with Ultralytics YOLO (AGPL-3.0), so the trained model files and the Windows app, which bundles
Ultralytics, are covered by AGPL-3.0 when they are shared. Datasets, field layouts and media keep
their own licenses and attribution requirements.

## Credits and disclaimer

FIRST®, FRC® and REBUILT™ are trademarks of FIRST. Tengen is an independent student project and
is not affiliated with or endorsed by FIRST. Match frames shown here come from public FIRST
broadcasts. Match results come from [The Blue Alliance](https://www.thebluealliance.com) and the
prediction baseline from [Statbotics](https://www.statbotics.io). The 2026 AprilTag layout is
WPILib's (BSD-3-Clause, see [its attribution](contracts/fields/2026-apriltags.ATTRIBUTION.md)); the
first training images came from two CC BY 4.0 Roboflow Universe datasets.
