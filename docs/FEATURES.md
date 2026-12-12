# The scouting features

Tengen answers **"how does this team play, and how do we beat it?"** This page lists the
behaviour it measures and how those measurements become profiles, predictions and counters. All
29 features are built (`ingest/strategy/features.py`); the live count is on the
[progress page](https://nhh-inc.github.io/Project-Tengen/progress.html#features), and the list it
counts is `ingest/strategy/catalogue.py`.

## Five layers, each with one job

```
 video (file / our camera / stream)
   │
 [1] PERCEPTION      detect → track → identify team → field position → launch events
   ▼
 [2] ROBOT TIMELINE  one record per robot per match: 10 Hz field x/y, heading, speed,
   │                 team, alliance, phase, zone, launch events
   ▼
 [3] FEATURES        per robot per match: the behaviour numbers below
   ▼
 [4] PROFILE         per team across matches: tendencies with sample sizes, and predictions
   ▼
 [5] COUNTER + UI    counter-strategy cards, match plans, pick lists, evidence clips
```

**The robot timeline is the hinge** (`contracts/timeline.schema.json`). Features never touch
pixels, so any perception improvement improves every strategy output, and a new game changes the
season file, not the code. Zones (shooting spots, loading stations, scoring areas, starting
positions, endgame area) are polygons in field feet inside the season JSON
(`contracts/strategy/<year>.json`).

## The feature catalogue

Each feature lists what it needs. **ID** = team identity, **XY** = field position, **L** = launch
detection.

### Positioning and movement
1. **Zone dwell map**: share of teleop in each season zone. *XY*
2. **Heat map** per team, across matches. *XY, ID*
3. **Preferred side/lane**: left/centre/right lane share, and routes between zones. *XY*
4. **Distance driven** and **top/typical speed**. *XY*
5. **Time stationary vs moving**, and where it parks. *XY*
6. **Field-half split**: own half vs opponent half. *XY*

### Scoring
7. **Shooting spots**: launch positions clustered into one to three favourite spots. *XY, L*
8. **Dwell at shooting spot**: how long it sits before and while shooting. *XY, L*
9. **Shots per visit**, and **volley rhythm** (time between launches in a burst). *L*
10. **Shoot-on-the-move vs stop-to-shoot** (speed at launch). *XY, L*
11. **Shooting range**: distance from launch spot to goal. *XY, L*
12. **Made/missed per spot**, only where ball tracking is confident. *L*

### Cycling
13. **Volley interval**: start-to-start time between shooting visits (a true reload-to-reload
    cycle needs intake events). *XY, L*
14. **Source preference**: floor vs loading station vs human player. *XY*
15. **Cycles per match**, and whether it slows down when defended or late in the match. *XY, L*

### Autonomous
16. **Starting position**, identified before robots move. *XY, ID*
17. **Auto path fingerprint**: the 15 s trajectory, compared across matches. *XY*
18. **Auto variants**: how many distinct autos it ran, and which one when. *XY*

### Defense and interaction
19. **Defense time**: time in the opponent's half near opponent robots. *XY*
20. **Who it defends**: the opponent robot it shadows most. *XY, ID*
21. **Defended-against response**: does its cycle collapse when someone sits on it? *XY*
22. **Contact and pin events**: two robots within a bumper width, both slow. *XY*

### Endgame and reliability
23. **Endgame start time**: when it stops scoring for the endgame. *XY*
24. **Endgame result** and its points, from the season config. *XY*
25. **Immobile periods**: dead robot, brownout, tipped. *XY*
26. **Consistency score**: how similar its matches are to each other.

### Alliance level
27. **Role**: scorer, feeder, defender or hybrid, from the mix above.
28. **Alliance coordination**: who takes which zone, and spacing between partners.
29. **Congestion**: shooting spots where two partners crowd each other.

## Profiles, predictions and counters

**Statistics and rules first, not machine learning.** A team plays roughly 10 to 12 qualification
matches per event, far too few for a learned model per team.

- **Profile:** each feature as a distribution across the team's matches, always with *n*.
  "Shoots from the left trench spot in 7 of 8 matches." Never "always."
- **Prediction:** the next match's most likely start position, auto path, shooting spots, cycle
  count and defense probability, each with a confidence.
- **Counters:** rules that map tendencies to advice. Each card shows *why* and links the evidence
  (video timestamps). For example:
  - Fixed auto path → "contest the pieces at X in auto."
  - One shooting spot, stop-to-shoot → "defend spot X; their cycle time goes from 9 s to 16 s
    when defended (2 matches of evidence)."
  - Late endgame start → "pressure them before T−25 s."
  - Collapses under defense → "assign a defender."

Match outcomes (win probability and bonus ranking points) come from a separate model built on
official results, described in [OUTCOME-MODEL.md](OUTCOME-MODEL.md).

**How we know it works: the next-match test.** For every team with at least 4 analysed matches,
build the profile from matches 1..k, predict match k+1, and score it: did the predicted shooting
spot match, was the start position right, was the cycle count within ±2?
