"""The strategy feature catalogue from docs/STRATEGY-PLAN.md, the whole-project list, and which exist.

The status treemap and the history chart read this, so "how much of the strategy layer is built"
is a list someone can check line by line, not a percentage someone typed. A feature counts as
built when `features.py` or `profile.py` computes it from real data; `added` is the date it
landed. Partial work does not count: routes between zones are not built just because lanes are.
"""

from __future__ import annotations

#: (category, short label, description, added or None)
FEATURES: list[tuple[str, str, str, str | None]] = [
    ("Positioning", "Zones", "Zone dwell map: share of teleop in each zone", "2026-10-12"),
    ("Positioning", "Heat", "Heat map per team, aggregated across matches", "2026-10-30"),
    ("Positioning", "Lanes", "Preferred lane", "2026-10-12"),
    ("Positioning", "Speed", "Distance driven, typical and top speed", "2026-10-12"),
    ("Positioning", "Still", "Time stationary vs moving", "2026-10-12"),
    ("Positioning", "Half", "Own half vs opponent half", "2026-10-12"),
    ("Scoring", "Spots", "Shooting spots, clustered", "2026-10-12"),
    ("Scoring", "Dwell", "Dwell at the shooting spot", "2026-10-12"),
    ("Scoring", "Volley", "Shots per volley", "2026-10-12"),
    ("Scoring", "Moving", "Shoot on the move vs stop to shoot", "2026-10-12"),
    ("Scoring", "Range", "Shooting range from the hub", "2026-10-12"),
    ("Scoring", "Made", "Made/missed per spot, where ball tracking is confident", "2026-12-11"),
    ("Cycling", "Interval", "Volley interval (cycle-time proxy)", "2026-10-12"),
    ("Cycling", "Source", "Pick-up source preference", "2026-12-11"),
    ("Cycling", "Fatigue", "Cycles per match and late-match slowdown", "2026-12-11"),
    ("Auto", "Start", "Starting position", "2026-10-12"),
    ("Auto", "Path", "Auto path fingerprint", "2026-10-12"),
    ("Auto", "Routines", "Auto variants across matches", "2026-10-12"),
    ("Defense", "Time", "Defense time near opponents", "2026-10-12"),
    ("Defense", "Marked", "Who it defends", "2026-10-12"),
    ("Defense", "Response", "Cycle time when defended against", "2026-12-11"),
    ("Defense", "Contact", "Contact and pin events", "2026-12-11"),
    ("Endgame", "Leaves", "When it stops scoring for the endgame", "2026-10-12"),
    ("Endgame", "Climb", "Endgame position and success", "2026-12-11"),
    ("Endgame", "Dead", "Immobile periods", "2026-12-11"),
    ("Endgame", "Steady", "Consistency across matches", "2026-12-11"),
    ("Alliance", "Role", "Role: scorer, feeder, defender", "2026-12-11"),
    ("Alliance", "Coord", "Alliance coordination and spacing", "2026-12-11"),
    ("Alliance", "Crowd", "Congestion at shared spots", "2026-12-11"),
]


#: The whole project, not only the scouting features above: seeing robots, knowing who they are,
#: what they scored, predicting and planning matches, and the apps that deliver it. Same rule: an
#: item counts when it is on main and has run on real data -- a library that has only met synthetic
#: input, or a build nobody has run end to end, is listed with None and says what is missing.
PROJECT: list[tuple[str, str, str, str | None]] = [
    ("See", "Detect", "Robot detector trained on FRC footage, scored on held-out events", "2026-09-03"),
    ("See", "Track", "Six robot identities held through occlusion", "2026-10-13"),
    ("See", "Field", "Field positions in feet from the field's own AprilTags", "2026-09-04"),
    ("See", "Clock", "Match clock read off the scoreboard", "2026-10-12"),
    ("See", "Shots", "Launch detection and shot tracking", "2026-09-10"),
    ("See", "Goals", "Goal entries from AprilTag geometry", "2026-09-12"),
    ("See", "Mining", "Label packs mined from the detector's own mistakes", "2026-10-12"),
    ("See", "Interlace", "Broadcast de-interlacing before bumper reads", "2026-12-11"),
    ("See", "Multicam", "Several cameras fused into one field (needs real multi-camera footage)", None),
    ("Who", "Bumpers", "Team numbers off bumpers, checked against the scoreboard roster", "2026-09-04"),
    ("Who", "Relabel", "Robots re-identified after the match, window by window", "2026-12-11"),
    ("Who", "ReID", "Learned appearance re-identification (needs a GPU-trained model)", None),
    ("Who", "LLM", "Roster-constrained Claude bumper reads (needs an API key to run)", None),
    ("Score", "Fuel", "Per-robot points: scoreboard rises shared among shooters", "2026-12-11"),
    ("Score", "Ball", "Ball scouting: made and missed from ball tracking", "2026-09-10"),
    ("Score", "Values", "Real point values in the season config, measured from official breakdowns", "2026-12-11"),
    ("Predict", "Outcome", "Match outcome model, validated on 18,163 matches", "2026-12-11"),
    ("Predict", "Bonus RP", "Bonus ranking-point odds per alliance", "2026-12-11"),
    ("Predict", "Sim", "Field simulator: motion, blocking and scoring", "2026-10-31"),
    ("Plan", "Profiles", "Team profiles and counters, each with its evidence", "2026-10-12"),
    ("Plan", "Heatmaps", "Scoring and auto heatmaps, effective zones", "2026-10-30"),
    ("Plan", "Plans", "Match plan: autos, teleop and defense", "2026-10-31"),
    ("Plan", "Win", "Best role plan against the opponents' best response", "2026-12-11"),
    ("Plan", "Picks", "Alliance-pick engine", "2026-10-31"),
    ("Plan", "Draft", "Draft copilot: event-win odds for every pick", "2026-12-11"),
    ("Plan", "Adapt", "Autos chosen against opponents' known routines (needs scouted autos)", None),
    ("Ship", "Desktop", "Offline desktop app", "2026-09-27"),
    ("Ship", "Web", "Web app on GitHub Pages", "2026-10-13"),
    ("Ship", "API", "Hosted API with team keys and published runs", "2026-10-13"),
    ("Ship", "Library", "Match library with timestamps and path overlays", "2026-10-31"),
    ("Ship", "AScope", "AdvantageScope export", "2026-10-31"),
    ("Ship", "Site", "Project site with live status pages", "2026-10-13"),
    ("Ship", "Discord", "A Discord home: now a Project Tengen category in 801 Horsepower's server", "2026-09-03"),
    ("Ship", "Exe", "Windows exe verified end to end", None),
    ("Ship", "Hardening", "API rate limiting and a threat-model note", None),
    ("Ship", "Storage", "Team video library on local storage", None),
    ("Ship", "Domain", "Tengen's own domain and website", None),
]


def built(on: str | None = None) -> int:
    """Features built, optionally as of a date (YYYY-MM-DD)."""
    return sum(1 for *_, added in FEATURES if added and (on is None or added <= on))


def project_built(on: str | None = None) -> int:
    """Project items done, optionally as of a date (YYYY-MM-DD)."""
    return sum(1 for *_, added in PROJECT if added and (on is None or added <= on))
