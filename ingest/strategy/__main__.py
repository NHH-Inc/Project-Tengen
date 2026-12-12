"""Command line for the strategy layer.

    python -m ingest.strategy clock     RUN [RUN ...]   (read the scoreboard clock: needs Tesseract)
    python -m ingest.strategy official  RUN [RUN ...]   (per-robot official results, e.g. climbs: needs TBA_API_KEY)
    python -m ingest.strategy timeline  RUN [RUN ...]
    python -m ingest.strategy features  RUN [RUN ...]
    python -m ingest.strategy profile   RUN [RUN ...] [--team 254] [--json out.json]
    python -m ingest.strategy heatmap   RUN [RUN ...] [--team 254] [--json out.json]
    python -m ingest.strategy advantagescope RUN [RUN ...]   (write a .wpilog per match)
    python -m ingest.strategy matchplan RUN [RUN ...] --us 254,1678,971 --them 148,118,2056
    python -m ingest.strategy picklist  RUN [RUN ...] --us 254 [--available 1678,148,...]
    python -m ingest.strategy sim       RUN [RUN ...]   (replay each auto and score the motion model)
    python -m ingest.strategy evaluate  RUN [RUN ...]

Season-level commands (public match results, no video -- see season_cli.py):

    python -m ingest.strategy backtest  --year 2026          (validate the outcome model on every match)
    python -m ingest.strategy predict   --red 254,1678,971 --blue 148,118,2056
    python -m ingest.strategy findawin  --us 254,1678,971 --them 148,118,2056 [--objective rp]
    python -m ingest.strategy copilot   --event 2026txhou --us 254
    python -m ingest.strategy ratings   [--event 2026txhou]

RUN is an analysed match folder (it contains job.json and tracks.jsonl), or a folder of them such
as data/desktop/runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .clock import fit_clock, read_clock
from .features import match_features
from .profile import build_profile, match_order, next_match_test
from .timeline import SEASONS_DIR, build_timelines, load_geometry, read_json, write_timelines


def discover(paths: list[str]) -> list[Path]:
    runs = []
    for raw in paths:
        path = Path(raw)
        if (path / "tracks.jsonl").exists():
            runs.append(path)
        else:
            runs.extend(sorted(p.parent for p in path.glob("*/tracks.jsonl")))
    return runs


def analyse(run: Path) -> list[dict]:
    timelines = build_timelines(run)
    write_timelines(run, timelines)
    season_number = timelines[0]["season"] if timelines else 2026
    features = match_features(timelines, load_geometry(season_number),
                              read_json(SEASONS_DIR / f"{season_number}.json"))
    (run / "strategy_features.json").write_text(json.dumps(features, indent=1) + "\n", encoding="utf-8")
    return features


def _fmt(value, suffix=""):
    return "-" if value is None else f"{value}{suffix}"


def print_match(run: Path, features: list[dict]) -> None:
    print(f"\n{run.name}")
    print(f"  {'robot':<16}{'all':<6}{'seen':>6}{'xy':>6}{'launch':>7}{'spot':>14}{'volley':>7}{'dwell':>7}{'def':>6}  start")
    for f in features:
        cov = f["coverage"]
        shooting = f.get("shooting") or {}
        spot = (shooting.get("spots") or [None])[0]
        start = f.get("start")
        print(f"  {f['robot_key']:<16}{_fmt(f['alliance']):<6}{cov['observed_s']:>6.0f}{cov['positioned_s']:>6.0f}"
              f"{f['launches']['total']:>7}"
              f"{(f'({spot['ax']:.0f},{spot['ay']:.0f})x{spot['launches']}' if spot else '-'):>14}"
              f"{_fmt(shooting.get('median_volley_interval_s')):>7}{_fmt(shooting.get('median_dwell_s')):>7}"
              f"{_fmt((f.get('defense') or {}).get('near_opponent_s')):>6}  "
              f"{(start['lane'] + ' ' + str(start['zone'])) if start else '-'}")


def print_profile(profile: dict) -> None:
    print(f"\nTeam {profile['team']}  --  {profile['n_matches']} matches "
          f"({profile['n_with_positions']} with field positions)")
    tendencies = profile.get("tendencies")
    if not tendencies:
        print("  No field positions in any match: tendencies unavailable.")
        return
    t = tendencies
    print(f"  Start lane: {_fmt(t['start']['lane'])} ({t['start']['lane_matches']}/{t['start']['known']})")
    routines = t["auto"]["routines"]
    if routines:
        print(f"  Auto routines: " + ", ".join(f"#{i} x{r['matches']}" for i, r in enumerate(routines)))
    for spot in t["shooting"]["spots"]:
        print(f"  Shooting spot ({spot['ax']}, {spot['ay']}) ft: {spot['launches']} launches in {spot['matches']} matches")
    s = t["shooting"]
    print(f"  Volley interval {_fmt(s['median_volley_interval_s'], ' s')}, dwell {_fmt(s['median_dwell_s'], ' s')}, "
          f"on the move {_fmt(s['on_the_move_share'])}, range {_fmt(s['median_distance_to_hub_ft'], ' ft')}")
    print(f"  Defense in {t['defense']['matches_played']} of {t['defense']['of']} matches")
    for counter in profile["counters"]:
        print(f"  COUNTER: {counter['advice']}\n           ({counter['evidence']})")
    if not profile["counters"]:
        print("  No counters yet (needs 3+ matches with positions and a clear tendency).")


def _season_of(by_team: dict[int, list[dict]]) -> int:
    """The season year from any match id (e.g. 2026casf_qm42 -> 2026); 2026 if none is readable."""
    for matches in by_team.values():
        for f in matches:
            mid = f.get("match_id") or ""
            if len(mid) >= 4 and mid[:4].isdigit():
                return int(mid[:4])
    return 2026


def print_heatmap(team_map: dict) -> None:
    print(f"\nTeam {team_map['team']}  --  scoring map over {team_map['n_matches']} matches "
          f"({team_map['n_practice']} practice)")
    spot = team_map.get("hot_spot")
    where = f"({spot['x']}, {spot['y']}) ft" if spot else "-"
    print(f"  Hot spot: {where}  "
          f"(recency half-life {team_map['recency_half_life_matches']:.0f} matches)")
    effective = team_map["effective_zones"]
    if effective:
        print("  Effective zones (where they score):")
        for r in effective:
            print(f"    {r['zone']} / {r['lane']} lane: {r['launches']} launches in "
                  f"{r['matches']} matches ({r['share'] * 100:.0f}% of scoring)")
    else:
        print("  No effective zone yet (needs scoring in 2+ matches).")
    top = team_map["heatmap"][:5]
    if top:
        print("  Hottest cells:")
        for c in top:
            print(f"    ({c['x']:>4}, {c['y']:>4}) ft  intensity {c['intensity']:.2f}  "
                  f"{c['launches']} launches / {c['matches']} matches")
    auto = team_map.get("auto_map")
    if auto:
        cell = auto.get("busiest_cell")
        print(f"  Auto map over {auto['n_matches']} official matches "
              f"({auto['n_excluded_practice']} practice excluded):")
        if cell and auto["heatmap"]:
            print("    Busiest auto cells:")
            for c in auto["heatmap"][:5]:
                print(f"      ({c['x']:>4}, {c['y']:>4}) ft  intensity {c['intensity']:.2f}  "
                      f"{c['samples']} samples / {c['matches']} matches")
        else:
            print("    No auto paths yet (needs an official match with field positions in auto).")


def _parse_teams(raw: str | None) -> list[int]:
    """Parse '254,1678 971' -> [254, 1678, 971]; drops anything that is not a team number."""
    if not raw:
        return []
    out = []
    for token in raw.replace(",", " ").split():
        try:
            out.append(int(token))
        except ValueError:
            continue
    return out


def print_matchplan(plan: dict) -> None:
    us = " ".join(str(t) for t in plan["alliance"])
    them = " ".join(str(t) for t in plan["opponents"])
    print(f"\nMatch plan  --  us [{us}]  vs  them [{them}]")
    if plan["missing"]:
        print(f"  (no profile yet for: {', '.join(str(t) for t in plan['missing'])})")
    if not plan["advice"]:
        print("  Not enough data for a call yet. Analyse more of these teams' matches.")
    for item in plan["advice"]:
        print(f"  * {item['advice']}\n      ({item['evidence']})")


def print_picklist(our_teams: list[int], ranked: list[dict]) -> None:
    us = " ".join(str(t) for t in our_teams)
    print(f"\nPick list for [{us}]  --  best partner first (power = shots/match, minus conflict)")
    if not ranked:
        print("  No ranked partners yet. Analyse more teams, or widen --available.")
        return
    print(f"  {'rank':<5}{'team':<8}{'score':>8}{'power':>8}{'conflict':>10}")
    for i, entry in enumerate(ranked, 1):
        print(f"  {i:<5}{str(entry['team']):<8}{entry['score']:>8.1f}{entry['power']:>8.1f}"
              f"{entry['conflict']:>10.2f}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    from .season_cli import SEASON_COMMANDS
    if argv and argv[0] in SEASON_COMMANDS:
        from .season_cli import main as season_main
        return season_main(argv)
    parser = argparse.ArgumentParser(prog="python -m ingest.strategy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command",
                        choices=["clock", "official", "timeline", "features", "profile", "heatmap",
                                 "advantagescope", "matchplan", "picklist", "sim", "evaluate"])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--team", type=int)
    parser.add_argument("--us", help="matchplan/picklist: our teams, e.g. --us 254,1678,971")
    parser.add_argument("--them", help="matchplan: the opponent alliance's teams")
    parser.add_argument("--available", help="picklist: the pick pool; default is every team seen")
    parser.add_argument("--json", type=Path, help="also write the result here as JSON")
    args = parser.parse_args(argv)

    runs = discover(args.runs)
    if not runs:
        print("No analysed matches found (looked for tracks.jsonl).", file=sys.stderr)
        return 1

    if args.command == "clock":
        for run in runs:
            job = read_json(run / "job.json") if (run / "job.json").exists() else {}
            video = next((p for p in (run / "segment.mp4", Path(job.get("local_path") or ""))
                          if str(p) not in ("", ".") and p.is_file()), None)
            if video is None:
                print(f"{run.name}: video not found")
                continue
            season = read_json(SEASONS_DIR / f"{int(job.get('season') or 2026)}.json")
            readings = read_clock(video)
            clock = fit_clock(readings, season)
            (run / "match_clock.json").write_text(json.dumps(
                {**clock.as_dict(), "readings": readings}, indent=1) + "\n", encoding="utf-8")
            print(f"{run.name}: auto starts {clock.auto_start_t} s ({clock.auto_seconds:.0f} s), "
                  f"teleop starts {clock.teleop_start_t} s ({clock.teleop_seconds:.0f} s); "
                  f"{clock.support['auto']}+{clock.support['teleop']} of "
                  f"{clock.support['readings']} readings agree"
                  + "".join(f"\n  note: {n}" for n in clock.notes))
        return 0

    if args.command == "official":
        try:
            from .. import settings  # noqa: F401  -- loads ingest/.env (TBA_API_KEY) when dotenv is installed
        except ImportError:
            pass
        from ..tba import TBAClient
        client = TBAClient()
        if not client.enabled:
            print("TBA_API_KEY is not set.", file=sys.stderr)
            return 1
        for run in runs:
            job = read_json(run / "job.json") if (run / "job.json").exists() else {}
            season = read_json(SEASONS_DIR / f"{int(job.get('season') or 2026)}.json")
            fields = season.get("official_robot_fields") or {}
            results = client.robot_results(job.get("match_id") or "", fields) if fields else None
            if not results:
                print(f"{run.name}: no official per-robot results ({job.get('match_id') or 'no match id'})")
                continue
            (run / "official.json").write_text(json.dumps({str(k): v for k, v in results.items()},
                                                          indent=1) + "\n", encoding="utf-8")
            print(f"{run.name}: " + ", ".join(f"{team} {r.get('endgame_climb')}" for team, r in results.items()))
        return 0

    if args.command == "timeline":
        for run in runs:
            timelines = build_timelines(run)
            write_timelines(run, timelines)
            positioned = sum(1 for t in timelines if t["coverage"]["positioned_s"] > 0)
            print(f"{run.name}: {len(timelines)} robots, {positioned} with field positions")
        return 0

    if args.command == "advantagescope":
        from .advantagescope import match_to_wpilog
        for run in runs:
            timelines = build_timelines(run)
            match_id = timelines[0].get("match_id") if timelines else None
            out = run / f"{match_id or run.name}.wpilog"
            out.write_bytes(match_to_wpilog(timelines, match_id=match_id))
            positioned = sum(1 for t in timelines if t["coverage"]["positioned_s"] > 0)
            print(f"{run.name}: wrote {out.name} ({len(timelines)} robots, {positioned} positioned). "
                  f"Open in AdvantageScope and drop each /Tengen/... field on the 2D Field as a Robot.")
        return 0

    if args.command == "sim":
        from ..sim.validate import validate_auto
        for run in runs:
            print(f"\n{run.name}")
            reported = False
            for timeline in build_timelines(run):
                report = validate_auto(timeline)
                if report is None:
                    continue
                reported = True
                err = report["error"]
                who = report["team"] or report["robot_key"]
                print(f"  {str(who):<10} auto {report['actual_duration_s']:>4.1f}s, "
                      f"{report['n_waypoints']} waypoints  --  sim vs actual: "
                      f"mean {_fmt(err['mean_ft'])} ft, max {_fmt(err['max_ft'])} ft")
            if not reported:
                print("  No robot had enough positioned auto to simulate.")
        return 0

    per_match = [(run, analyse(run)) for run in runs]
    if args.command == "features":
        for run, features in per_match:
            print_match(run, features)
        output = [f for _, features in per_match for f in features]
    else:
        by_team: dict[int, list[dict]] = {}
        for _, features in per_match:
            for f in features:
                if f.get("team"):
                    by_team.setdefault(f["team"], []).append(f)
        if args.team:
            by_team = {args.team: by_team.get(args.team, [])}
        geometry = load_geometry(_season_of(by_team))
        if args.command == "profile":
            output = [build_profile(matches, geometry) for matches in by_team.values() if matches]
            for profile in output:
                print_profile(profile)
            if not output:
                print("No robot has a team number yet. Assign teams in review first.")
        elif args.command == "heatmap":
            from .heatmap import auto_map, scoring_map
            output = [{"team": matches[0].get("team"), **scoring_map(matches, geometry),
                       "auto_map": auto_map(matches, geometry)}
                      for matches in by_team.values() if matches]
            for team_map in output:
                print_heatmap(team_map)
            if not output:
                print("No robot has a team number yet. Assign teams in review first.")
        elif args.command == "matchplan":
            from .engine import build_matchplan
            us, them = _parse_teams(args.us), _parse_teams(args.them)
            if not us or not them:
                print("matchplan needs both alliances, e.g. --us 254,1678,971 --them 148,118,2056",
                      file=sys.stderr)
                return 1
            profiles = {team: build_profile(matches, geometry)
                        for team, matches in by_team.items() if matches}
            output = build_matchplan(us, them, profiles)
            print_matchplan(output)
        elif args.command == "picklist":
            from .picklist import rank_partners
            us = _parse_teams(args.us)
            if not us:
                print("picklist needs our team(s), e.g. --us 254", file=sys.stderr)
                return 1
            profiles = {team: build_profile(matches, geometry)
                        for team, matches in by_team.items() if matches}
            available = _parse_teams(args.available) or list(profiles)
            output = rank_partners(us, available, profiles)
            print_picklist(us, output)
        else:
            output = next_match_test(by_team)
            print(json.dumps(output, indent=2))
    if args.json:
        args.json.write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
