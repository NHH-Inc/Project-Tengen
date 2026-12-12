"""Season-level strategy commands: no analysed video needed, just public match results.

    python -m ingest.strategy backtest --year 2026 [--prior-year 2025] [--tune]
    python -m ingest.strategy predict  --year 2026 --red 254,1678,971 --blue 148,118,2056
    python -m ingest.strategy findawin --year 2026 --us 254,1678,971 --them 148,118,2056 [--side blue] [--objective rp]
    python -m ingest.strategy copilot  --year 2026 --event 2026txhou --us 254 [--ranking 254,1678,...]
    python -m ingest.strategy ratings  --year 2026 [--event 2026txhou] [--top 30]
    python -m ingest.strategy export-web --year 2026     (the model + events for the web app)

The model is trained on every completed match of the season up to `--before` (a match key or a
unix time; default: everything), with last season's ratings as the starting prior.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backtest import backtest, format_report, load_config, run_season
from .matchdata import load_season

SEASON_COMMANDS = ("backtest", "predict", "findawin", "copilot", "ratings", "export-web")


def _teams(text: str | None) -> list[int]:
    return [int(t) for t in (text or "").replace(" ", "").split(",") if t.isdigit()]


def trained(year: int, prior_year: int | None, source: str, before: str | None = None):
    config = load_config()
    prior_z = None
    if prior_year:
        prior_z = run_season(load_season(prior_year, source), config)["model"].z_scores()
    matches = load_season(year, source)
    if before:
        if before.isdigit():
            matches = [m for m in matches if (m.get("time") or 0) < int(before)]
        else:
            cut = next((i for i, m in enumerate(matches) if m["key"] == before), len(matches))
            matches = matches[:cut]
    from .ratings import TeamRatings
    model = TeamRatings(config, prior_z)
    for match in matches:
        model.update(match)
    return model, matches


def event_ranking(matches: list[dict], event: str) -> list[int]:
    """Qualification ranking by average ranking points, then average no-foul score (a close stand-in
    for the official order when the live rankings are not passed in)."""
    rp: dict[int, list[float]] = {}
    for m in matches:
        if m.get("event") != event or m.get("elim"):
            continue
        for side, other in (("red", "blue"), ("blue", "red")):
            comps = m[f"{side}_components"]
            won = m["winner"] == side
            tie = m["winner"] == "tie"
            bonus = sum(v for k, v in comps.items() if k.startswith("rp_"))
            points = (3.0 if won else 1.0 if tie else 0.0) + bonus
            for team in m[side]:
                rp.setdefault(team, []).append(points * 1000 + comps.get("no_foul", m[f"{side}_score"]))
    return sorted(rp, key=lambda t: -sum(rp[t]) / len(rp[t]))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m ingest.strategy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=SEASON_COMMANDS)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--prior-year", type=int)
    parser.add_argument("--source", default="statbotics", choices=["statbotics", "tba"])
    parser.add_argument("--tune", action="store_true", help="backtest: re-tune on the prior season first")
    parser.add_argument("--before", help="train only on matches before this match key / unix time")
    parser.add_argument("--red")
    parser.add_argument("--blue")
    parser.add_argument("--us")
    parser.add_argument("--them")
    parser.add_argument("--side", default="red", choices=["red", "blue"])
    parser.add_argument("--objective", default="win", choices=["win", "rp"])
    parser.add_argument("--event")
    parser.add_argument("--ranking", help="copilot: current ranking, best first (default: estimated)")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    prior = args.prior_year if args.prior_year is not None else args.year - 1

    if args.command == "export-web":
        from .web_export import write
        data = write(args.year, prior)
        print(f"wrote {data['_path']}: {len(data['teams'])} teams, {len(data['events'])} events, "
              f"validated on {data['validation']['ours']['matches']} matches")
        return 0
    if args.command == "backtest":
        report = backtest(args.year, prior_year=prior, source=args.source, do_tune=args.tune)
        report.pop("_model", None)
        print(format_report(report))
        output = report
    else:
        model, matches = trained(args.year, prior, args.source, args.before)
        if args.command == "predict":
            pred = model.predict(_teams(args.red), _teams(args.blue))
            output = {k: v for k, v in pred.items() if k not in ("red", "blue")}
            print(f"red {args.red}  vs  blue {args.blue}")
            print(f"  red win {pred['red_win_prob']:.1%}   predicted {pred['red_score']:.0f} - {pred['blue_score']:.0f}")
            for side in ("red", "blue"):
                odds = "  ".join(f"{k} {v:.0%}" for k, v in pred[f"{side}_rp"].items())
                print(f"  {side} ranking-point odds: {odds}")
        elif args.command == "findawin":
            from .planner import find_a_win
            output = find_a_win(model, _teams(args.us), _teams(args.them), args.side, args.objective)
            print(f"Best plan ({args.objective}): {output['best']['summary']}  -- win {output['best']['win_prob']:.1%}, "
                  f"expected RP {output['best']['expected_rp']:.2f}")
            print(f"  vs all-score: win {output['baseline']['win_prob']:.1%}, RP {output['baseline']['expected_rp']:.2f}")
            for row in output["plans"]:
                print(f"  {row['win_prob']:>6.1%}  RP {row['expected_rp']:.2f}  {row['summary']}"
                      f"   (their best response: {row['their_plan']})")
            if output["desperation"]:
                print(f"  Desperation play: {output['desperation']['summary']} "
                      f"(win {output['desperation']['win_prob']:.1%})")
        elif args.command == "copilot":
            from .copilot import event_odds, recommend_pick, simulate_draft
            ranking = _teams(args.ranking) or event_ranking(matches, args.event)
            us = _teams(args.us)[0]
            output = recommend_pick(model, ranking, us)
            if "error" in output:
                print(output["error"])
                return 1
            print(f"Seed {output['seed']} -- pick candidates by chance to win the event:")
            for row in output["candidates"]:
                print(f"  {row['pick']:>6}  win event {row['win_event']:>6.1%}  finals {row['reach_finals']:>6.1%}"
                      f"  rating {row['rating']:>6}  alliance {row['alliance']}")
            print("\nProjected bracket if everyone picks by rating:")
            for row in event_odds(model, simulate_draft(model, ranking)):
                print(f"  A{row['seed']} {row['teams']}  win {row['win_event']:.1%}")
        else:  # ratings
            table = model.team_table(min_matches=1)
            if args.event:
                at_event = {t for m in matches if m.get("event") == args.event for t in m["red"] + m["blue"]}
                table = [row for row in table if row["team"] in at_event]
            output = table[: args.top]
            for i, row in enumerate(output, 1):
                print(f"  {i:>3}. {row['team']:>6}  {row['total']:>7.1f}  ({row['matches']} matches)")
    if args.json:
        args.json.write_text(json.dumps(output, indent=1, default=str) + "\n", encoding="utf-8")
    return 0
