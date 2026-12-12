"""Validate the outcome model against what actually happened -- every official match of a season.

Each match is predicted using only the matches played before it, then the model learns from it.
That is exactly the information a strategist would have had, so the numbers below are honest
forecasting accuracy, not fit. Statbotics' own pre-match prediction for the same matches is scored
the same way, so "better" or "worse" is measured on identical ground.

Methodology rule: hyper-parameters are tuned on the *previous* season and frozen before the
reported season is scored, so nothing about the reported numbers was fitted to them.

    python -m ingest.strategy backtest --year 2026 [--prior-year 2025] [--tune]
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

from .matchdata import ROOT, load_season
from .ratings import RatingConfig, TeamRatings

REPORTS = ROOT / "data" / "reports"


def _outcome(match: dict) -> float:
    if match["winner"] == "red":
        return 1.0
    if match["winner"] == "blue":
        return 0.0
    return 0.5


class Scorer:
    """Accumulates forecasting metrics for one predictor."""

    def __init__(self, bins: int = 10):
        self.n = self.correct = self.decided = 0
        self.brier = self.logloss = self.sq_err = self.abs_err = 0.0
        self.n_scores = 0
        self.bins = [[0, 0.0, 0.0] for _ in range(bins)]  # count, sum p, sum outcome
        self.rp = {}  # flag -> [n, brier, correct]

    def add(self, prob: float, outcome: float, red_pred=None, blue_pred=None,
            red_actual=None, blue_actual=None) -> None:
        p = min(max(prob, 1e-6), 1 - 1e-6)
        self.n += 1
        self.brier += (p - outcome) ** 2
        self.logloss += -(outcome * math.log(p) + (1 - outcome) * math.log(1 - p))
        if outcome != 0.5:
            self.decided += 1
            self.correct += int((p >= 0.5) == (outcome == 1.0))
        bucket = self.bins[min(int(p * len(self.bins)), len(self.bins) - 1)]
        bucket[0] += 1
        bucket[1] += p
        bucket[2] += outcome
        if red_pred is not None and red_actual is not None:
            for pred, actual in ((red_pred, red_actual), (blue_pred, blue_actual)):
                self.sq_err += (pred - actual) ** 2
                self.abs_err += abs(pred - actual)
                self.n_scores += 1

    def add_rp(self, flag: str, prob: float, outcome: float) -> None:
        row = self.rp.setdefault(flag, [0, 0.0, 0])
        row[0] += 1
        row[1] += (prob - outcome) ** 2
        row[2] += int((prob >= 0.5) == (outcome >= 0.5))

    def summary(self) -> dict:
        if not self.n:
            return {"matches": 0}
        return {
            "matches": self.n,
            "accuracy": round(self.correct / max(self.decided, 1), 4),
            "brier": round(self.brier / self.n, 4),
            "log_loss": round(self.logloss / self.n, 4),
            "score_rmse": round(math.sqrt(self.sq_err / self.n_scores), 2) if self.n_scores else None,
            "score_mae": round(self.abs_err / self.n_scores, 2) if self.n_scores else None,
            "calibration": [
                {"bin": f"{i / len(self.bins):.1f}-{(i + 1) / len(self.bins):.1f}", "n": c,
                 "predicted": round(sp / c, 3), "actual": round(so / c, 3)}
                for i, (c, sp, so) in enumerate(self.bins) if c
            ],
            "ranking_points": {f: {"n": n, "brier": round(b / n, 4), "accuracy": round(k / n, 4)}
                               for f, (n, b, k) in sorted(self.rp.items()) if n},
        }


def run_season(matches: list[dict], config: RatingConfig | None = None,
               prior_z: dict[int, float] | None = None, warmup: int = 0) -> dict:
    """Stream a season through the model. Returns metrics for us and for the baseline, scored on
    the same matches (those where the baseline has a prediction), plus the trained model."""
    model = TeamRatings(config, prior_z)
    ours_all, ours, base = Scorer(), Scorer(), Scorer()
    by_level: dict[str, Scorer] = {"quals": Scorer(), "playoffs": Scorer()}
    by_week: dict[str, Scorer] = {}
    for index, match in enumerate(matches):
        pred = model.predict(match["red"], match["blue"]) if model.components else None
        if pred is not None and index >= warmup:
            outcome = _outcome(match)
            args = (pred["red_win_prob"], outcome, pred["red_score"], pred["blue_score"],
                    match["red_score"], match["blue_score"])
            ours_all.add(*args)
            by_level["playoffs" if match.get("elim") else "quals"].add(*args)
            by_week.setdefault(str(match.get("week")), Scorer()).add(*args)
            baseline = match.get("baseline") or {}
            if baseline.get("red_win_prob") is not None:
                ours.add(*args)
                base.add(baseline["red_win_prob"], outcome, baseline.get("red_score"),
                         baseline.get("blue_score"), match["red_score"], match["blue_score"])
                for i, flag in enumerate(model.rp_flags if not match.get("elim") else [], start=1):
                    for side in ("red", "blue"):
                        actual = match[f"{side}_components"].get(flag)
                        theirs = baseline.get(f"{side}_rp_{i}")
                        if actual is None or theirs is None:
                            continue
                        ours.add_rp(flag, pred[f"{side}_rp"][flag], actual)
                        base.add_rp(flag, theirs, actual)
        model.update(match, pred)
    return {
        "model": model,
        "ours_all": ours_all.summary(),
        "ours": ours.summary(),
        "baseline": base.summary(),
        "by_level": {k: v.summary() for k, v in by_level.items()},
        "by_week": {k: v.summary() for k, v in sorted(by_week.items())},
    }


def tune(matches: list[dict], prior_z: dict[int, float] | None = None) -> tuple[RatingConfig, list[dict]]:
    """Coordinate search on Brier score. Run it on a season you are NOT going to report."""
    best = RatingConfig()
    best_brier = run_season(matches, best, prior_z)["ours_all"]["brier"]
    trials = [{"config": asdict(best), "brier": best_brier}]
    grid = {
        "k_start": (0.3, 0.45, 0.6, 0.75),
        "k_end": (0.1, 0.14, 0.18, 0.24, 0.3),
        "k_matches": (6, 10, 16),
        "elim_weight": (0.0, 0.33, 0.66, 1.0),
        "carry": (0.3, 0.55, 0.8),
        "mean_alpha": (0.002, 0.004, 0.008),
    }
    for _ in range(2):
        for name, values in grid.items():
            for value in values:
                trial = replace(best, **{name: value})
                brier = run_season(matches, trial, prior_z)["ours_all"]["brier"]
                trials.append({"config": asdict(trial), "brier": brier})
                if brier < best_brier - 1e-5:
                    best, best_brier = trial, brier
    return best, trials


def config_path() -> Path:
    return ROOT / "contracts" / "strategy" / "predictor.json"


def load_config() -> RatingConfig:
    path = config_path()
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        fields = RatingConfig.__dataclass_fields__
        return RatingConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                               for k, v in (data.get("config") or {}).items() if k in fields})
    return RatingConfig()


def backtest(year: int, prior_year: int | None = None, source: str = "statbotics",
             do_tune: bool = False, write: bool = True) -> dict:
    prior_z = None
    config = load_config()
    if prior_year:
        prior_matches = load_season(prior_year, source)
        if do_tune:
            config, _ = tune(prior_matches)
            config_path().write_text(json.dumps({
                "tuned_on": prior_year,
                "note": "Hyper-parameters tuned on the prior season only; frozen before scoring the reported one.",
                "config": asdict(config)}, indent=2) + "\n", encoding="utf-8")
        prior_z = run_season(prior_matches, config)["model"].z_scores()
    matches = load_season(year, source)
    result = run_season(matches, config, prior_z)
    model = result.pop("model")
    report = {"year": year, "source": source, "prior_year": prior_year, "config": asdict(config), **result,
              "teams_rated": len(model.ratings)}
    if write:
        REPORTS.mkdir(parents=True, exist_ok=True)
        (REPORTS / f"predictor-{year}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    report["_model"] = model
    return report


def format_report(report: dict) -> str:
    ours, base = report["ours"], report["baseline"]
    lines = [f"Outcome model backtest -- {report['year']} ({report['source']}), "
             f"prior season {report['prior_year'] or 'none'}",
             f"  all matches predicted: {report['ours_all']['matches']}  "
             f"accuracy {report['ours_all']['accuracy']:.1%}  brier {report['ours_all']['brier']}",
             "",
             f"  head-to-head on {ours['matches']} matches Statbotics also predicted:",
             f"  {'':14}{'accuracy':>10}{'brier':>9}{'logloss':>9}{'score RMSE':>12}",
             f"  {'Tengen':14}{ours['accuracy']:>10.1%}{ours['brier']:>9}{ours['log_loss']:>9}{ours['score_rmse']:>12}",
             f"  {'Statbotics':14}{base['accuracy']:>10.1%}{base['brier']:>9}{base['log_loss']:>9}{base['score_rmse']:>12}"]
    for flag, row in ours.get("ranking_points", {}).items():
        b = base.get("ranking_points", {}).get(flag, {})
        lines.append(f"  RP {flag:<18} Tengen brier {row['brier']} acc {row['accuracy']:.1%}   "
                     f"Statbotics brier {b.get('brier')} acc {b.get('accuracy', 0):.1%}")
    return "\n".join(lines)
