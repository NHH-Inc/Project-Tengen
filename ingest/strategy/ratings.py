"""Season-agnostic team ratings, match predictions and ranking-point odds.

This is the outcome model under every strategy feature: how many points each team adds to an
alliance, how likely an alliance is to win, and how likely it is to earn each ranking point. It is
learned from match *results* only, so it works for every team at every event from day one, and it is
the thing we validate against reality (backtest.py) -- the claim nobody else in this space publishes.

The model, deliberately simple and auditable:

  * Every team has one additive rating per **component** -- any numeric field of the season's
    result (no-foul points, auto points, fuel counted, tower points, each ranking-point flag...).
    An alliance's predicted component is the sum of its three teams' ratings.
  * After each match the alliance's error is split evenly over its three teams, scaled by a
    learning rate that starts high (a team's first matches tell us a lot) and settles lower.
    Playoff matches update less: alliances play to their partners there, not their own ceiling.
  * A team we have never seen starts at the season's running average, nudged by how it ranked last
    season (a z-score), if we have that.
  * Win probability is the normal CDF of the predicted no-foul margin over a spread learned online.
  * Each ranking-point flag gets its own online logistic model over the predicted components, so
    the threshold ("100 fuel", "50 tower points", whatever next year's is) is learned, not coded.

Nothing names a game: components are discovered from the first result seen. Next season works the
day its first event is played.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

TOTAL_CANDIDATES = ("no_foul", "score")


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def is_rp_flag(name: str) -> bool:
    return name.startswith("rp_") or name.endswith("_rp")


@dataclass
class RatingConfig:
    k_start: float = 0.45        #: learning rate for a team's first match
    k_end: float = 0.18          #: learning rate once settled
    k_matches: int = 10          #: matches over which the rate anneals from start to end
    elim_weight: float = 0.33    #: playoff matches count this much
    carry: float = 0.55          #: weight on last season's z-score for a new team's starting rating
    mean_alpha: float = 0.004    #: EMA rate of the season's average alliance output (scores drift up)
    sigma_ratio: float = 0.42    #: margin spread / average alliance score, before any data
    sigma_alpha: float = 0.004   #: EMA rate of the margin spread
    rp_lr: float = 0.04          #: online logistic learning rate for ranking-point flags
    spread_every: int = 250      #: recompute the per-component rating spread every N matches
    rp_flags: tuple[str, ...] | None = None  #: which components are ranking points (None = auto)


@dataclass
class _Logistic:
    weights: dict[str, float] = field(default_factory=dict)
    bias: float = 0.0

    def prob(self, features: dict[str, float]) -> float:
        z = self.bias + sum(self.weights.get(k, 0.0) * v for k, v in features.items())
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def update(self, features: dict[str, float], outcome: float, lr: float) -> None:
        error = outcome - self.prob(features)
        self.bias += lr * error
        for k, v in features.items():
            self.weights[k] = self.weights.get(k, 0.0) + lr * error * v


class TeamRatings:
    """Online ratings over a stream of normalised matches (see matchdata.py)."""

    def __init__(self, config: RatingConfig | None = None, prior_z: dict[int, float] | None = None):
        self.config = config or RatingConfig()
        self.prior_z = prior_z or {}
        self.ratings: dict[int, dict[str, float]] = {}
        self.played: dict[int, int] = {}
        self.components: list[str] = []
        self.total = "no_foul"
        self.mean: dict[str, float] = {}       # EMA of an alliance's output per component
        self.spread: dict[str, float] = {}     # sd of settled team ratings per component
        self.sigma_sq_ratio = self.config.sigma_ratio ** 2
        self.foul_mean = 0.0
        self.rp_models: dict[str, _Logistic] = {}
        self.n_matches = 0

    # ------------------------------------------------------------------ setup
    def _discover(self, match: dict) -> None:
        names = sorted(set(match["red_components"]) | set(match["blue_components"]))
        self.components = [n for n in names if n not in ("score", "tiebreaker_points")]
        self.total = next((c for c in TOTAL_CANDIDATES if c in names), "score")
        if self.total == "score" and "score" not in self.components:
            self.components.append("score")
        flags = self.config.rp_flags
        self.rp_flags = list(flags) if flags is not None else [c for c in self.components
                                                               if c.startswith("rp_")] or \
            [c for c in self.components if c.endswith("_rp")]
        for side in ("red", "blue"):
            for name in self.components:
                self.mean.setdefault(name, self._alliance_value(match, side, name))
        for flag in self.rp_flags:
            self.rp_models[flag] = _Logistic()

    @staticmethod
    def _alliance_value(match: dict, side: str, name: str) -> float:
        comps = match[f"{side}_components"]
        if name in comps:
            return comps[name]
        if name == "score":
            return match[f"{side}_score"]
        return 0.0

    def _new_team(self, team: int) -> dict[str, float]:
        z = self.prior_z.get(team, 0.0) * self.config.carry
        rating = {}
        for name in self.components:
            base = self.mean.get(name, 0.0) / 3.0
            spread = self.spread.get(name, 0.5 * abs(base))
            rating[name] = base + z * spread
        return rating

    def rating(self, team: int) -> dict[str, float]:
        if team not in self.ratings:
            self.ratings[team] = self._new_team(team)
            self.played[team] = 0
        return self.ratings[team]

    def _recompute_spread(self) -> None:
        settled = [t for t, n in self.played.items() if n >= self.config.k_matches]
        if len(settled) < 30:
            return
        for name in self.components:
            values = [self.ratings[t][name] for t in settled]
            mu = sum(values) / len(values)
            self.spread[name] = math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))

    # ------------------------------------------------------------------ prediction
    def alliance(self, teams: list[int], adjustments: dict[int, dict[str, float]] | None = None) -> dict[str, float]:
        """Predicted output of an alliance, per component. `adjustments` lets a caller (vision,
        defense plans) add or subtract from a team's contribution without touching its rating."""
        out = {name: 0.0 for name in self.components}
        for team in teams:
            rating = self.rating(team)
            extra = (adjustments or {}).get(team, {})
            for name in self.components:
                out[name] += rating.get(name, 0.0) + extra.get(name, 0.0)
        return out

    def margin_sigma(self) -> float:
        scale = max(self.mean.get(self.total, 1.0), 1.0)
        return max(1.0, math.sqrt(self.sigma_sq_ratio) * scale)

    def _rp_features(self, predicted: dict[str, float]) -> dict[str, float]:
        return {name: predicted[name] / max(abs(self.mean.get(name, 1.0)), 1.0) for name in self.components}

    def predict(self, red: list[int], blue: list[int],
                adjustments: dict[int, dict[str, float]] | None = None) -> dict:
        if not self.components:
            return {"red_win_prob": 0.5, "red_score": 0.0, "blue_score": 0.0, "margin": 0.0,
                    "sigma": 1.0, "red_rp": {}, "blue_rp": {}, "red": {}, "blue": {}}
        r = self.alliance(red, adjustments)
        b = self.alliance(blue, adjustments)
        margin = r[self.total] - b[self.total]
        sigma = self.margin_sigma()
        result = {
            "red_win_prob": norm_cdf(margin / sigma),
            "red_score": r[self.total] + self.foul_mean,
            "blue_score": b[self.total] + self.foul_mean,
            "margin": margin,
            "sigma": sigma,
            "red": r,
            "blue": b,
            "red_rp": {f: self.rp_models[f].prob(self._rp_features(r)) for f in self.rp_flags},
            "blue_rp": {f: self.rp_models[f].prob(self._rp_features(b)) for f in self.rp_flags},
        }
        return result

    # ------------------------------------------------------------------ learning
    def _k(self, team: int) -> float:
        c = self.config
        n = self.played.get(team, 0)
        if n >= c.k_matches:
            return c.k_end
        return c.k_start + (c.k_end - c.k_start) * (n / c.k_matches)

    def update(self, match: dict, prediction: dict | None = None) -> dict:
        """Learn from one completed match. Returns the pre-match prediction it was scored on."""
        if not self.components:
            self._discover(match)
        pred = prediction or self.predict(match["red"], match["blue"])
        weight = self.config.elim_weight if match.get("elim") else 1.0
        c = self.config

        # Margin spread and fouls, learned from qualification-like evidence.
        actual_margin = (self._alliance_value(match, "red", self.total)
                         - self._alliance_value(match, "blue", self.total))
        scale = max(self.mean.get(self.total, 1.0), 1.0)
        err_ratio = ((actual_margin - pred["margin"]) / scale) ** 2
        self.sigma_sq_ratio += c.sigma_alpha * (err_ratio - self.sigma_sq_ratio)

        elim = bool(match.get("elim"))
        for side in ("red", "blue"):
            predicted = pred[side] if pred.get(side) else self.alliance(match[side])
            feats = self._rp_features(predicted)
            # Playoffs award no ranking points, so their flags are always 0 whatever the alliance
            # did; learning from them would teach "strong alliances never earn bonus RP".
            if not elim:
                for flag in self.rp_flags:
                    outcome = 1.0 if self._alliance_value(match, side, flag) >= 0.5 else 0.0
                    self.rp_models[flag].update(feats, outcome, c.rp_lr)
            fouls = match[f"{side}_score"] - self._alliance_value(match, side, self.total)
            self.foul_mean += c.mean_alpha * (fouls - self.foul_mean)
            teams = match[side]
            for name in self.components:
                if elim and is_rp_flag(name):
                    continue  # same reason: a playoff 0 says nothing about the alliance
                actual = self._alliance_value(match, side, name)
                error = actual - predicted.get(name, 0.0)
                self.mean[name] += c.mean_alpha * (actual - self.mean[name])
                for team in teams:
                    self.rating(team)[name] += weight * self._k(team) * error / max(len(teams), 1)
        for team in match["red"] + match["blue"]:
            self.played[team] = self.played.get(team, 0) + 1
        self.n_matches += 1
        if self.n_matches % c.spread_every == 0:
            self._recompute_spread()
        return pred

    # ------------------------------------------------------------------ export
    def team_table(self, min_matches: int = 1) -> list[dict]:
        """Every rated team, best first, with its per-component contributions."""
        rows = []
        for team, rating in self.ratings.items():
            n = self.played.get(team, 0)
            if n < min_matches:
                continue
            rows.append({"team": team, "matches": n, "total": round(rating.get(self.total, 0.0), 2),
                         "components": {k: round(v, 3) for k, v in rating.items()}})
        rows.sort(key=lambda row: -row["total"])
        return rows

    def z_scores(self, min_matches: int = 6) -> dict[int, float]:
        """Each settled team's z-score on the total component -- next season's prior."""
        settled = {t: r[self.total] for t, r in self.ratings.items() if self.played.get(t, 0) >= min_matches}
        if len(settled) < 2:
            return {}
        mu = sum(settled.values()) / len(settled)
        sd = math.sqrt(sum((v - mu) ** 2 for v in settled.values()) / len(settled)) or 1.0
        return {t: (v - mu) / sd for t, v in settled.items()}

    def snapshot(self) -> dict:
        """A JSON-able copy for the web app (which runs predictions client-side)."""
        return {
            "total": self.total,
            "components": self.components,
            "rp_flags": self.rp_flags,
            "sigma": round(self.margin_sigma(), 3),
            "foul_mean": round(self.foul_mean, 3),
            "mean": {k: round(v, 3) for k, v in self.mean.items()},
            "rp_models": {f: {"bias": round(m.bias, 5), "weights": {k: round(w, 5) for k, w in m.weights.items()}}
                          for f, m in self.rp_models.items()},
            "teams": {str(t): {"n": self.played.get(t, 0), **{k: round(v, 3) for k, v in r.items()}}
                      for t, r in self.ratings.items()},
        }
