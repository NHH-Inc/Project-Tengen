"""Bumper reading as a multiple-choice question: which of *these six teams* is this robot?

Open-vocabulary OCR on a 12-pixel bumper is hopeless; choosing among the six teams the scoreboard
already named is not. Two readers answer the same question:

  * `LocalReader` -- Tesseract digits scored against the roster (ingest/team_id.py). Free, fast,
    weak per frame; relies on many reads voting.
  * `ClaudeRosterReader` -- a vision model asked to pick from the roster or say "unreadable",
    with the answer constrained by a JSON schema so it *cannot* name a team outside the match.
    Strong per read, costs money per call, so it is only asked about what the free path left
    unsure (`escalate_unsure`): typically a handful of crops per match, not thousands.

Both produce the same thing hindsight already consumes -- timed reads `(t, alliance, [digits])` --
so a confident model answer simply becomes strong votes in the same windowed election, and the
one-robot-per-team rule still applies to it. Nothing here is trusted on its own.

Credentials: the Anthropic SDK resolves them itself (ANTHROPIC_API_KEY, or an `ant auth login`
profile). Without the SDK or credentials the escalation step is skipped, never fatal.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

DEFAULT_MODEL = "claude-opus-5-5"
#: An answer at or above this confidence counts as two votes -- enough to anchor a window alone.
STRONG = 0.8
#: Below this the answer is ignored entirely.
MIN_CONFIDENCE = 0.6


class LocalReader:
    """Tesseract digits; the reads still have to be matched to the roster by the caller."""

    def __call__(self, patch) -> tuple[str | None, list[str]]:
        from ..team_id import read_bumper
        return read_bumper(patch)


def _schema(roster: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "alliance": {"type": "string", "enum": ["red", "blue", "unknown"]},
            "team": {"type": "string", "enum": [*roster, "unreadable"]},
            "confidence": {"type": "number"},
        },
        "required": ["alliance", "team", "confidence"],
        "additionalProperties": False,
    }


PROMPT = ("This is a crop of one FRC robot from a match broadcast. Which team is it? It is one of "
          "these teams in this match: {options}. Use the number printed on the bumper and the "
          "bumper colour. If the number is not legible enough to be sure, answer \"unreadable\" -- "
          "a wrong team is far worse than no answer. Give your confidence from 0 to 1.")


class ClaudeRosterReader:
    """Roster-constrained bumper reading with Claude. `read(png_bytes, roster) -> dict`."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low", client=None,
                 cache_path: Path | None = None, max_calls: int | None = None):
        self.model = model
        self.effort = effort
        self._client = client
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path and cache_path.is_file():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.max_calls = max_calls
        self.calls = 0

    @property
    def client(self):
        if self._client is None:
            import anthropic  # optional dependency: pip install anthropic
            self._client = anthropic.Anthropic()
        return self._client

    @staticmethod
    def available() -> bool:
        try:
            import anthropic  # noqa: F401
            return True
        except ImportError:
            return False

    def _key(self, png: bytes, roster: list[str]) -> str:
        return hashlib.sha1(png + ",".join(roster).encode() + self.model.encode()).hexdigest()

    def read(self, png: bytes, roster: list[str]) -> dict:
        import base64
        roster = sorted({str(t) for t in roster}, key=int)
        key = self._key(png, roster)
        if key in self.cache:
            return self.cache[key]
        if self.max_calls is not None and self.calls >= self.max_calls:
            return {"alliance": None, "team": None, "confidence": 0.0, "skipped": "budget"}
        self.calls += 1
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=2048,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": _schema(roster)}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.standard_b64encode(png).decode()}},
                {"type": "text", "text": PROMPT.format(options=", ".join(roster))},
            ]}],
        )
        if response.stop_reason == "refusal":
            answer = {"alliance": None, "team": None, "confidence": 0.0, "refused": True}
        else:
            text = "".join(block.text for block in response.content if block.type == "text")
            raw = json.loads(text)
            team = raw.get("team")
            answer = {
                "alliance": raw.get("alliance") if raw.get("alliance") in ("red", "blue") else None,
                "team": None if team in (None, "unreadable") or team not in roster else team,
                "confidence": max(0.0, min(1.0, float(raw.get("confidence", 0.0)))),
            }
        self.cache[key] = answer
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")
        return answer


def answer_to_reads(t: float, answer: dict) -> list[tuple[float, str | None, list[str]]]:
    """A model answer as timed reads for hindsight: strong answers vote twice, weak ones not at all."""
    team = answer.get("team")
    confidence = float(answer.get("confidence") or 0.0)
    if not team or confidence < MIN_CONFIDENCE:
        return [(t, answer.get("alliance"), [])] if answer.get("alliance") else []
    votes = 2 if confidence >= STRONG else 1
    return [(t, answer.get("alliance"), [str(team)]) for _ in range(votes)]


def escalate_unsure(windows, crop: Callable[[object], bytes | None], reader, roster: dict[str, list[int]],
                    max_calls: int = 40) -> dict[int, list[tuple]]:
    """Ask `reader` about the longest windows hindsight could not name, longest first.

    `crop(window)` returns PNG bytes of that window's robot (its middle box) or None. Returns
    extra timed reads keyed by track id, to be merged with the local reads before re-running
    hindsight -- so the model's answer still has to survive the same rules as every other read."""
    teams = [str(t) for side in roster.values() for t in side]
    unsure = sorted((w for w in windows if w.team is None), key=lambda w: w.end - w.start, reverse=True)
    extra: dict[int, list[tuple]] = {}
    calls = 0
    for w in unsure:
        if calls >= max_calls:
            break
        png = crop(w)
        if png is None:
            continue
        options = [str(t) for t in roster.get(w.alliance, [])] if w.alliance in roster else teams
        answer = reader.read(png, options or teams)
        calls += 1
        mid = (w.start + w.end) / 2
        extra.setdefault(w.track_id, []).extend(answer_to_reads(mid, answer))
    return extra


def merge_reads(*sources: dict[int, list[tuple]]) -> dict[int, list[tuple]]:
    out: dict[int, list[tuple]] = {}
    for source in sources:
        for track_id, reads in source.items():
            out.setdefault(track_id, []).extend(reads)
    return out
