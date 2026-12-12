"""Charts for the README, drawn from tracked data so they are regenerated, never typed in.

    python -m tools.readme_charts

Writes docs/assets/readme/:
  calibration.svg   predicted vs actual win rate, Tengen and Statbotics, every 2026 match
  bonus-rp.svg      Brier score of each bonus ranking point, Tengen and Statbotics
  models.svg        held-out frames with all six robots found, for every detector we trained

The first two come from the backtest exported to web/src/data/outcome-<year>.json (python -m
ingest.strategy export-web); the third from training/registry, like docs/status. Dark cards, like docs/status/status.svg, so they read the same in
GitHub's light and dark themes. Colours are checked for colour-vision deficiency against the card
(dataviz validator): blue #388bfd and amber #c69026 pass on #0d1117.
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "readme"

CARD = "#0d1117"
INK = "#e6edf3"
MUTED = "#8b949e"
GRID = "#30363d"
OURS = "#388bfd"
THEIRS = "#c69026"
FONT = "Segoe UI,Helvetica,Arial,sans-serif"
# Every chart is drawn in the same 560 x 400 frame, so two side by side line up.


def _svg(width: int, height: int, body: list[str], label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{FONT}" role="img" aria-label="{escape(label)}">'
            f'<title>{escape(label)}</title><rect width="{width}" height="{height}" rx="10" fill="{CARD}"/>'
            + "".join(body) + "</svg>\n")


def _text(x, y, s, size=13, fill=INK, anchor="start", weight="normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def _legend(x, y) -> list[str]:
    out = []
    for i, (name, colour) in enumerate((("Tengen", OURS), ("Statbotics", THEIRS))):
        lx = x + i * 120
        out.append(f'<rect x="{lx}" y="{y - 9}" width="12" height="12" rx="3" fill="{colour}"/>')
        out.append(_text(lx + 18, y + 1, name, 13))
    return out


def calibration(validation: dict, year: int) -> str:
    """Line chart: for matches given an x% win chance, how often did that side win."""
    w, h = 560, 400
    x0, y0, pw, ph = 70, 90, 440, 250
    px = lambda v: x0 + v * pw
    py = lambda v: y0 + (1 - v) * ph
    body = [_text(24, 34, f"Win probability calibration, {validation['ours']['matches']:,} {year} matches", 16,
                  weight="600")]
    body += _legend(24, 62)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        body.append(f'<line x1="{x0}" y1="{py(v):.1f}" x2="{x0 + pw}" y2="{py(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(_text(x0 - 10, py(v) + 4, f"{v:.0%}", 12, MUTED, "end"))
        body.append(_text(px(v), y0 + ph + 20, f"{v:.0%}", 12, MUTED, "middle"))
    body.append(f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(1)}" y2="{py(1)}" stroke="{MUTED}" '
                f'stroke-width="1.5" stroke-dasharray="5 5"/>')
    body.append(_text(px(0.80), py(0.62), "perfect calibration", 12, MUTED, "middle"))
    for key, colour, name in (("baseline", THEIRS, "Statbotics"), ("ours", OURS, "Tengen")):
        bins = [b for b in validation[key]["calibration"] if b["n"]]
        points = [(px(b["predicted"]), py(b["actual"])) for b in bins]
        body.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" '
                    f'stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>')
        for b, (x, y) in zip(bins, points):
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{colour}" stroke="{CARD}" stroke-width="2">'
                        f'<title>{name}: predicted {b["predicted"]:.0%}, won {b["actual"]:.0%} of {b["n"]:,}</title></circle>')
    body.append(_text(x0 + pw / 2, h - 18, "Predicted chance to win", 13, MUTED, "middle"))
    body.append(f'<text transform="translate(22 {y0 + ph / 2}) rotate(-90)" font-size="13" fill="{MUTED}" '
                f'text-anchor="middle">Actually won</text>')
    return _svg(w, h, body, f"Calibration of win probabilities, Tengen vs Statbotics, {year}")


def _bar(x, y, width, height, colour, tip) -> str:
    """A bar with 4px rounded data end, square at the baseline."""
    r = min(4.0, width / 2, height)
    d = (f"M{x:.1f},{y + height:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
         f"H{x + width - r:.1f} Q{x + width:.1f},{y:.1f} {x + width:.1f},{y + r:.1f} V{y + height:.1f} Z")
    return f'<path d="{d}" fill="{colour}"><title>{escape(tip)}</title></path>'


def bonus_rp(validation: dict, year: int, names: dict[str, str]) -> str:
    """Grouped bars: Brier score of each bonus-RP probability. One axis, lower is better."""
    ours, theirs = validation["ours"]["ranking_points"], validation["baseline"]["ranking_points"]
    flags = [f for f in ours if f in theirs]
    w, h = 560, 400
    x0, y0, pw, ph = 70, 90, 450, 250
    step = 0.05
    top = math.ceil(max(max(ours[f]["brier"], theirs[f]["brier"]) for f in flags) * 1.1 / step) * step
    py = lambda v: y0 + (1 - v / top) * ph
    body = [_text(24, 34, "Bonus ranking-point odds: Brier score (lower is better)", 16, weight="600")]
    body += _legend(24, 62)
    for v in [round(k * step, 2) for k in range(round(top / step) + 1)]:
        body.append(f'<line x1="{x0}" y1="{py(v):.1f}" x2="{x0 + pw}" y2="{py(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(_text(x0 - 10, py(v) + 4, f"{v:.2f}", 12, MUTED, "end"))
    group = pw / len(flags)
    bar = min(46.0, group / 3)
    for i, flag in enumerate(flags):
        cx = x0 + group * (i + 0.5)
        for j, (data, colour, who) in enumerate(((ours, OURS, "Tengen"), (theirs, THEIRS, "Statbotics"))):
            value = data[flag]["brier"]
            bx = cx - bar - 1 + j * (bar + 2)  # 2px gap between the pair
            body.append(_bar(bx, py(value), bar, y0 + ph - py(value), colour, f"{who}: {value:.4f}"))
            body.append(_text(bx + bar / 2, py(value) - 6, f"{value:.3f}", 11, INK, "middle"))
        body.append(_text(cx, y0 + ph + 22, names.get(flag, flag), 13, INK, "middle"))
    body.append(_text(x0 + pw / 2, h - 14, f"{ours[flags[0]]['n']:,} alliance-matches, {year}", 12, MUTED, "middle"))
    return _svg(w, h, body, f"Bonus RP Brier scores, Tengen vs Statbotics, {year}")


def models_chart(models: list[dict]) -> str:
    """Bars: each trained detector's held-out score, oldest first. One series, so no legend."""
    scored = [m for m in models if m.get("heldout") and not m.get("export_of")]
    w, h = 560, 400
    x0, y0, pw, ph = 70, 70, 450, 260
    py = lambda v: y0 + (1 - v) * ph
    body = [_text(24, 34, "Held-out frames where the model finds all six robots", 16, weight="600")]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        body.append(f'<line x1="{x0}" y1="{py(v):.1f}" x2="{x0 + pw}" y2="{py(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(_text(x0 - 10, py(v) + 4, f"{v:.0%}", 12, MUTED, "end"))
    group = pw / len(scored)
    bar = min(56.0, group * 0.55)
    for i, m in enumerate(scored):
        share = m["heldout"]["full_share"]
        cx = x0 + group * (i + 0.5)
        tip = f'{m["id"]}: {m["heldout"]["full_frames"]}/{m["heldout"]["frames"]} frames, trained {m["trained_on"]}'
        body.append(_bar(cx - bar / 2, py(share), bar, y0 + ph - py(share), OURS, tip))
        body.append(_text(cx, py(share) - 6, f"{share:.1%}", 12, INK, "middle", "600"))
        body.append(_text(cx, y0 + ph + 20, m["id"], 13, INK, "middle"))
        body.append(_text(cx, y0 + ph + 36, m["status"], 11, MUTED, "middle"))
    body.append(_text(x0 + pw / 2, h - 10, "400 frames from 25 events no model trained on", 12, MUTED, "middle"))
    return _svg(w, h, body, "Held-out score of every Tengen detector")


def build(year: int = 2026) -> list[Path]:
    data = json.loads((ROOT / "web" / "src" / "data" / f"outcome-{year}.json").read_text(encoding="utf-8"))
    validation = data["validation"]
    names = {"rp_1": "Energized", "rp_2": "Supercharged", "rp_3": "Traversal"}
    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    from tools.models import models_with_scores
    for name, svg in (("calibration.svg", calibration(validation, year)),
                      ("bonus-rp.svg", bonus_rp(validation, year, names)),
                      ("models.svg", models_chart(models_with_scores()))):
        (OUT / name).write_text(svg, encoding="utf-8")
        written.append(OUT / name)
    return written


def main() -> int:
    for path in build():
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
