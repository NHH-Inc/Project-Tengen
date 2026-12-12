"""Auto-label training frames with a vision LLM, the way Team 2102 bootstrapped their data.

Tengen's #1 bottleneck is labelled 2026 frames: the detector barely sees this season's footage, so
recall sits around 64%. Hand-labelling is the slow path. This does what Parallax did instead: let the
detector over-propose boxes, have a vision model confirm each crop (robot? which alliance? which team
off the match roster?), and keep the confident ones as labels. No human drawing boxes.

Two things it produces, in the labeler's own JSON format (robot_box_labeler.py), so it feeds the
existing training pipeline:
  * detection labels   -- confirmed robot boxes with red/blue colour (expands detector recall)
  * identity labels    -- the bumper's team number, constrained to the match roster (trains / checks
                          attribution; also the fix for the same-alliance swap the ReID layer fumbles)

The vision read is **roster-constrained**: the model may only answer with a team that is actually in
the match, or "unreadable", so it can never invent a number. Low-confidence reads are dropped, not
guessed -- a wrong label is far worse than a missing one.

The model call is pluggable (`reader`), so you can point it at any vision model; `claude_reader`
uses the shared roster reader (ingest/vision/roster_reader.py, official Anthropic SDK). The
acceptance and formatting logic below is pure and unit-tested; the I/O (detector, model, frames) is
thin around it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALLIANCE_COLOURS = {"red", "blue"}


# --------------------------------------------------------------------------- pure, testable core

def accept(reading: dict, roster: set[str], min_conf: float) -> bool:
    """Keep a reading only if it is confident, a real alliance colour, and (when it names a team)
    a team that is actually in this match. Unreadable or off-roster numbers are dropped."""
    if reading.get("confidence", 0.0) < min_conf:
        return False
    if reading.get("alliance") not in ALLIANCE_COLOURS:
        return False
    team = reading.get("team")
    if team is not None and str(team) not in roster:
        return False
    return True


def to_label(box_px: tuple[float, float, float, float], image_wh: tuple[int, int],
             alliance: str, team: str | None) -> dict:
    """A detector box in pixels (x, y, w, h) -> the labeler's normalized-box record."""
    x, y, w, h = box_px
    width, height = image_wh
    record = {
        "bbox_normalized": {"x": x / width, "y": y / height, "width": w / width, "height": h / height},
        "color": alliance,
        "source": "llm-autolabel",
    }
    if team is not None:
        record["team"] = str(team)
    return record


def crop_box(image, box_px: tuple[float, float, float, float]):
    """Crop (x, y, w, h) in pixels from a PIL image, padded a little so the whole bumper is in view."""
    x, y, w, h = box_px
    pad = 0.12
    left = max(0, int(x - w * pad))
    top = max(0, int(y - h * pad))
    right = min(image.width, int(x + w * (1 + pad)))
    bottom = min(image.height, int(y + h * (1 + pad)))
    return image.crop((left, top, right, bottom))


# --------------------------------------------------------------------------- the vision reader

def claude_reader(model: str | None = None, api_key: str | None = None):
    """A roster-constrained bumper reader: callable(png_bytes, roster) -> {"alliance", "team"|None, "confidence"}.

    Delegates to ingest.vision.roster_reader.ClaudeRosterReader (the official Anthropic SDK, a JSON
    schema whose team field is an enum of the roster plus "unreadable", refusal fallbacks), so this
    tool and the pipeline's --llm-escalate share one implementation. Credentials: `ant auth login`
    or ANTHROPIC_API_KEY (or pass api_key)."""
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from ingest.vision.roster_reader import DEFAULT_MODEL, ClaudeRosterReader
    if not ClaudeRosterReader.available():
        raise SystemExit("pip install anthropic to use claude_reader.")
    client = None
    if api_key:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
    reader = ClaudeRosterReader(model=model or DEFAULT_MODEL, client=client)

    def read(png_bytes: bytes, roster: list[str]) -> dict:
        answer = reader.read(png_bytes, roster)
        return {"alliance": answer.get("alliance"), "team": answer.get("team"),
                "confidence": float(answer.get("confidence") or 0.0)}

    return read


# --------------------------------------------------------------------------- orchestration

def label_frame(image, boxes_px: list[tuple], roster: list[str], reader, min_conf: float) -> list[dict]:
    """Read every proposed box on one frame; return the labeler records that passed acceptance."""
    import io
    out = []
    for box in boxes_px:
        buffer = io.BytesIO()
        crop_box(image, box).convert("RGB").save(buffer, format="PNG")
        reading = reader(buffer.getvalue(), roster)
        if accept(reading, set(roster), min_conf):
            out.append(to_label(box, (image.width, image.height), reading["alliance"], reading.get("team")))
    return out


def propose_boxes(image, detector) -> list[tuple]:
    """Over-propose robot boxes with the existing YOLO detector at a low threshold (recall first);
    the vision reader is the filter. Returns [(x, y, w, h), ...] in pixels."""
    result = detector.predict(image, conf=0.15, verbose=False)[0]
    boxes = []
    for b in result.boxes.xyxy.tolist():
        x1, y1, x2, y2 = b
        boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", required=True, type=Path, help="a folder of match frames (png/jpg)")
    parser.add_argument("--roster", required=True, help="the match's teams, e.g. 254,1678,971,148,118,2056")
    parser.add_argument("--model", default=None, help="vision model id (default: the roster reader's default)")
    parser.add_argument("--weights", type=Path, help="YOLO weights to propose boxes (else expects <frame>.boxes.json)")
    parser.add_argument("--min-conf", type=float, default=0.75, help="drop reads below this confidence")
    parser.add_argument("--out", type=Path, help="output dir for <frame>.labels.json (default: beside the frames)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from PIL import Image
    roster = [t.strip() for t in args.roster.replace(",", " ").split() if t.strip()]
    reader = claude_reader(args.model)
    detector = None
    if args.weights:
        from ultralytics import YOLO
        detector = YOLO(str(args.weights))
    out_dir = args.out or args.frames
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    labelled = 0
    for frame in frames:
        image = Image.open(frame)
        if detector is not None:
            boxes = propose_boxes(image, detector)
        else:
            sidecar = frame.with_suffix(frame.suffix + ".boxes.json")
            boxes = [tuple(b) for b in json.loads(sidecar.read_text())] if sidecar.exists() else []
        records = label_frame(image, boxes, roster, reader, args.min_conf)
        (out_dir / f"{frame.stem}.labels.json").write_text(
            json.dumps({"image": frame.name, "boxes": records}, indent=1), encoding="utf-8")
        labelled += len(records)
        print(f"  {frame.name}: {len(records)}/{len(boxes)} boxes kept")
    print(f"\nWrote {labelled} auto-labels across {len(frames)} frames (roster-constrained, >= {args.min_conf} conf).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
