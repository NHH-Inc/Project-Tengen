"""Appearance embeddings: "is this the same robot as that one?" from pixels alone.

Bumper numbers are legible in a fraction of frames; a robot's shape and colours are visible in
almost all of them. An embedding turns each crop into a vector where the same robot lands close
and different robots land apart, which hindsight uses as its last resort (`appearance` step):
an unnamed window is given the team of the closest *named* window, only by a clear margin.

Two embedders, same interface (`embed(bgr_crop) -> list[float]`, L2-normalised):

  * `ClassicalEmbedder` -- colour histogram (hue x saturation, with the alliance bumper hues
    down-weighted since all three robots on a side share them) plus a gradient-orientation grid
    for shape. No model, no GPU, works today; weaker under lighting changes.
  * `OnnxEmbedder` -- a learned network (training/train_reid.py trains one with triplet loss on
    crops this module exports from attributed matches, then exports ONNX). Runs with OpenCV's
    DNN module, so inference needs no torch.

`export_crops` writes the training set: crops of every confidently-named track, foldered by team,
so every match the pipeline names (and every correction a human makes) becomes ReID training data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

SIZE = (64, 96)  # w, h for the classical descriptor


def _normalise(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


class ClassicalEmbedder:
    name = "classical-v1"

    def __init__(self, hue_bins: int = 18, sat_bins: int = 4, grid: int = 4, orientations: int = 8):
        self.hue_bins, self.sat_bins, self.grid, self.orientations = hue_bins, sat_bins, grid, orientations

    def embed(self, crop) -> list[float]:
        import cv2
        img = cv2.resize(crop, SIZE, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        coloured = (s > 40) & (v > 40)
        # Bumper hues (red ~0/170, blue ~110) are shared by the whole alliance: down-weight them.
        weight = np.where(((h > 95) & (h < 138)) | (h < 12) | (h > 150), 0.3, 1.0) * coloured
        hist, _, _ = np.histogram2d(h.ravel(), s.ravel(), bins=[self.hue_bins, self.sat_bins],
                                    range=[[0, 180], [0, 256]], weights=weight.ravel())
        colour = _normalise(np.sqrt(hist.ravel()))
        lightness = _normalise(np.sqrt(np.histogram(v[~coloured], bins=8, range=(0, 256))[0].astype(float) + 0.0))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.hypot(gx, gy)
        angle = (np.arctan2(gy, gx) % math.pi) / math.pi * self.orientations
        bins = np.minimum(angle.astype(int), self.orientations - 1)
        H, W = gray.shape
        cells = []
        for gyi in range(self.grid):
            for gxi in range(self.grid):
                ys = slice(gyi * H // self.grid, (gyi + 1) * H // self.grid)
                xs = slice(gxi * W // self.grid, (gxi + 1) * W // self.grid)
                cells.append(np.bincount(bins[ys, xs].ravel(), weights=magnitude[ys, xs].ravel(),
                                         minlength=self.orientations))
        shape = _normalise(np.sqrt(np.concatenate(cells)))
        return _normalise(np.concatenate([colour * 1.0, lightness * 0.5, shape * 0.8])).tolist()


class OnnxEmbedder:
    """A learned embedder exported by training/train_reid.py, run through cv2.dnn."""

    def __init__(self, path: Path, input_size: tuple[int, int] = (128, 256)):
        import cv2
        meta = Path(str(path) + ".json")
        if meta.is_file():
            info = json.loads(meta.read_text(encoding="utf-8"))
            input_size = tuple(info.get("input_size", input_size))
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.input_size = input_size
        self.name = f"onnx:{Path(path).name}"

    def embed(self, crop) -> list[float]:
        import cv2
        blob = cv2.dnn.blobFromImage(crop, scalefactor=1 / 255.0, size=self.input_size,
                                     mean=(0.406 * 255, 0.456 * 255, 0.485 * 255), swapRB=True, crop=False)
        blob /= np.array([0.225, 0.224, 0.229], dtype=np.float32).reshape(1, 3, 1, 1)
        self.net.setInput(blob)
        return _normalise(self.net.forward().reshape(-1).astype(np.float64)).tolist()


def load_embedder(path: Path | None = None):
    """The learned embedder when one has been trained, otherwise the classical one."""
    if path and Path(path).is_file():
        return OnnxEmbedder(Path(path))
    return ClassicalEmbedder()


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def window_embeddings(windows, frame_at, crop_for, embedder, per_window: int = 3) -> dict[tuple[int, int], list[float]]:
    """Mean embedding of a few boxes per hindsight window. `frame_at(t)` returns a BGR frame."""
    out = {}
    for w in windows:
        boxes = w.boxes
        picks = [boxes[int(i * (len(boxes) - 1) / max(per_window - 1, 1))] for i in range(min(per_window, len(boxes)))]
        vectors = []
        for box in picks:
            frame = frame_at(float(box["t"]))
            if frame is None:
                continue
            patch = crop_for(frame, box)
            if patch is not None and patch.size:
                vectors.append(np.asarray(embedder.embed(patch)))
        if vectors:
            out[(w.track_id, w.index)] = _normalise(np.mean(vectors, axis=0)).tolist()
    return out


def embeddings_for_windows(windows, vectors: dict[int, list[tuple[float, list[float]]]]) -> dict[tuple[int, int], list[float]]:
    """Mean of the per-box vectors that fall inside each window (vectors from the reading pass)."""
    out = {}
    for w in windows:
        inside = [np.asarray(v) for t, v in vectors.get(w.track_id, []) if w.start - 0.05 <= t <= w.end + 0.05]
        if inside:
            out[(w.track_id, w.index)] = _normalise(np.mean(inside, axis=0)).tolist()
    return out


def export_crops(video: Path, tracks: list[dict], out_dir: Path, match_id: str, fps: float,
                 min_confidence: float = 0.75, per_track: int = 40) -> int:
    """Write crops of confidently-named tracks to out_dir/<team>/<match_id>_<track>_<i>.png."""
    import cv2

    from ..team_id import crop_for
    wanted: dict[int, list[tuple[int, dict]]] = {}
    for track in tracks:
        if track.get("team") is None or float(track.get("team_confidence") or 0) < min_confidence:
            continue
        boxes = track["boxes"]
        step = max(1, len(boxes) // per_track)
        for box in boxes[::step]:
            wanted.setdefault(int(round(float(box["t"]) * fps)), []).append((track["team"], {**box, "_track": track["track_id"]}))
    if not wanted:
        return 0
    capture = cv2.VideoCapture(str(video))
    written, index, last = 0, 0, max(wanted)
    while index <= last:
        ok, frame = capture.read()
        if not ok:
            break
        for team, box in wanted.get(index, ()):
            patch = crop_for(frame, box)
            if patch.size == 0:
                continue
            folder = out_dir / str(team)
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{match_id}_{box['_track']}_{index}.png"), patch)
            written += 1
        index += 1
    capture.release()
    return written
