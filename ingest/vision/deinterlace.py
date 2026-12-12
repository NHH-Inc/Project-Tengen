"""Undo broadcast interlacing before reading small text (bumper numbers, the scoreboard).

Many event streams are interlaced: the even rows and odd rows of a frame were captured 1/60 s
apart. On anything moving -- every robot -- the two fields disagree, and a bumper number turns
into a comb of alternating offset lines that no digit reader can read. Parallax measured a
4-5 point gain in correctly-named robot time from fixing exactly this.

    1. Detect it: interlaced motion makes neighbouring rows differ far more than rows two apart
       (same field). Progressive video scores ~1; combed regions score well above.
    2. Split the two fields, estimate how far the second moved (phase correlation), shift it back
       into place and weave the rows together again -- full vertical resolution, no comb.
    3. If the fields will not align (motion too large, or not really interlaced), fall back to
       line-doubling one field, which is always comb-free.

Works on a crop as well as a whole frame, so it can be applied only to bumper crops (cheap).
"""

from __future__ import annotations

import numpy as np

COMB_THRESHOLD = 1.35   #: combing score above which a crop is treated as interlaced
MIN_RESPONSE = 0.08     #: phase-correlation peak below this: the fields do not align, line-double


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return img.astype(np.float32).mean(axis=2)
    return img.astype(np.float32)


def combing_score(img: np.ndarray) -> float:
    """Adjacent-row difference over same-field (two-row) difference.

    Noise scores ~1 and smooth gradients ~0.5 (rows two apart differ more than neighbours), so
    progressive video stays at or below ~1. Interlaced motion makes neighbouring rows -- different
    fields -- differ far more than rows of the same field, so combs score well above 1."""
    g = _gray(img)
    if g.shape[0] < 4:
        return 1.0
    adjacent = np.abs(g[1:] - g[:-1]).mean()
    same_field = np.abs(g[2:] - g[:-2]).mean()
    return float(adjacent / same_field) if same_field > 1e-6 else (1.0 if adjacent < 1e-6 else 99.0)


def split_fields(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return img[0::2], img[1::2]


def _shift(field: np.ndarray, dx: float, dy: float) -> np.ndarray:
    import cv2
    h, w = field.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(field, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def line_double(field: np.ndarray, height: int) -> np.ndarray:
    import cv2
    return cv2.resize(field, (field.shape[1], height), interpolation=cv2.INTER_LINEAR)


def deinterlace(img: np.ndarray, threshold: float = COMB_THRESHOLD, force: bool = False) -> tuple[np.ndarray, dict]:
    """(clean image, info). Leaves progressive input untouched unless `force`."""
    import cv2
    score = combing_score(img)
    info = {"combing": round(score, 3), "interlaced": score >= threshold, "method": "none"}
    if not (force or info["interlaced"]) or img.shape[0] < 8:
        return img, info
    top, bottom = split_fields(img)
    rows = min(top.shape[0], bottom.shape[0])
    top, bottom = top[:rows], bottom[:rows]
    window = cv2.createHanningWindow((top.shape[1], top.shape[0]), cv2.CV_32F) if min(top.shape[:2]) >= 8 else None
    (dx, dy), response = cv2.phaseCorrelate(_gray(top), _gray(bottom), window)
    if response < MIN_RESPONSE or abs(dy) > rows / 4 or abs(dx) > top.shape[1] / 4:
        info["method"] = "line_double"
        return line_double(top, img.shape[0]), info
    # Bottom field rows sit half a field-row below the top field's; account for that, then undo the motion.
    aligned = _shift(bottom, -dx, -dy)
    out = np.empty((rows * 2, *img.shape[1:]), dtype=img.dtype)
    out[0::2] = top
    out[1::2] = aligned
    if out.shape[0] < img.shape[0]:
        out = np.concatenate([out, img[out.shape[0]:]], axis=0)
    info.update(method="field_align", dx=round(float(dx), 2), dy=round(float(dy), 2),
                response=round(float(response), 3), combing_after=round(combing_score(out), 3))
    if info["combing_after"] > score:  # alignment made it worse: the safe fallback
        info["method"] = "line_double"
        return line_double(top, img.shape[0]), info
    return out, info
