"""De-interlacing: detect combs, weave aligned fields back, leave progressive video alone."""

import unittest

import numpy as np

from ingest.vision.deinterlace import combing_score, deinterlace


def scene(x0: int, h: int = 120, w: int = 160) -> np.ndarray:
    """A textured background with a bright 'bumper' block whose left edge is at x0."""
    rng = np.random.default_rng(1)
    img = (rng.integers(40, 60, size=(h, w))).astype(np.uint8)
    img[40:80, x0:x0 + 50] = 220
    img[52:68, x0 + 10:x0 + 18] = 30  # a dark 'digit' stroke
    return np.dstack([img] * 3)


def interlaced(x_top: int, x_bottom: int) -> np.ndarray:
    """Even rows captured with the block at x_top, odd rows 1/60 s later at x_bottom."""
    a, b = scene(x_top), scene(x_bottom)
    out = a.copy()
    out[1::2] = b[1::2]
    return out


class DeinterlaceTests(unittest.TestCase):
    def test_progressive_scores_low_and_is_untouched(self):
        img = scene(40)
        self.assertLess(combing_score(img), 1.35)
        out, info = deinterlace(img)
        self.assertFalse(info["interlaced"])
        self.assertIs(out, img)

    def test_motion_comb_is_detected_and_removed(self):
        img = interlaced(40, 52)
        self.assertGreater(combing_score(img[30:90, 30:110]), 1.35)
        out, info = deinterlace(img)
        self.assertTrue(info["interlaced"])
        self.assertIn(info["method"], ("field_align", "line_double"))
        self.assertLess(combing_score(out[30:90, 30:110]), combing_score(img[30:90, 30:110]))
        self.assertEqual(out.shape, img.shape)

    def test_aligned_weave_puts_the_block_back_together(self):
        img = interlaced(40, 52)
        out, info = deinterlace(img)
        if info["method"] == "field_align":
            self.assertAlmostEqual(abs(info["dx"]), 12, delta=1.5)
            # every row of the block now starts at the same column
            starts = [int(np.argmax(out[r, :, 0] > 150)) for r in range(42, 78)]
            self.assertLessEqual(max(starts) - min(starts), 2)


if __name__ == "__main__":
    unittest.main()
