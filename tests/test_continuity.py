import unittest

import cv2
import numpy as np

from inkcut.continuity import recover
from inkcut.pipeline import prepare
from inkcut.structure import analyze


class ContinuityTests(unittest.TestCase):
    def test_cut_between_pieces_precedes_larger_cosmetic_change(self):
        mask = np.ones((60, 90), bool)
        mask[:, 40] = False
        restored = np.zeros_like(mask)
        restored[20:23, 40] = True
        restored[25:45, 10] = True
        _, report = analyze(mask, 100, 0, restored)
        self.assertEqual(report["trace_between_pieces"], 1)
        self.assertEqual(report["trace_points"][0], [40, 21, 3, True])
        mask[10, 40] = True
        self.assertEqual(analyze(mask, 100, 0, restored)[1]["trace_between_pieces"], 0)

    def test_faint_slope_recovered_but_real_gap_preserved(self):
        x = np.arange(10, 140)
        for slope in (0, .25, .75, 1):
            y = (x*slope).astype(int)+5
            rgb = np.full((150, 190, 3), 245, np.uint8)
            rgb[y, x] = 30
            rgb[y[50:58], x[50:58]] = 237
            rgb[y[80:87], x[80:87]] = 245
            for mode in ("positive", "negative", "hybrid"):
                source = 255-rgb if mode == "negative" else rgb
                old = prepare(source, denoise=2, polarity=mode, trace_limit=0)
                new = prepare(source, denoise=2, polarity=mode, trace_limit=10)
                self.assertFalse(old.lines[y[50:58], x[50:58]].any())
                self.assertTrue(new.lines[y[45:65], x[45:65]].all())
                self.assertFalse(new.lines[y[80:87], x[80:87]].any())
                self.assertFalse(new.lines[rgb[..., 0] == 245].any())

    def test_maximum_length_and_one_sided_stubs(self):
        gray = np.full((60, 140), 240, np.uint8)
        gray[20, 10:120] = 20
        gray[20, 30:41] = gray[20, 90:120] = 230
        ink = gray == 20
        np.testing.assert_array_equal(recover(ink, gray, 10), ink)
        traced = recover(ink, gray, 11)
        self.assertTrue(traced[20, 30:41].all())
        self.assertFalse(traced[20, 90:].any())

    def test_diagonal_requires_real_antialiasing(self):
        ink = np.eye(40, dtype=bool)
        gray = np.where(ink, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(recover(ink, gray, 10), ink)
        gray[np.arange(39), np.arange(39)+1] = 195
        out = recover(ink, gray, 10)
        self.assertFalse(out[gray == 255].any())
        self.assertEqual(cv2.connectedComponents(out.astype(np.uint8), connectivity=4)[0], 2)

    def test_blocked_path_and_paper_texture(self):
        y, x = np.indices((60, 80))
        gray = np.where((x+y)%2, 220, 200).astype(np.uint8)
        ink = np.zeros_like(gray, bool)
        ink[30, 10:30] = ink[30, 36:60] = True
        gray[ink] = 0
        np.testing.assert_array_equal(recover(ink, gray, 10), ink)
        gray.fill(255)
        gray[30, 10:60] = 80
        np.testing.assert_array_equal(recover(ink, gray, 10, allowed=x != 33), ink)
