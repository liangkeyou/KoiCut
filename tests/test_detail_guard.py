"""Closely spaced pigments, diagonal pen strokes and white accents."""
import unittest

import cv2
import numpy as np

from koicut.continuity import Trace, _anchored_ink
from koicut.lines import extract


class DetailGuardTests(unittest.TestCase):
    def test_tinted_channel_between_strokes_survives_long_probes(self):
        for gap in range(1, 9):
            rgb = np.full((96, 140, 3), 245, np.uint8)
            rgb[30, 5:-5] = rgb[31+gap, 5:-5] = 30
            rgb[31:31+gap, 5:-5] = (145, 180, 210)
            for flip in (False, True):
                with self.subTest(gap=gap, flip=flip):
                    ink = extract(rgb.transpose(1, 0, 2)).T if flip else extract(rgb)
                    self.assertTrue(ink[[30, 31+gap], 24:-24].all())
                    self.assertFalse(ink[31:31+gap, 24:-24].any())

    def test_crossing_does_not_veto_a_stroke_on_an_independent_axis(self):
        rgb = np.full((110, 135, 3), 245, np.uint8)
        rgb[50:55, 8:127] = 145
        rgb[15:95, 66:69] = 25
        ink = extract(rgb)
        self.assertTrue(ink[50:55, 32:101].all())
        self.assertTrue(ink[26:84, 66:69].all())

    def test_guard_exemptions_for_external_scan(self):
        rgb = np.full((96, 140, 3), 245, np.uint8)
        rgb[30, 5:-5] = rgb[34, 5:-5] = 30
        rgb[31:34, 5:-5] = (145, 180, 210)
        expected = extract(rgb, mode="scan", guard=False)
        np.testing.assert_array_equal(extract(rgb, mode="scan", grain=True), expected)

    def test_trace_preserves_white_hole_in_any_variant(self):
        lines = np.zeros((44, 80), bool)
        lines[21, 5:12] = lines[21, 16:28] = True
        lines[11:24, 48] = lines[29:36, 48] = True
        painted = lines.copy()
        painted[21, 12:16] = True
        painted[24:29, 48] = True
        enclosed = lines.copy()
        enclosed[23:30, 47:50] = True
        enclosed[24:29, 48] = False
        # The faint vertical stroke is harmless in the first draft but
        # consumes an entire glint in the second. Reject it in both.
        variants = {"light": lines.copy(), "dark": enclosed.copy()}
        result = Trace(10).apply_ink(lines, painted, variants)
        expected = lines.copy()
        expected[21, 12:16] = True
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(variants["light"], expected)
        np.testing.assert_array_equal(variants["dark"], enclosed | expected)
        self.assertFalse(lines[21, 12:16].any())

    def test_open_diagonal_white_escape_is_not_a_closed_glint(self):
        lines = np.zeros((20, 20), bool)
        lines[8:13, 10] = True
        lines[10, 10] = False
        proposed = lines.copy()
        proposed[10, 10] = True
        fill = np.ones_like(lines)
        fill[10, 10] = fill[11, 11] = False
        Trace(10).apply_ink(lines, proposed, {"draft": fill})
        self.assertTrue(fill[10, 10])
        self.assertFalse(fill[11, 11])

    def test_diagonal_recovery_requires_a_local_ridge(self):
        ink = np.eye(20, dtype=bool)
        old = ink.copy()
        old[10, 10] = False
        gradient = np.broadcast_to(np.arange(20, dtype=np.uint8)*9, old.shape).copy()
        gradient[old] = 0
        np.testing.assert_array_equal(_anchored_ink(old, ink, gradient), old)
        gradient[10, 10] = 35
        np.testing.assert_array_equal(_anchored_ink(old, ink, gradient), ink)

    def test_ink_validation_cannot_erase_white_components(self):
        rng = np.random.default_rng(4)
        for _ in range(8):
            ink = rng.random((52, 65)) < .2
            candidates = rng.random(ink.shape) < .25
            variants = {i: ink | (rng.random(ink.shape) < threshold)
                        for i, threshold in enumerate((.2, .65, .85))}
            old = [mask.copy() for mask in variants.values()]
            result = Trace(10).apply_ink(ink, candidates, variants)
            for src, dst in zip(old, variants.values()):
                n, labels = cv2.connectedComponents((~src).astype(np.uint8), connectivity=8)
                self.assertEqual(np.unique(labels[~dst]).size, n-1)
                np.testing.assert_array_equal(dst, src | result)
