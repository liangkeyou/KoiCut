"""Small drawings with known structure and independent changes of tone."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from koicut.converters import Options, artback
from koicut.lines import extract
from koicut.progress import Cancelled, reporting


class DrawnBackgroundTests(unittest.TestCase):
    def setUp(self):
        self.options = Options(mode="balanced", detail=50, repair=True, bias=0,
                               preset="studio", stroke=0, denoise=2, polarity="auto",
                               background=55, point=None, trace_limit=10)

    @staticmethod
    def panel():
        y, x = np.ogrid[:382, :531]
        grid = ((x % 18 == 0) | (y % 23 == 0)) & (x > 60) & (x < 470) & (y > 112) & (y < 354)
        rgb = np.full((382, 531, 3), 195, np.uint8)
        rgb[grid] = 175
        rgb[:91] = (154, 201, 238)
        return rgb, grid

    def test_repeated_light_pencil_lines_reach_the_extractor(self):
        rgb, grid = self.panel()
        orig = rgb.copy()
        b, t, s = artback.analyze(rgb)
        self.assertGreater(b[153:320, 102:400].mean(), .80)
        self.assertGreater(s[:60].mean(), .85)
        change = artback.detail_delta(rgb, b, t, s, self.options)
        updated = np.uint8(np.clip(rgb + np.rint(change)[:, :, None], 0, 255))
        self.assertFalse(change[~grid].any())
        np.testing.assert_array_equal(rgb, orig)
        self.assertLess(extract(rgb)[grid].mean(), .05)
        self.assertGreater(extract(updated)[grid].mean(), .90)

    def test_light_on_dark_reverses_the_sign_and_preserves_the_gaps(self):
        rgb, grid = self.panel()
        rgb = 255-rgb
        change = artback.detail_delta(rgb, *artback.analyze(rgb), self.options)
        self.assertGreater(np.median(change[grid]), 12)
        self.assertFalse(change[~grid].any())

    def test_noisy_wash_around_ink_line(self):
        image = np.random.default_rng(123).normal(164, 15, (330, 480))
        rgb = np.repeat(np.uint8(np.clip(image, 0, 255))[:, :, None], 3, axis=2)
        cv2.line(rgb, (24, 55), (375, 173), (25, 25, 25), 2)
        ink = rgb[:, :, 0] == 25
        b, t, s = artback.analyze(rgb)
        self.assertGreater(t.mean(), .55)
        self.assertLess(b.mean(), .15)
        change = artback.detail_delta(rgb, b, t, s, self.options)
        self.assertFalse(change[ink].any())
        self.assertLess(np.std(image+change), .8*np.std(image))
        for options in (replace(self.options, background=0), replace(self.options, denoise=0)):
            keep = artback.detail_delta(rgb, b, t, s, options)
            self.assertLess(np.mean(np.abs(keep)), .08)

    def test_water_lines_and_a_single_shore(self):
        rgb = np.full((370, 549, 3), 218, np.uint8)
        rgb[165:] = (27, 68, 124)
        rgb[165::6] = (46, 93, 143)
        b, t, s = artback.analyze(rgb)
        self.assertGreater(t[247:].mean(), .60)
        self.assertLess(b[247:].mean(), .1)
        self.assertLess(s[247:].mean(), .1)
        self.assertGreater(s[:110].mean(), .85)

    def test_flat_areas_steps_and_tiny_frames(self):
        for h, w in ((1, 1), (12, 2000), (1400, 24), (165, 325)):
            rgb = np.full((h, w, 3), 178, np.uint8)
            rgb[:, w//2:] = (98, 106, 210)
            maps = artback.analyze(rgb)
            delta = artback.detail_delta(rgb, *maps, self.options)
            self.assertFalse(delta.any())
            for m in (*maps, delta):
                self.assertEqual(m.shape, (h, w))
                self.assertEqual(m.dtype, np.float32)
                self.assertTrue(np.all((m >= 0.) & (m <= 1.)))

    def test_cancellation(self):
        def interrupt(percent, message):
            raise Cancelled()
        rgb, _ = self.panel()
        with reporting(interrupt), self.assertRaises(Cancelled):
            artback.analyze(rgb)
