"""Repeated architectural lines should be observable in the source photograph."""
import unittest

import cv2
import numpy as np

from koicut.converters import lattice


class LatticeTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.ogrid[:300, :400]

    def refine(self, gray, sign=-1, mask=None, straight=None, detail=.5, simplify=.55):
        original = gray.copy()
        z = np.zeros_like(gray)
        tone = z-22.-sign*45.
        if mask is not None:
            tone[mask] = -22.+sign*45.
        before = tone.copy()
        if straight is None:
            straight = z
        lattice.refine(gray, 1., straight, z, detail, z+simplify, z, tone, z.copy(), z.copy())
        np.testing.assert_array_equal(gray, original)
        return tone != before

    def test_sloped_bars_dark_and_light(self):
        for slope in (-.60, 0., .24):
            bars = (self.x+slope*self.y) % 16 < 3
            for sign in (-1, 1):
                gray = cv2.GaussianBlur(np.float32(128+sign*14*bars), (0, 0), 1.)
                marks = self.refine(gray, sign)
                self.assertGreater(marks[bars].mean(), .90)
                self.assertLess(marks[~bars].mean(), .07)

    def test_glass_diamonds_and_a_solid_occluder(self):
        x, y = self.x, self.y
        bars = ((x+y) % 24 < 3) | ((x-y) % 24 < 3)
        gray = cv2.GaussianBlur(np.float32(100-13*bars), (0, 0), 1.)
        gray[132:165] = 100.
        marks = self.refine(gray)
        self.assertGreater(marks[bars & (y < 110)].mean(), .91)
        self.assertLess(marks[~bars].mean(), .07)
        self.assertFalse(marks[137:160].any())

    def test_skip_an_already_visible_grid(self):
        bars = ((self.x+self.y) % 22 < 5) | ((self.x-self.y) % 22 < 5)
        gray = cv2.GaussianBlur(np.float32(100-13*bars), (0, 0), 1.)
        self.assertFalse(self.refine(gray, mask=bars).any())

    def test_subordinate_glass_behind_strong_trusses(self):
        y, x = np.ogrid[:420, :530]
        pane = (x % 14 < 3) | (y % 18 < 3)
        beam = ((x+.45*y) % 115 < 16) | ((x-.45*y) % 115 < 16)
        frame = cv2.morphologyEx(beam.astype(np.float32), cv2.MORPH_GRADIENT,
                                 np.ones((3, 3), np.uint8))
        for sign in (-1, 1):
            gray = np.float32(np.where(beam, 130.-81*sign, 130.+14*sign*pane))
            gray = cv2.GaussianBlur(gray, (0, 0), 1.)
            unframed = self.refine(gray, sign).sum()
            limited = self.refine(gray, sign, straight=frame).sum()
            self.assertGreater(unframed, 4000)
            self.assertLess(limited, .4*unframed)
            for settings in (dict(detail=.96), dict(simplify=0.)):
                detailed = self.refine(gray, sign, straight=frame, **settings)
                self.assertGreater(detailed.sum(), .9*unframed)

    def test_many_straight_lines_without_broad_contrast_keep_the_grid(self):
        bars = ((self.x+self.y) % 24 < 3) | ((self.x-self.y) % 24 < 3)
        gray = cv2.GaussianBlur(np.float32(100-13*bars), (0, 0), 1.)
        np.testing.assert_array_equal(self.refine(gray),
                                      self.refine(gray, straight=bars.astype(np.float32)))

    def test_noise_gradients_and_solitary_ridges_are_unchanged(self):
        rng = np.random.default_rng(123)
        for sigma in (4, 9, 16, 21, 33):
            noise = rng.normal(120., sigma, (300, 400)).astype(np.float32)
            self.assertFalse(self.refine(cv2.GaussianBlur(noise, (0, 0), 1.)).any())
        for field in (120.+15*(abs(self.y-self.x) < 2), 160.+.2*self.x+0*self.y,
                      np.full((10, 310), 125.)):
            self.assertFalse(self.refine(np.float32(field)).any())
