import unittest

import cv2
import numpy as np

from koicut.converters import photo, water


class WaterTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:320, :448].astype(np.float32)
        self.gray = 80 + 12*np.cos(.76*y+.48*np.cos(x/6))
        self.sky = np.zeros_like(self.gray)
        self.scale = .65

    def test_requires_repeated_horizontal_changes(self):
        self.assertGreater(water._ripples(self.gray, self.sky, self.scale)[200:].mean(), .92)
        vertical = self.gray.T.copy()
        self.assertFalse(water._ripples(vertical, self.sky.T, self.scale).any())
        self.assertFalse(water._ripples(self.gray, self.sky+1, self.scale).any())
        step = np.where(np.arange(320)[:, None] < 200, 1., .18)*np.ones_like(self.gray)
        for base in [step*220, np.cumsum(step, axis=0)]:
            self.assertFalse(water._ripples(base.astype(np.float32), self.sky, self.scale).any())

    def apply(self, gray, scores, simplify=.55):
        near = photo.blur(gray, 5.3*self.scale)
        tone = scores.copy()
        water.refine(gray, near, self.sky, tone, scores.copy(), scores.copy(),
                     self.scale, .5, self.sky+simplify)
        return tone

    def test_simplification_reduces_short_ripples_without_flattening_waves(self):
        rng = np.random.default_rng(31)
        scores = self.gray-102+rng.normal(0, 6, self.gray.shape).astype(np.float32)
        loose = self.apply(self.gray, scores, 0)
        clean = self.apply(self.gray, scores, 1)
        def changes(a, axis):
            return np.count_nonzero(np.diff(a[200:] < -22, axis=axis))
        self.assertLess(changes(clean, 1), .4*changes(loose, 1))
        self.assertGreater(changes(clean, 0), .65*changes(loose, 0))
        np.testing.assert_array_equal(clean[:55], scores[:55])

    def test_dark_reflection_requires_an_observed_highlight(self):
        gray = self.gray.copy()
        gray[225:] = 80
        flat = np.full_like(gray, -72.)
        self.assertFalse((self.apply(gray, flat)[262:] > -22).any())
        gray[225:, 60:70] += 17
        gray[267:277, 130:305] += 17
        result = self.apply(cv2.GaussianBlur(gray, (0, 0), 1.), flat)
        self.assertGreater((result[269:275, 163:273] > -22).mean(), .8)
        self.assertFalse((result[260:, :108] > -22).any())

    def test_single_bank_does_not_get_a_bright_halo(self):
        gray = self.gray.copy()
        gray[225:270] = 80.
        gray[270:] = 105.
        result = self.apply(gray, np.full_like(gray, -72.))
        self.assertFalse((result[255:] > -22).any())

    @staticmethod
    def still_lake(h, w):
        values = np.random.default_rng(2).integers(25, 205, (10, 19)).astype(np.float32)
        bank = cv2.resize(values, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.vstack((bank, .3*bank[::-1]+7.))

    def test_dark_mirror_recovers_only_observed_light_below_bank(self):
        for h, w in [(160, 448), (240, 420), (360, 520)]:
            with self.subTest(height=h):
                near = photo.blur(self.still_lake(h, w), 5.3*self.scale)
                axis = water._mirror_axis(near)
                self.assertAlmostEqual(axis, .5, delta=.015)
                sky = np.zeros_like(near)
                tone = np.full_like(near, -60.)
                water._reflection(near, sky, tone, self.scale, .5, sky+.55, axis)
                self.assertTrue((tone[:h] == -60.).all())
                self.assertGreater((tone[h:] >= -22.).mean(), .08)
                self.assertFalse((tone[h:][near[h:] < 28.] >= -22.).any())

    def test_mirror_rejects_continuous_trunks_and_unrelated_background(self):
        trunks = np.tile(self.gray[:, 0], (360, 1))
        self.assertIsNone(water._mirror_axis(trunks))
        scene = self.still_lake(160, 448)
        scene[160:] = np.roll(scene[160:], 155, axis=1)
        self.assertIsNone(water._mirror_axis(scene))

    def test_false_mirror_cannot_light_a_uniform_surface(self):
        image = self.still_lake(160, 448)
        image[160:] = 35.
        tone = np.full_like(image, -70.)
        water._reflection(image, self.sky, tone, self.scale, .5, self.sky+.55, .5)
        self.assertTrue((tone == -70.).all())
