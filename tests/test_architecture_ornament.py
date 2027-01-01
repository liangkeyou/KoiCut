"""Architectural relief requires both local contrast and sustained shape."""
import unittest

import cv2
import numpy as np

from koicut.converters import ornament, scene


class OrnamentTests(unittest.TestCase):
    def render(self, gray, scale=1., simplify=.55):
        original = gray.copy()
        fields = [np.zeros_like(gray) for _ in range(3)]
        ornament.refine(gray, scale, np.zeros_like(gray), scene.directionality(gray, scale),
                        .5, np.full_like(gray, simplify), np.zeros_like(gray), *fields)
        np.testing.assert_array_equal(original, gray)
        return fields

    def test_relief_does_not_cross_occlusion(self):
        gray = np.full((160, 240), 222, np.float32)
        for x in range(25, 200, 18):
            cv2.line(gray, (x+18, 13), (x, 146), 199, 3)
        gray[68:94] = 222
        tone, _, edge = self.render(gray)
        self.assertGreater((tone[gray == 199] < -22).mean(), .94)
        self.assertFalse((edge[gray == 222] < 0).any())
        self.assertFalse(tone[68:94].any())

    def test_curved_highlights_in_shade(self):
        gray = np.full((260, 250), 26, np.float32)
        for radius in (50, 75, 100):
            cv2.circle(gray, (125, 130), radius, 49, 4)
        tone, local, edge = self.render(gray)
        for field in (tone, local, edge):
            self.assertGreater((field[gray == 49] > 0).mean(), .93)
            self.assertFalse((field[gray == 26] > 0).any())

    def test_noise_gradients_and_steps_are_not_ornaments(self):
        rng = np.random.default_rng(34)
        ramp = np.tile(np.linspace(25, 234, 420, dtype=np.float32), (360, 1))
        for scale in (.48, 1., 1.42):
            noisy = rng.normal(129, 24, ramp.shape).astype(np.float32)
            for src in (ramp, np.float32(ramp > 117)*230,
                        cv2.GaussianBlur(noisy, (0, 0), scale), ramp[:1]):
                tone, _, _ = self.render(src, scale)
                self.assertLess((tone != 0).mean(), .001)

    def test_full_detail_cannot_paint_a_flat_surface(self):
        g = np.full((102, 104), 207, np.float32)
        fields = [np.zeros_like(g) for _ in range(3)]
        ornament.refine(g, 1., np.zeros_like(g), np.ones_like(g), 1.,
                        np.zeros_like(g), np.ones_like(g), *fields)
        self.assertFalse(any(field.any() for field in fields))

    def test_simplification_can_suppress_faint_relief(self):
        gray = np.full((160, 210), 187, np.float32)
        gray[:, 60:64] -= 14
        enabled, _, _ = self.render(gray, simplify=.2)
        simplified, _, _ = self.render(gray, simplify=1.)
        self.assertTrue((enabled[:, 62] < 0).all())
        self.assertFalse(simplified.any())
