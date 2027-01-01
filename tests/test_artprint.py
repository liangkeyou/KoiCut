"""Separating repeated printing screens from actual drawn objects."""
import unittest

import cv2
import numpy as np

from koicut.converters import artprint


class ScreenTests(unittest.TestCase):
    def setUp(self):
        y, x = np.ogrid[:474, :604]
        self.first = 14*np.cos(2*np.pi*(.281*x+.135*y))
        self.second = 15*np.sin(2*np.pi*(.281*y-.135*x))
        self.base = np.full((474, 604, 3), (177, 147, 110), np.uint8)
        cv2.line(self.base, (80, 138), (520, 98), (49, 42, 35), 6)

    def test_rotated_screen_in_flat_and_inked_areas(self):
        noisy = (self.base+(self.first+self.second)[..., None]).round().astype(np.uint8)
        original = noisy.copy()
        result = artprint.suppress(noisy)
        self.assertLess(np.abs(result[220:].astype(float)-self.base[220:]).mean(), 1.5)
        self.assertLess(result[118, 300].max(), 65)
        np.testing.assert_array_equal(noisy, original)

    def test_directional_hatching_or_local_decoration_alone_is_not_a_screen(self):
        for field in (self.first, (self.first+self.second)*(np.arange(604) < 86)):
            rgb = (self.base+field[..., None]).astype(np.uint8)
            self.assertIs(artprint.suppress(rgb), rgb)

    def test_low_noise_and_small_images_unchanged(self):
        rng = np.random.default_rng(152)
        for rgb in (self.base, self.base[:120], self.base+rng.integers(0, 9, self.base.shape, np.uint8)):
            self.assertIs(artprint.suppress(rgb), rgb)
