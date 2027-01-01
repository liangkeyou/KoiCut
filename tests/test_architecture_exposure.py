"""Regression cases for the architecture night/day blend."""
import unittest

import cv2
import numpy as np

from koicut.converters import night


class ExposureTests(unittest.TestCase):
    def weight(self, rgb):
        original = rgb.copy()
        y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(y.astype(np.float32), (0, 0), .75)
        result = night.exposure(rgb, gray)
        np.testing.assert_array_equal(rgb, original)
        self.assertTrue(0. <= result <= 1.)
        return result

    def test_shaded_courtyard_surrounding_a_sunlit_wall(self):
        rng = np.random.default_rng(73)
        for h, w in ((310, 500), (470, 390)):
            rgb = rng.integers(8, 61, (h, w, 3), dtype=np.uint8)
            rgb[:h//3, :, 1] += 27
            rgb[h//3:2*h//3, w//3:2*w//3] = (182, 168, 162)
            rgb[h//3:2*h//3, w//2:w//2+8] = 32
            rgb[h//2:2*h//3, w//3:w//2] = 246
            self.assertEqual(self.weight(rgb), 0.)

    def test_small_bright_window_does_not_make_a_skyline(self):
        rgb = np.full((320, 480, 3), 32, np.uint8)
        rgb[125:185, 180:270] = 220
        self.assertEqual(self.weight(rgb), 0.)

    def test_lamps_over_a_bright_pavement_at_night(self):
        rgb = np.full((310, 480, 3), (38, 52, 79), np.uint8)
        rgb[130:] = (144, 106, 86)
        for column in range(0, 460, 38):
            rgb[100:180, column:column+16] = (201, 166, 95)
            rgb[140:162, column:column+9] = 250
        self.assertGreater(self.weight(rgb), .85)
        rgb[:80] = (191, 156, 126)
        self.assertEqual(self.weight(rgb), 0.)

    def test_neon_works_with_lifted_shadows_but_not_daylight(self):
        for offset in (0, 1, 2):
            rgb = np.full((360, 480, 3), 94, np.uint8)
            rgb[240:] = 52
            for x in range(offset, 400, 32):
                rgb[45:190, x:x+5] = (255, 228, 16)
                rgb[45:190, x+11:x+17] = (79, 221, 255)
            self.assertGreater(self.weight(rgb), .7)
            rgb[:96] = (144, 157, 178)
            self.assertEqual(self.weight(rgb), 0.)

    def test_dark_window_grid_without_visible_sky(self):
        rng = np.random.default_rng(37)
        rgb = rng.integers(8, 74, (380, 420, 3), dtype=np.uint8)
        for x in range(0, 386, 43):
            for y in range(0, 362, 32):
                rgb[y:y+10, x:x+12] = 200
        self.assertGreater(self.weight(rgb), .85)
