"""Spatial cues must apply to regions of an image, without altering its pixels."""
import unittest

import numpy as np

from koicut.converters import habitat


class HabitatTests(unittest.TestCase):
    def test_sky_grass_and_window_grid(self):
        y, x = np.ogrid[:360, :560]
        rgb = np.full((360, 560, 3), (132, 185, 242), np.uint8)
        rgb[140:] = (86, 123, 67)
        rgb[120:, 270:] = (207, 205, 200)
        grid = ((x-270) % 31 < 4) | ((y-120) % 27 < 4)
        rgb[grid & (x >= 270) & (y >= 120)] = 20
        before = rgb.copy()
        built, sky = habitat.analyze(rgb)
        np.testing.assert_array_equal(rgb, before)
        self.assertGreater(built[190:320, 330:530].mean(), .75)
        self.assertLess(built[220:, :160].mean(), .05)
        self.assertGreater(sky[:100].mean(), .85)
        self.assertLess(sky[180:].mean(), .02)
        self.assertGreater(np.count_nonzero((built > .1) & (built < .9)), 1000)

    def test_parallel_ripples_are_not_a_building(self):
        rgb = np.full((270, 450, 3), (141, 181, 225), np.uint8)
        rgb[130:] = (44, 102, 156)
        rgb[130::8] = 180
        built, sky = habitat.analyze(rgb)
        self.assertLess(built.mean(), .02)
        self.assertLess(sky[150:].mean(), .01)

    def test_scattered_lights_remain_local_at_night(self):
        rgb = np.full((300, 460, 3), 20, np.uint8)
        rgb[140:250:5, 50:180:6] = 240
        built, sky = habitat.analyze(rgb)
        self.assertGreater(built[160:230, 75:155].mean(), .55)
        self.assertLess(sky[160:230, 75:155].mean(), .1)
        self.assertLess(built[:, 280:].mean(), .02)

    def test_blank_frames_and_extreme_sizes(self):
        for h, w in ((1, 1), (6, 1240), (24, 24), (1111, 435)):
            rgb = np.full((h, w, 3), 160, np.uint8)
            for field in habitat.analyze(rgb):
                self.assertEqual(field.dtype, np.float32)
                self.assertEqual(field.shape, (h, w))
                self.assertFalse(field.any())
