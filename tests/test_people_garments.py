"""Synthetic regressions for low-light group scenes."""
import unittest

import numpy as np

from koicut.converters import garments
from koicut.progress import Cancelled, reporting


class GarmentTests(unittest.TestCase):
    def setUp(self):
        self.alpha = np.zeros((96, 170), np.float32)
        self.alpha[:, 54:116] = .98
        self.alpha[:, 79:91] = .67
        self.rgb = np.full((*self.alpha.shape, 3), (14, 8, 87), np.uint8)
        self.rgb[:, 54:79] = (215, 175, 124)
        self.rgb[:, 91:116] = (182, 133, 114)
        self.tone = np.full_like(self.alpha, -58)
        self.local = np.zeros_like(self.alpha)
        self.edge = np.zeros_like(self.alpha)

    def refine(self):
        return garments.refine(self.rgb, self.alpha, self.tone, self.local, self.edge, 42.)

    def test_background_gap_across_a_lighting_gradient(self):
        self.rgb[:, 79:91] = (10, 6, 64)
        rgb, alpha = self.rgb.copy(), self.alpha.copy()
        cleaned = self.refine()
        np.testing.assert_array_equal(rgb, self.rgb)
        np.testing.assert_array_equal(alpha, self.alpha)
        self.assertEqual(cleaned.dtype, np.float32)
        self.assertTrue(((cleaned >= 0) & (cleaned <= self.alpha)).all())
        self.assertLess(cleaned[45, 85], .15)
        self.assertGreater(cleaned[45, 65], .96)
        self.assertGreater(cleaned[45, 100], .96)

    def test_fabric_different_hue_and_uniform_confidence_are_protected(self):
        self.rgb[:, 79:91] = (75, 17, 10)
        self.assertAlmostEqual(self.refine()[45, 85], .67)
        self.rgb[:, 79:91] = (14, 8, 87)
        self.alpha[:, 54:116] = .83
        self.assertAlmostEqual(self.refine()[45, 85], .83)

    def test_one_sided_transition_does_not_make_a_gap(self):
        self.alpha[:, 91:] = 0.
        self.rgb[:, 91:] = (14, 8, 87)
        self.assertAlmostEqual(self.refine()[45, 85], .67)

    def test_uniform_input_cannot_imprint_the_matte(self):
        self.rgb.fill(25)
        np.testing.assert_array_equal(self.refine(), self.alpha)
        self.assertTrue((self.tone == -58).all())
        self.assertFalse(self.local.any() or self.edge.any())

    def test_highlight_requires_length_and_foreground_support(self):
        self.rgb.fill(19)
        self.rgb[:, 64:68] = 42
        self.rgb[:, 31:35] = 42
        self.rgb[71:73, 104:106] = 42
        self.refine()
        self.assertGreater(self.tone[30, 66], -22)
        self.assertGreater(self.local[30, 66], 0.)
        self.assertGreater(self.edge[30, 66], 0.)
        self.assertEqual(self.tone[30, 33], -58)
        self.assertEqual(self.tone[72, 105], -58)

    def test_cancel_before_in_place_changes(self):
        def cancel(percent, message):
            raise Cancelled()

        with reporting(cancel), self.assertRaises(Cancelled):
            self.refine()
        self.assertTrue((self.tone == -58).all())
