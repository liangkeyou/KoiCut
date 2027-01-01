import unittest

import numpy as np

from koicut.converters import lighting


class PortraitLightingTests(unittest.TestCase):
    def setUp(self):
        self.box = (20, 15, 160, 150)
        self.points = np.array([[60, 60], [140, 60], [100, 90],
                                [75, 130], [125, 130]], np.float32)
        self.gray = np.tile(np.linspace(65, 215, 200, dtype=np.float32), (180, 1))
        self.base = self.gray.copy()
        self.medium = np.zeros_like(self.gray)
        self.fine = np.zeros_like(self.gray)
        self.focus = np.ones_like(self.gray)
        self.features = np.zeros_like(self.gray)

    def balance(self, denoise=2):
        tone = np.full_like(self.gray, -30)
        lighting.balance(self.gray, self.base, self.medium, self.fine, 140., 1.,
                         self.box, self.points, self.focus, self.features, tone, denoise)
        return tone + 30

    def test_lifts_smooth_shade_within_face_only(self):
        self.focus[60:70] = .2
        gray = self.gray.copy()
        delta = self.balance()
        self.assertGreater(delta[90, 52], 8.)
        self.assertLessEqual(delta.max(), 26.)
        self.assertFalse(delta[:46].any())
        self.assertFalse(delta[60:70].any())
        self.assertFalse(delta[140:].any())
        self.assertFalse(delta[:, 115:].any())
        np.testing.assert_array_equal(self.gray, gray)

    def test_dark_features_deep_shadows_and_edges_are_protected(self):
        self.features[88, 50] = 1.
        self.fine[89, 50] = -40.
        self.medium[90, 50] = 35.
        self.gray[91, 50] = 32.
        delta = self.balance(denoise=0)
        self.assertFalse(delta[88:92, 50].any())
        self.assertGreater(delta[92, 50], 0.)

    def test_highlight_requires_local_negative_contrast(self):
        self.features[89:92, 150] = 1.
        self.medium[89:92, 150] = [-14., 0., 14.]
        delta = self.balance()
        self.assertLess(delta[89, 150], -4.)
        self.assertFalse(delta[90:92, 150].any())

    def test_clipped_or_flat_light_does_not_add_detail(self):
        for level in (0., 140., 255.):
            self.gray.fill(level)
            self.base.fill(level)
            self.assertFalse(self.balance().any())

    def test_skip_unsupported_detections(self):
        self.focus.fill(.29)
        self.assertFalse(self.balance().any())
        self.focus.fill(1.)
        self.points[1] = self.points[0]
        self.assertFalse(self.balance().any())
        self.points = None
        self.assertFalse(self.balance().any())

    def test_rotated_lower_boundary_and_clipped_crop(self):
        self.box = (0, 0, 160, 150)
        self.points[1, 1] = 100.
        delta = self.balance()
        self.assertEqual(delta[40, 52], 0.)
        self.assertGreater(delta[78, 50], 0.)
        self.assertEqual(delta[118, 50], 0.)
        self.assertFalse(delta[:, -3:].any())
        self.box = (0, 0, 47, 55)
        self.assertFalse(self.balance().any())
