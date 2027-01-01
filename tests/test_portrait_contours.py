"""Cheek silhouette repairs require agreement of colour, matte and existing ink."""
import unittest

import cv2
import numpy as np

from koicut.converters.contours import refine


class ContourTests(unittest.TestCase):
    def setUp(self):
        self.box = (60., 22., 180., 190.)
        self.landmarks = np.array([[111, 87], [189, 96], [150, 118],
                                   [114, 149], [186, 155]], np.float32)
        self.rgb = np.full((250, 300, 3), (20, 140, 140), np.uint8)
        # Strong colour transition with virtually identical luminance.
        self.rgb[:, 60:240] = (140, 79, 140)
        self.alpha = np.zeros(self.rgb.shape[:2], np.float32)
        self.alpha[:, 60:240] = 1.
        self.tone = np.full(self.alpha.shape, 75., np.float32)
        self.edge = np.zeros_like(self.tone)
        for x in (60, 240):
            self.tone[40:204, x-1:x+1] = -80.
            self.tone[103:134, x-1:x+1] = 75.

    def run_filter(self):
        refine(self.rgb, self.alpha, self.box, self.landmarks, self.tone, self.edge)

    def assert_unchanged(self):
        tone = self.tone.copy()
        self.run_filter()
        np.testing.assert_array_equal(self.tone, tone)
        self.assertFalse(self.edge.any())

    def test_both_boundaries_of_similar_luminance(self):
        gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.assertLessEqual(np.ptp(gray), 1)
        rgb = self.rgb.copy()
        alpha = self.alpha.copy()
        self.run_filter()
        for x in (60, 240):
            self.assertTrue((self.edge[103:134, x-2:x+2] < -45).any(axis=1).all())
        ink = self.tone < -22
        self.assertFalse(ink[:, 65:235].any())
        self.assertFalse(ink[:, :56].any())
        self.assertFalse(ink[:, 244:].any())
        self.assertEqual(cv2.connectedComponents(ink.view(np.uint8), connectivity=4)[0]-1, 2)
        np.testing.assert_array_equal(self.rgb, rgb)
        np.testing.assert_array_equal(self.alpha, alpha)

    def test_reverse_contrast_grayscale(self):
        for inside, outside in ((40, 210), (205, 50)):
            with self.subTest(inside=inside, outside=outside):
                self.rgb[:] = outside
                self.rgb[:, 60:240] = inside
                self.tone[103:134] = 75.
                self.run_filter()
                self.assertTrue((self.tone[103:134, 58:62] < -22).any(axis=1).all())

    def test_flat_image_cannot_draw_a_matte_border(self):
        self.rgb.fill(100)
        self.assert_unchanged()

    def test_matte_confirmation_is_required(self):
        self.alpha.fill(1.)
        self.assert_unchanged()
        self.alpha.fill(0.)
        self.assert_unchanged()

    def test_unanchored_candidate_cannot_create_islands(self):
        self.tone.fill(75)
        self.assert_unchanged()

    def test_intact_outline_is_not_thickened(self):
        for x in (60, 240):
            self.tone[103:134, x-1:x+1] = -75.
        self.assert_unchanged()

    def test_short_background_echo_removed_but_long_stripe_preserved(self):
        self.tone[110:115, 55] = -80.
        self.tone[:, 244] = -80.
        self.run_filter()
        self.assertTrue((self.tone[110:115, 55] > 0).all())
        self.assertTrue((self.tone[:, 244] == -80).all())

    def test_short_texture_edges_are_ignored(self):
        self.rgb.fill(80)
        self.rgb[101:104, 60:240] = 200
        self.assert_unchanged()

    def test_missing_landmarks_and_tiny_faces(self):
        self.landmarks = None
        self.assert_unchanged()
        self.landmarks = np.zeros((5, 2), np.float32)
        self.box = (50., 23., 10., 14.)
        self.assert_unchanged()

    def test_cropped_face_has_no_wraparound(self):
        self.box = (0., 22., 300., 190.)
        self.landmarks[[0, 3], 0] = 15
        self.landmarks[[1, 4], 0] = 286
        self.assert_unchanged()
