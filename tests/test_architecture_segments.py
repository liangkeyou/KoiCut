"""Geometry must follow real facade edges without completing missing objects."""
import unittest

import cv2
import numpy as np

from koicut.converters import segments


class ArchitectureSegmentTests(unittest.TestCase):
    def test_low_contrast_edges_in_perspective(self):
        y, x = np.indices((420, 640))
        top = 30.+.25*x
        base = 360.-.13*x
        source = np.float32(126.+9.*((y > top) & (y < base)))
        for scale in (.48, 1., 1.42):
            with self.subTest(scale=scale):
                gray = cv2.GaussianBlur(source, (0, 0), scale*1.14)
                original = gray.copy()
                result = segments.strength(gray, scale, .5)
                self.assertEqual(result.dtype, np.float32)
                self.assertEqual(result.shape, gray.shape)
                self.assertGreaterEqual(result.min(), 0.)
                self.assertLessEqual(result.max(), 1.)
                np.testing.assert_array_equal(gray, original)
                for edge in (top, base):
                    coverage = ((result > .45) & (np.abs(y-edge) < 3.)).any(axis=0)
                    self.assertGreater(coverage.mean(), .96)
                self.assertFalse(result[210:240].any())
                self.assertTrue(((result > 0) & (result < .45)).any())

    def test_do_not_extend_over_an_occluder(self):
        gray = np.full((300, 540), 184., np.float32)
        gray[58:251, 260:274] = 35.
        gray[137:172] = 184.
        support = segments.strength(cv2.GaussianBlur(gray, (0, 0), 1.14), 1., .5)
        self.assertGreater(support[66:126, 257:263].max(axis=1).mean(), .75)
        self.assertGreater(support[182:240, 271:277].max(axis=1).mean(), .75)
        self.assertFalse(support[145:164].any())
        self.assertFalse(support[:46].any() or support[261:].any())

    def test_grain_shading_and_small_inputs_do_not_form_facades(self):
        rng = np.random.default_rng(44)
        ramp = np.broadcast_to(np.linspace(34, 212, 440), (320, 440))
        noise = np.float32(rng.normal(145., 30., ramp.shape))
        for source in (np.zeros((1, 144)), np.full((440, 1), 85), ramp,
                       cv2.GaussianBlur(noise, (0, 0), 1.14)):
            with self.subTest(shape=source.shape):
                result = segments.strength(np.float32(source), 1., .5)
                self.assertLess((result > .35).mean(), .001)

    def test_repeated_courses_are_weaker_than_an_isolated_ledge(self):
        y = np.indices((360, 480))[0]
        def strength(mask):
            image = np.float32(140.-60.*mask)
            return segments.strength(cv2.GaussianBlur(image, (0, 0), 1.14), 1., .5)
        ledge = strength((y >= 140) & (y < 142))
        courses = strength(y % 10 < 2)
        self.assertGreater(ledge.max(), .8)
        self.assertLess(courses[50:-50, 50:-50].max(), .45)
