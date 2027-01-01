"""Independent shape and contrast tests for group silhouette recovery."""
import unittest

import cv2
import numpy as np

from koicut.converters import equipment
from koicut.progress import Cancelled, reporting


def fixture(end=(140, 149), width=7, bright=False):
    rgb = np.full((240, 240, 3), 32 if bright else 213, np.uint8)
    cv2.line(rgb, (70, 70), end, (213 if bright else 32,)*3, width)
    alpha = np.zeros(rgb.shape[:2], np.float32)
    cv2.line(alpha, (70, 70), end, .22, 24)
    cv2.circle(alpha, (70, 70), 34, .54, -1)
    cv2.circle(alpha, (70, 70), 18, .91, -1)
    return rgb, alpha


class EquipmentTests(unittest.TestCase):
    def test_bright_dark_thin_and_broad_extensions(self):
        for end, width in [((70, 167), 3), ((165, 70), 3), ((140, 149), 7), ((70, 167), 13)]:
            for bright in (True, False):
                with self.subTest(end=end, width=width, bright=bright):
                    rgb, alpha = fixture(end, width, bright)
                    image, old = rgb.copy(), alpha.copy()
                    new = equipment.recover(rgb, alpha, 32.)
                    self.assertEqual(new.dtype, np.float32)
                    self.assertTrue((new >= old).all())
                    self.assertTrue((new <= np.maximum(.55, old)).all())
                    np.testing.assert_array_equal(old, alpha)
                    np.testing.assert_array_equal(image, rgb)
                    x, y = np.rint(np.array([70, 70])*.25 + np.array(end)*.75).astype(int)
                    self.assertGreater(new[y, x], .43)

    def test_flat_or_low_contrast_cannot_create_a_stroke(self):
        rgb, alpha = fixture()
        rgb[:] = 150
        cv2.line(rgb, (70, 70), (140, 149), (135,)*3, 8)
        np.testing.assert_array_equal(equipment.recover(rgb, alpha, 32), alpha)

    def test_detached_shaft_and_court_markings_remain_suppressed(self):
        rgb, alpha = fixture()
        rgb[:] = 180
        cv2.line(rgb, (117, 123), (150, 161), (30,)*3, 5)
        cv2.line(rgb, (0, 84), (239, 84), (35,)*3, 4)
        np.testing.assert_array_equal(equipment.recover(rgb, alpha, 32), alpha)

    def test_repeating_grid_and_weak_segmentation(self):
        rgb, alpha = fixture()
        rgb[:] = 200
        rgb[:, ::5] = 5
        rgb[::5, :] = 5
        np.testing.assert_array_equal(equipment.recover(rgb, alpha, 32), alpha)
        alpha.fill(.2)
        np.testing.assert_array_equal(equipment.recover(rgb, alpha, 32), alpha)

    def test_tiny_and_no_transition(self):
        rgb, alpha = fixture()
        self.assertEqual(equipment.recover(rgb[:2], alpha[:2], 32).shape, (2, 240))
        binary = (alpha > .4).astype(np.float32)
        np.testing.assert_array_equal(equipment.recover(rgb, binary, 32), binary)

    def test_cancellation_between_searches(self):
        def cancel(percent, label):
            raise Cancelled()

        with reporting(cancel), self.assertRaises(Cancelled):
            equipment.recover(*fixture(), 32)
