"""Synthetic checks for people occupying very little of a photograph."""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from koicut.converters import distant, people, subject
from koicut.progress import Cancelled, reporting


class DistantFigureTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((300, 420, 3), 160, np.uint8)
        self.rgb[112:188, 198:222] = 66
        self.field = np.zeros(self.rgb.shape[:2], np.float32)
        self.field[117:183, 202:218] = .52

    @staticmethod
    def predict(view):
        return cv2.resize(np.float32(view[:, :, 0] < 100), (192, 192))

    def test_corroborated_candidate_recovers_larger_silhouette(self):
        old = self.field.copy()
        closer = distant.recover(self.rgb, self.field, self.predict)
        self.assertGreater(closer[150, 210], .8)
        self.assertGreater(closer[150, 200], .65)
        self.assertFalse(closer[:, :195].any())
        np.testing.assert_array_equal(self.field, old)

    def test_unrelated_component_inside_crop_is_ignored(self):
        self.rgb[117:175, 234:245] = 56
        closer = distant.recover(self.rgb, self.field, self.predict)
        self.assertTrue(closer[150, 210] > .8)
        self.assertFalse(closer[:, 230:].any())

    def test_absence_and_unreliable_evidence_fall_back(self):
        for value in (None, np.full((192, 192), np.nan), np.zeros((192, 192), np.float32)):
            self.assertIsNone(distant.recover(self.rgb, self.field, Mock(return_value=value)))
        self.assertIsNone(distant.recover(self.rgb, self.field, Mock(side_effect=OSError)))
        self.field.fill(.33)
        predictor = Mock()
        self.assertIsNone(distant.recover(self.rgb, self.field, predictor))
        predictor.assert_not_called()

    def test_sparse_false_positive_cannot_erase_the_environment(self):
        self.rgb.fill(155)
        self.rgb[110:136, 198:219] = 65
        self.field.fill(0)
        self.field[110:136, 198:219] = .65
        self.assertIsNone(distant.recover(self.rgb, self.field, self.predict))

    def test_no_extra_pass_for_clear_foreground(self):
        prob = np.zeros((192, 192), np.float32)
        prob[22:175, 60:130] = .95
        with patch.object(subject, "_confidence", return_value=prob), \
                patch.object(distant, "recover", side_effect=AssertionError):
            self.assertIsNotNone(subject.group_foreground(self.rgb, self.rgb[:, :, 0].astype(np.float32)))

    def test_small_body_without_a_face_scales_the_detail_radius(self):
        self.assertLess(people._scale((), self.field), 20.)
        self.assertEqual(people._scale((), np.ones_like(self.field)), 45.)

    def test_confirmation_is_cancellable(self):
        def stop(percent, message):
            raise Cancelled()
        with reporting(stop), self.assertRaises(Cancelled):
            distant.recover(self.rgb, self.field, self.predict)
