"""Portrait side subject handling. All geometry is synthetic."""
import unittest
from unittest.mock import patch

import numpy as np

from koicut.converters import face, separation


def candidate(box, score=.90):
    return face.Face(tuple(map(float, box)), np.zeros((5, 2), np.float32), score)


class SideFaceTests(unittest.TestCase):
    def select(self, rows, point=None):
        rgb = np.zeros((250, 430, 3), np.uint8)
        with patch.object(face, "_detector"), patch.object(face, "_detect", side_effect=rows):
            return face.locate(rgb, point)

    def test_weak_secondary_requires_two_passes_and_cannot_be_selected(self):
        primary = candidate((130, 60, 150, 176))
        weak = candidate((335, 62, 58, 79), .70)
        second = candidate((336, 61, 54, 82), .54)
        self.assertIsNone(self.select([[weak], [second]]))
        self.assertFalse(self.select([[primary, weak], []]).others)
        self.assertFalse(self.select([[primary, weak, second], []]).others)
        found = self.select([[primary, weak], [second]], (.84, .36))
        self.assertEqual(found.box, primary.box)
        self.assertEqual(len(found.others), 1)
        self.assertIs(found.others[0], weak)

    def test_duplicate_and_nested_detections_do_not_become_background(self):
        main = candidate((110, 45, 180, 183), .96)
        twin = candidate((115, 42, 178, 179))
        inner = candidate((135, 88, 65, 85))
        side = candidate((318, 44, 70, 90), .87)
        copy = candidate((314, 48, 70, 90), .83)
        found = self.select([[main, side], [inner, twin, copy]])
        self.assertEqual(found.box, main.box)
        self.assertEqual([f.box for f in found.others], [side.box])

    def test_user_pick_can_reverse_the_foreground(self):
        middle = candidate((138, 32, 158, 185))
        smaller = candidate((36, 56, 71, 80))
        found = self.select([[middle, smaller], []], (.16, .38))
        self.assertEqual(found.box, smaller.box)
        self.assertIs(found.others[0], middle)


class SeparationTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((320, 400, 3), 170, np.uint8)
        self.alpha = np.ones((320, 400), np.float32)
        self.rgb[:, 295:] = (42, 90, 130)
        self.alpha[:, 295:] = .80
        self.box = (107., 39., 186., 225.)
        self.points = np.array([[151, 117], [254, 116], [204, 161],
                                [166, 215], [235, 217]], np.float32)
        self.other = candidate((296, 94, 76, 108))

    def run_model(self, strength=.55, faces=None, ratio=1.):
        others = (self.other,) if faces is None else faces
        return separation.refine(self.rgb, self.alpha, self.box, self.points,
                                 strength, others, ratio)

    def test_only_background_changes_when_foreground_and_background_touch(self):
        original = self.alpha.copy()
        rgb = self.rgb.copy()
        weights = self.run_model()
        self.assertEqual(weights.dtype, np.float32)
        self.assertTrue(np.isfinite(weights).all())
        self.assertLess(weights[130:170, 315:363].max(), .05)
        self.assertEqual(weights[:, 0:280].min(), 1.)
        self.assertTrue(((weights >= 0) & (weights <= self.alpha)).all())
        np.testing.assert_array_equal(self.rgb, rgb)
        np.testing.assert_array_equal(original, self.alpha)

    def test_right_and_left_echoes_are_symmetric(self):
        right = self.run_model()
        self.rgb = self.rgb[:, ::-1]
        self.alpha = self.alpha[:, ::-1]
        self.points[:, 0] = 399-self.points[:, 0]
        self.box = (106., 39., 186., 225.)
        left = self.run_model(faces=[candidate((27, 94, 76, 108))])
        self.assertLess(left[130:170, 36:84].max(), .05)
        np.testing.assert_allclose(right[110:175, 0:272], left[:, ::-1][110:175, 0:272])

    def test_projection_and_control_strength(self):
        strong = self.run_model()
        low = self.run_model(.08)
        scaled = self.run_model(faces=[candidate((592, 188, 152, 216))], ratio=.5)
        np.testing.assert_array_equal(strong, scaled)
        self.assertTrue((low >= strong).all())
        self.assertGreater(float(low[143, 349]), float(strong[143, 349]))
        self.assertIs(self.run_model(0), self.alpha)

    def test_no_detection_or_redundant_mask_is_an_exact_noop(self):
        self.assertIs(self.run_model(faces=[]), self.alpha)
        self.assertIs(self.run_model(faces=[candidate(self.box)]), self.alpha)
        self.alpha[:, 296:] = .06
        self.assertIs(self.run_model(), self.alpha)
        self.points = None
        self.assertIs(self.run_model(), self.alpha)
        self.alpha = None
        self.assertIsNone(self.run_model())

    def test_cropped_secondary_and_overlapping_foreground_landmarks(self):
        self.points[1, 0] = 281
        weights = self.run_model(faces=[candidate((260, 28, 115, 182)),
                                        candidate((380, 130, 20, 60))])
        self.assertTrue((weights[:, :282] == 1).all())
        self.assertLess(weights[159, 390], .05)
