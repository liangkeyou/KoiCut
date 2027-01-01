"""Regression cases for photographic detail, independent of any named subject."""
import unittest
from unittest.mock import patch

import numpy as np

from koicut.converters import expression, face
from koicut.pipeline import prepare


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((225, 254, 3), 170, np.uint8)
        self.rgb[65:78, 59:106] = 47
        self.rgb[65:78, 148:192] = 39
        self.rgb[67:72, 76:81] = 78  # dim catchlight
        self.rgb[148:170, 76:173] = 16
        self.rgb[150:155, 90:159] = 47  # a dark lip above a real bright opening
        self.rgb[157:160, 88:136] = 245
        self.points = np.array([[80, 70], [169, 70], [125, 118], [76, 157], [174, 157]],
                               np.float32)
        self.box = (20., 5., 211., 205.)

    def convert(self):
        with patch.object(face, "locate", return_value=face.Face(self.box, self.points, .99)):
            return prepare(self.rgb, converter="portrait", polarity="auto", preset="studio",
                           denoise=2, background=0, repair=False)

    def test_dim_reflection_in_one_eye_no_new_glint_in_the_other(self):
        mask = self.convert().masks["均衡"]
        self.assertFalse(mask[68:71, 77:80].any())
        self.assertTrue(mask[66:77, 155:174].all())
        self.assertTrue(mask[72:76, 71:88].all())

    def test_dark_band_and_teeth_keep_opposite_polarity(self):
        mask = self.convert().masks["均衡"]
        self.assertTrue(mask[150:155, 96:153].all())
        self.assertFalse(mask[157:160, 90:135].any())

    def test_shadow_free_flat_patch_and_missing_or_invalid_landmarks(self):
        for points in (None, self.points, np.ones_like(self.points)):
            raw = np.full(self.rgb.shape[:2], 70, np.uint8)
            layers = [np.full(raw.shape, v, np.float32) for v in (-9, 3, 20)]
            expression.refine(raw, raw.astype(np.float32), self.box, points, *layers)
            for layer, expected in zip(layers, (-9, 3, 20)):
                self.assertTrue((layer == expected).all())

    def test_sloped_lip_axis_moves_shading_without_touching_nose_or_hair(self):
        self.points[3:] = [[82, 130], [162, 190]]
        raw = np.tile(np.arange(254, dtype=np.uint8), (225, 1))
        layers = [np.full(raw.shape, -60., np.float32) for _ in range(3)]
        expression.refine(raw, raw.astype(np.float32), self.box, self.points, *layers)
        for layer in layers:
            self.assertNotEqual(layer[139, 94], -60.)
            self.assertNotEqual(layer[181, 150], -60.)
            self.assertEqual(layer[139, 150], -60.)
            self.assertEqual(layer[118, 125], -60.)
            self.assertTrue((layer[:40] == -60.).all())

    def test_eyes_align_under_head_roll_and_crop(self):
        self.points[:2] = [[1, 2], [65, 66]]
        raw = np.tile(np.arange(254, dtype=np.uint8), (225, 1))
        layers = [np.full(raw.shape, -60., np.float32) for _ in range(3)]
        expression.refine(raw, raw.astype(np.float32), self.box, self.points, *layers)
        for layer in layers:
            self.assertNotEqual(layer[83, 82], -60.)
            self.assertEqual(layer[49, 82], -60.)
            self.assertTrue((layer[:, -20:] == -60.).all())
            self.assertTrue((layer[-8:] == -60.).all())
            self.assertTrue(np.isfinite(layer).all())

    def test_distant_or_collapsed_landmarks_do_not_spread_the_filter(self):
        raw = self.rgb[:, :, 0].copy()
        before = raw.copy()
        for scale in (.025, 1.):
            layers = [np.full(raw.shape, -60., np.float32) for _ in range(3)]
            box = tuple(v*scale for v in self.box)
            expression.refine(raw, raw.astype(np.float32), box, self.points[:]*.04, *layers)
            for layer in layers:
                self.assertTrue((layer == -60.).all())
        np.testing.assert_array_equal(raw, before)
