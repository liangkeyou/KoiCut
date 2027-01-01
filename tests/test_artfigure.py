"""Illustrated figure localization and source-only detail protection."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from koicut.converters import artfigure
from koicut.progress import Cancelled, reporting


def head(size=160, tone=(243, 204, 164), tilt=0, mouth=True):
    patch_rgb = np.full((180, 160, 3), 255, np.uint8)
    cv2.ellipse(patch_rgb, (80, 80), (60, 66), 0, 0, 360, (22, 20, 36), -1)
    cv2.ellipse(patch_rgb, (80, 80), (56, 63), 0, 0, 360, tone, -1)
    for x, y in [(57, 76-tilt), (103, 76+tilt)]:
        cv2.ellipse(patch_rgb, (x, y), (14, 21), 0, 0, 360, (28, 24, 38), -1)
        cv2.ellipse(patch_rgb, (x-2, y-4), (4, 6), 0, 0, 360, (238, 236, 246), -1)
    if mouth:
        cv2.ellipse(patch_rgb, (80, 104), (10, 8), 0, 0, 180, (67, 31, 22), 3)
    return cv2.resize(patch_rgb, (size, round(1.125*size)), interpolation=cv2.INTER_AREA)


class DrawnFeaturesTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(artfigure.face, "_detector", side_effect=OSError))
        self.enterContext(patch.object(artfigure.subject, "_confidence", return_value=None))
        self.options = SimpleNamespace(mode="balanced", detail=50, denoise=2)

    def test_drawn_eyes_without_models(self):
        for tone in [(242, 204, 162), (160, 102, 67), (229, 229, 229)]:
            for side in (96, 600):
                rgb = np.hstack([head(side, tone), head(side, tone, 3)])
                copy = rgb.copy()
                figure, features, count = artfigure.analyze(rgb)
                self.assertEqual(count, 2)
                for x in (57, 160+103):
                    where = round(side*76/160), round(side*x/160)
                    self.assertGreater(features[where], .75)
                    self.assertGreater(figure[where], .8)
                for layer in (figure, features):
                    self.assertEqual(layer.shape, rgb.shape[:2])
                    self.assertEqual(layer.dtype, np.float32)
                    self.assertTrue(((layer >= 0) & (layer <= 1)).all())
                np.testing.assert_array_equal(rgb, copy)

    def test_facade_and_pattern_rejected(self):
        rgb = np.full((290, 450, 3), (208, 181, 156), np.uint8)
        for y in range(10, 270, 35):
            for x in range(10, 440, 24):
                rgb[y:y+18, x:x+12] = 30
        for sample in (rgb, head(mouth=False)):
            figure, features, count = artfigure.analyze(sample)
            self.assertEqual(count, 0)
            self.assertFalse(figure.any())
            self.assertFalse(features.any())

    def test_manual_focus_reinforces_only_existing_detail(self):
        rgb = np.full((180, 280, 3), 144, np.uint8)
        figure, features, count = artfigure.analyze(rgb, (.25, .5))
        self.assertEqual(count, 0)
        self.assertGreater(features[90, 70], .8)
        self.assertFalse(artfigure.detail_delta(rgb, figure, features, self.options).any())
        rgb[80:100, 65] = 119
        rgb[80:100, 76] = 165
        rgb[80:100, 240] = 113
        copy = rgb.copy()
        delta = artfigure.detail_delta(rgb, figure, features, self.options)
        self.assertEqual(delta.dtype, np.float32)
        self.assertLess(delta[90, 65], -3.)
        self.assertGreater(delta[90, 76], 3.)
        self.assertEqual(delta[90, 240], 0.)
        self.assertLessEqual(np.abs(delta).max(), 30.)
        np.testing.assert_array_equal(rgb, copy)

    def test_one_sided_tone_step_is_not_a_crease(self):
        rgb = np.full((145, 280, 3), 224, np.uint8)
        rgb[:, 140:] = 35
        figure, features, _ = artfigure.analyze(rgb, (.5, .5))
        delta = artfigure.detail_delta(rgb, figure, features, self.options)
        self.assertFalse(delta.any())

    def test_cancel_and_small_inputs(self):
        def cancelled(*_):
            raise Cancelled()

        with reporting(cancelled), self.assertRaises(Cancelled):
            artfigure.analyze(head())
        for h, w in ((1, 45), (52, 1), (20, 2304)):
            rgb = np.zeros((h, w, 3), np.uint8)
            figure, features, count = artfigure.analyze(rgb)
            self.assertEqual(count, 0)
            self.assertEqual(figure.shape, (h, w))
            self.assertFalse(features.any())

    def test_tilted_eyes_above_an_open_unbounded_cheek(self):
        # Hair and a neckline need not enclose the cheek in one warm cell.
        rgb = np.full((360, 390, 3), (250, 217, 193), np.uint8)
        for x, y in [(116, 167), (266, 135)]:
            cv2.ellipse(rgb, (x, y), (29, 29), 0, 0, 360, (18, 25, 65), -1)
            cv2.circle(rgb, (x, y+15), 13, (61, 170, 220), -1)
            cv2.circle(rgb, (x+15, y-6), 8, (255, 255, 255), -1)
        cv2.line(rgb, (191, 236), (228, 228), (135, 80, 60), 5)
        self.assertEqual(artfigure.analyze_legacy(rgb)[2], 0)
        _, features, count = artfigure.analyze(rgb)
        self.assertEqual(count, 1)
        for x, y in [(116, 167), (266, 135), (218, 232)]:
            self.assertGreater(features[y, x], .8)

    def test_weight_moves_with_lower_face_without_painting_on_skin(self):
        rgb = head(300, tilt=4)
        figure, features, count = artfigure.analyze(rgb)
        _, previous, _ = artfigure.analyze_legacy(rgb)
        self.assertEqual(count, 1)
        self.assertGreater(features[206, 150], previous[206, 150])
        delta = artfigure.detail_delta(rgb, figure, features, self.options)
        self.assertEqual(delta[169, 150], 0.)

    def test_pale_single_stroke_and_repeating_strands(self):
        rgb = np.full((170, 190, 3), 195, np.uint8)
        rgb[20:65, 84] = 173
        rgb[90:147, 30:160:2] = 174
        focus = np.ones(rgb.shape[:2], np.float32)
        current = artfigure.detail_delta(rgb, focus, focus, self.options)
        self.options.art_mode = "beta1"
        old = artfigure.detail_delta(rgb, focus, focus, self.options)
        self.assertLess(current[38, 84], old[38, 84])
        self.assertLess(abs(current[110, 90]), abs(old[110, 90]))
        self.assertEqual(current[40, 78], 0.)

    def test_eye_glint_with_a_mid_tone_surround(self):
        rgb = np.full((40, 48, 3), 112, np.uint8)
        rgb[17:22, 17:22] = 232
        solid = np.ones(rgb.shape[:2], bool)
        draft = SimpleNamespace(lines=solid.copy(), masks={"a": solid.copy()})
        focus = solid.view(np.uint8)
        self.assertEqual(artfigure.reopen_glints(rgb, focus, draft, legacy=True), 0)
        self.assertEqual(artfigure.reopen_glints(rgb, focus, draft), 1)
        self.assertFalse(draft.lines[17:22, 17:22].any())
        self.assertEqual(np.count_nonzero(~draft.masks["a"]), 25)

    def test_balanced_output_keeps_the_faint_source_stroke_once(self):
        from koicut.pipeline import prepare

        rgb = np.full((170, 190, 3), 195, np.uint8)
        rgb[70:101, 94] = 176
        old = prepare(rgb, art_mode="beta1", denoise=2, point=(.5, .5))
        new = prepare(rgb, art_mode="mixed", denoise=2, point=(.5, .5))
        self.assertFalse(old.lines.any())
        self.assertTrue(new.lines[75:96, 94].all())
        self.assertTrue(new.masks["均衡"][75:96, 94].all())
        self.assertFalse(new.lines[rgb[..., 0] == 195].any())
