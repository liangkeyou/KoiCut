"""Source-independent checks for full-length figures and group photographs."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from koicut.converters import face, people, portrait, subject, get_converter
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting


def head(x):
    marks = np.array([[x+13, 35], [x+37, 35], [x+25, 45],
                      [x+16, 55], [x+34, 55]], np.float32)
    return face.Face((float(x), 12., 50., 58.), marks, .96)


def scene():
    rgb = np.full((210, 300, 3), 230, np.uint8)
    matte = np.zeros(rgb.shape[:2], np.float32)
    for x, light in ((40, 108), (205, 208)):
        matte[10:200, x-11:x+60] = 1
        rgb[12:70, x:x+50] = light
        rgb[33:38, x+8:x+17] = light-86
        rgb[33:38, x+32:x+42] = light-86
        rgb[54:56, x+16:x+33] = light-66
        rgb[70:141, x-10:x+60] = 86
        rgb[95:112, x:x+50] = 125
        rgb[140:199, x:x+16] = 20
        rgb[140:199, x+32:x+48] = 20
    rgb[:, 138:155] = 5
    return rgb, matte


class PeopleTests(unittest.TestCase):
    def setUp(self):
        self.rgb, self.alpha = scene()
        self.detect = self.enterContext(patch.object(face, "locate_group", return_value=(head(40), head(205))))
        self.segment = self.enterContext(patch.object(subject, "group_foreground", return_value=self.alpha))

    def convert(self, **kw):
        settings = dict(polarity="auto", preset="studio", denoise=2, trace_limit=0)
        settings.update(kw)
        return prepare(self.rgb, converter="people", **settings)

    def test_separate_exposures_and_both_figures(self):
        self.assertIs(get_converter("people"), people.convert)
        original = self.rgb.copy()
        with patch.object(portrait, "convert", side_effect=AssertionError), \
                patch.object(face, "locate", side_effect=AssertionError):
            work = self.convert()
        self.assertEqual(work.params["converter_info"], {"focus": "group", "faces": 2, "segmented": True})
        mask = work.masks["均衡"]
        for x in (40, 205):
            self.assertTrue(mask[35, x+13])
            self.assertTrue(mask[35, x+37])
            self.assertTrue(mask[165, x+8])
            self.assertTrue(mask[165, x+40])
            self.assertFalse(mask[165, x+24])
        self.assertFalse(mask[:, 142:150].any())
        np.testing.assert_array_equal(self.rgb, original)

    def test_emphasis_keeps_other_people_and_can_recover_a_detail(self):
        plain = self.convert()
        work = self.convert(point=(.49, .45))
        self.assertEqual(work.params["point"], (.49, .45))
        self.assertEqual(work.params["converter_info"]["focus"], "manual")
        self.assertTrue(work.masks["均衡"][94, 147])
        for x in (40, 205):
            np.testing.assert_array_equal(plain.masks["均衡"][:, x:x+50], work.masks["均衡"][:, x:x+50])

    def test_background_zero_and_missing_segmentation_keep_environment(self):
        self.detect.return_value = ()
        a = self.convert(background=0)
        self.segment.assert_not_called()
        self.segment.return_value = None
        b = self.convert()
        self.assertTrue(b.masks["均衡"][110, 147])
        self.assertFalse(b.params["converter_info"]["segmented"])
        self.assertEqual(b.params["converter_info"]["faces"], 0)
        np.testing.assert_array_equal(a.masks["均衡"], b.masks["均衡"])

    def test_uniform_image_does_not_draw_a_body_from_a_mask(self):
        self.rgb.fill(150)
        for mask in self.convert().masks.values():
            self.assertFalse(mask.any())

    def test_layers_and_presets(self):
        for polarity in ("positive", "negative", "hybrid"):
            work = self.convert(polarity=polarity, trace_limit=5, stroke=1, smart_width=1)
            self.assertEqual(len(work.masks), 6)
            np.testing.assert_array_equal(work.masks["自定义"], work.masks["均衡"])
            self.assertIsNot(work.masks["自定义"], work.masks["均衡"])
            self.assertEqual(work.cuts is not None, polarity == "hybrid")
            for m in work.masks.values():
                self.assertEqual(m.shape, self.rgb.shape[:2])
                self.assertEqual(m.dtype, bool)
                self.assertTrue((m[work.lines] == (polarity != "negative")).all())
                if work.cuts is not None:
                    self.assertFalse(m[work.cuts].any())
        self.assertEqual(len(self.convert(preset="classic").masks), 3)

    def test_unsupported_options_and_cancellation(self):
        for kw in (dict(mode="scan"), dict(guide=self.rgb), dict(point=(1.1, .2)), dict(background=-1)):
            with self.assertRaises(ValueError):
                self.convert(**kw)
        self.detect.assert_not_called()

        def cancel(percent, message):
            if percent == 36:
                raise Cancelled()
        with reporting(cancel), self.assertRaises(Cancelled):
            self.convert()


class GroupDetectionTests(unittest.TestCase):
    def test_two_scales_keep_each_face_once(self):
        with patch.object(face, "_detector"), patch.object(
                face, "_detect", side_effect=[[head(40)], [head(41), head(205)]]):
            found = face.locate_group(scene()[0])
        self.assertEqual(len(found), 2)

    def test_missing_models_and_tiny_image(self):
        rgb = scene()[0]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        with patch.object(face, "_detector", side_effect=OSError), \
                patch.object(subject, "_confidence", side_effect=OSError):
            self.assertIsNone(subject.group_foreground(rgb, gray))
            self.assertEqual(face.locate_group(rgb), ())
            self.assertEqual(prepare(rgb[:1, :1], converter="people").lines.shape, (1, 1))

    def test_side_views_restore_people_missed_in_panorama(self):
        rgb = np.zeros((220, 760, 3), np.uint8)
        gray = np.zeros(rgb.shape[:2], np.float32)
        def confidence(image):
            return np.full((192, 192), float(image.shape[1] < 300), np.float32)
        with patch.object(subject, "_confidence", side_effect=confidence):
            alpha = subject.group_foreground(rgb, gray)
        self.assertGreater(alpha.min(), .9)
        with patch.object(subject, "_confidence", return_value=np.zeros((192, 192), np.float32)):
            self.assertIsNone(subject.group_foreground(rgb, gray))

    def test_between_legs_require_both_colour_and_confidence_valley(self):
        rgb = np.full((160, 160, 3), 15, np.uint8)
        alpha = np.zeros(rgb.shape[:2], np.float32)
        alpha[:, 64:97] = 1.
        alpha[:, 76:85] = .7
        rgb[80:, 76:85] = 180
        result = subject._gaps(rgb, alpha)
        self.assertLess(result[40, 80], .1)
        self.assertAlmostEqual(result[120, 80], .7)
        self.assertEqual(result[40, 70], 1.)
