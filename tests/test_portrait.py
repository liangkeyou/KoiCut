"""Local portrait regression fixtures, independent of any external photograph."""
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from koicut.converters import PHOTO_CATEGORIES, face, subject, get_converter
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting
from koicut.storage import export_bundle, paper


def fixture():
    # A lighting ramp, a pair of dark bars, a small white glint and a busy margin.
    rgb = np.empty((210, 260, 3), np.uint8)
    rgb[:] = np.linspace(82, 200, 260).astype(np.uint8)[None, :, None]
    rgb[71:82, 70:102] = 20
    rgb[71:82, 160:190] = 28
    rgb[74:79, 80:85] = 254
    rgb[141:149, 98:162] = 46
    rgb[:, 2:52:7] = 14
    return rgb


def picked():
    return face.Face((55., 23., 150., 161.),
                     np.array([[86, 76], [175, 77], [130, 114], [98, 145], [162, 145]], np.float32),
                     .93)


class PortraitTests(unittest.TestCase):
    def setUp(self):
        self.rgb = fixture()
        self.locate = self.enterContext(patch.object(face, "locate", return_value=picked()))
        matte = np.zeros((192, 192), np.float32)
        matte[:, 45:155] = 1
        self.enterContext(patch.object(subject, "_confidence", return_value=matte))

    def run_photo(self, **kw):
        return prepare(self.rgb, **dict(dict(converter="portrait", polarity="auto",
                                            preset="studio", denoise=2), **kw))

    def test_independent_path_and_only_implemented_choices(self):
        self.assertEqual(set(PHOTO_CATEGORIES),
                         {"portrait", "people", "nature", "architecture", "auto", "mixed"})
        for name in PHOTO_CATEGORIES:
            self.assertTrue(callable(get_converter(name)))
        with patch("koicut.converters.illustration._automatic", side_effect=AssertionError):
            w = self.run_photo()
        self.assertEqual(w.params["converter_info"], {"focus": "auto", "segmented": True})
        self.assertNotIn("screen_pitch", w.params)
        mask = w.masks["均衡"]
        self.assertTrue(mask[77, 94])
        self.assertTrue(mask[77, 175])
        self.assertFalse(mask[76, 82])
        self.assertFalse(mask[:, :40].any())
        self.assertTrue(self.run_photo(background=0).masks["均衡"][:, :40].any())

    def test_flat_light_cannot_generate_features_from_weights(self):
        self.rgb.fill(170)
        for m in self.run_photo().masks.values():
            self.assertFalse(m.any())

    def test_missing_models_use_local_manual_or_central_fallback(self):
        self.locate.return_value = None
        with patch.object(subject, "_confidence", side_effect=OSError):
            auto = self.run_photo()
            manual = self.run_photo(point=(.25, .36), polarity="positive")
        self.assertEqual(auto.params["converter_info"], {"focus": "fallback", "segmented": False})
        self.assertEqual(manual.params["converter_info"]["focus"], "manual")
        self.assertEqual(manual.params["point"], (.25, .36))
        self.assertFalse(np.array_equal(auto.masks["均衡"], manual.masks["均衡"]))

    def test_click_and_bias_controls(self):
        plain = self.run_photo(point=(.3, .4))
        self.locate.assert_called_once_with(self.rgb, (.3, .4))
        self.assertEqual(plain.params["converter_info"]["focus"], "picked")
        adjusted = self.run_photo(bias=15, point=(.3, .4))
        for name in plain.masks:
            if name == "自定义":
                self.assertGreater(adjusted.masks[name].sum(), plain.masks[name].sum())
            else:
                np.testing.assert_array_equal(plain.masks[name], adjusted.masks[name])
        np.testing.assert_array_equal(plain.masks["自定义"], plain.masks["均衡"])

    def test_layers_and_common_emphasis_across_techniques(self):
        snapshot = self.rgb.copy()
        for technique, stroke in [("positive", -1), ("negative", 1), ("hybrid", 0)]:
            with self.subTest(mode=technique), TemporaryDirectory() as tmp:
                w = self.run_photo(polarity=technique, stroke=stroke, smart_width=2)
                self.assertEqual(w.params["technique"], technique)
                self.assertIsNotNone(w.emphasis)
                for m in w.masks.values():
                    self.assertTrue(np.all(m[w.lines] == (technique != "negative")))
                    if w.cuts is not None:
                        self.assertFalse(m[w.cuts].any())
                overlay, report = w.check("均衡", 210, 0)
                d = export_bundle(tmp, w.lines, w.masks, "均衡", overlay, report,
                                  cuts=w.cuts, zones=w.zones, restored=w.restored,
                                  emphasis=w.emphasis, deferred=w.deferred)
                result = Image.new("RGBA", self.rgb.shape[1::-1],
                                   "black" if report["negative"] else "white")
                for layer in ("03_*", "02_*", "02b_*"):
                    for path in d.glob(layer+".png"):
                        with Image.open(path) as p:
                            result.alpha_composite(p)
                np.testing.assert_array_equal(result.convert("L"), paper(w.masks["均衡"]))
        np.testing.assert_array_equal(snapshot, self.rgb)

    def test_no_implicit_scan_or_unknown_mode(self):
        for args in (dict(mode="scan"), dict(guide=self.rgb), dict(mode="invalid"),
                     dict(detail=101), dict(point=(-.1, .5)), dict(background=110)):
            with self.subTest(args=list(args)), self.assertRaises(ValueError):
                self.run_photo(**args)
        self.locate.assert_not_called()

    def test_cancel_before_projection(self):
        def cancel(percent, _):
            if percent == 45:
                raise Cancelled()
        with reporting(cancel), self.assertRaises(Cancelled):
            self.run_photo()


class SubjectTests(unittest.TestCase):
    def test_local_network_inference(self):
        subject.self_test()

    def test_missing_subject_at_selected_point_disables_cutout(self):
        rgb = fixture()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        with patch.object(subject, "_confidence", return_value=np.zeros((192, 192), np.float32)):
            self.assertIsNone(subject.foreground(rgb, gray, (110, 93)))
