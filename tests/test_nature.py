"""Scene conversion must depend only on the supplied pixels and settings."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from koicut.converters import SCHEMES, face, get_converter, illustration, nature, subject
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting


def scene():
    rng = np.random.default_rng(87)
    y, x = np.ogrid[:300, :460]
    ridge = 146-53*np.cos(x/69.)-23*np.sin(x/28.)
    field = np.where(y < ridge, 214.-x*.04, 91.+x*.12)
    field = np.where(y > 236, 160.+20*np.sin(y*1.5), field)
    field += rng.normal(0, 17, field.shape)*(y > ridge)
    return np.repeat(np.uint8(field)[:, :, None], 3, axis=2)


class NatureTests(unittest.TestCase):
    def setUp(self):
        self.rgb = scene()

    def convert(self, **changes):
        params = dict(converter="nature", polarity="auto", preset="studio",
                      denoise=2, trace_limit=0)
        params.update(changes)
        return prepare(self.rgb, **params)

    def test_independent_converter_and_unmodified_input(self):
        original = self.rgb.copy()
        self.assertIs(get_converter("nature"), nature.convert)
        with patch.object(illustration, "convert", side_effect=AssertionError), \
                patch.object(face, "_detector", side_effect=AssertionError), \
                patch.object(subject, "_confidence", side_effect=AssertionError):
            work = self.convert()
        np.testing.assert_array_equal(self.rgb, original)
        self.assertEqual(work.params["converter_info"], {"focus": "landscape"})
        self.assertIn("background", work.params)
        self.assertEqual(work.params["converter"], "nature")
        self.assertFalse(work.masks["均衡"][:30].any())
        self.assertGreater(work.masks["均衡"][190:230, :160].mean(), .68)

    def test_schemes_and_layer_contract(self):
        for technique in ("auto", "positive", "negative", "hybrid"):
            with self.subTest(technique=technique):
                work = self.convert(polarity=technique, trace_limit=6, smart_width=1)
                self.assertEqual(tuple(work.masks), SCHEMES["studio"])
                for layer in work.masks.values():
                    self.assertEqual(layer.dtype, bool)
                    self.assertEqual(layer.shape, self.rgb.shape[:2])
                    if work.params["negative"]:
                        self.assertFalse(layer[work.lines].any())
                    else:
                        self.assertTrue(layer[work.lines].all())
                    if work.cuts is not None:
                        self.assertFalse(layer[work.cuts].any())
                        self.assertFalse((work.lines & work.cuts).any())
                self.assertFalse(np.shares_memory(work.masks["均衡"], work.masks["自定义"]))
                np.testing.assert_array_equal(work.masks["均衡"], work.masks["自定义"])

    def test_variant_controls(self):
        for mode in ("balanced", "clean", "fine"):
            result = self.convert(mode=mode, bias=18)
            ink = lambda name: result.masks[name].sum()
            self.assertLess(ink("清透"), ink("均衡"))
            self.assertLess(ink("均衡"), ink("浓墨"))
            self.assertGreater(ink("自定义"), ink("均衡"))
        self.assertEqual(tuple(self.convert(preset="classic").masks), SCHEMES["classic"])

    def test_tone_and_colour_boundaries(self):
        self.rgb[:, :230] = (156, 120, 100)
        self.rgb[:, 230:] = (34, 180, 111)
        gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.assertLessEqual(np.ptp(gray), 1)
        result = self.convert(polarity="hybrid")
        marked = result.lines | result.cuts
        self.assertGreater(marked[:, 225:235].any(axis=1).mean(), .94)
        self.assertFalse(marked[:, :200].any())
        self.assertFalse(marked[:, 260:].any())

    def test_flat_areas_do_not_gain_invented_contours(self):
        for value in (0, 128, 255):
            self.rgb.fill(value)
            result = self.convert(polarity="hybrid", point=(.34, .42))
            self.assertFalse(result.lines.any() or result.cuts.any())
            self.assertTrue(all(np.ptp(m.astype(np.uint8)) == 0 for m in result.masks.values()))

    def test_shade_gradient_sky_stops_at_real_ridgeline(self):
        gray = np.tile(np.linspace(96., 224., 460, dtype=np.float32), (300, 1))
        gray[147:] = 49
        sky = nature._open_sky(gray, cv2.GaussianBlur(gray, (0, 0), 2.4), .55)
        self.assertGreater(sky[:110].mean(), .95)
        self.assertLess(sky[180:].mean(), .05)

    def test_simplify_texture_but_keep_long_shore(self):
        self.rgb[:130] = 211
        rng = np.random.default_rng(21)
        self.rgb[130:] = np.uint8(rng.normal(102, 23, (170, 460, 1)))
        def boundaries(background):
            mask = self.convert(background=background, polarity="hybrid").masks["均衡"]
            self.assertLess(mask[:115].mean(), .01)
            self.assertGreater(mask[145:].mean(), .5)
            a = mask[145:]
            return np.count_nonzero(a[:, 1:] != a[:, :-1])
        self.assertLess(boundaries(100), boundaries(0))

    def test_local_detail_does_not_reexpose_entire_picture(self):
        base = self.convert(background=82, polarity="hybrid")
        picked = self.convert(background=82, polarity="hybrid", point=(.25, .70))
        self.assertEqual(picked.params["converter_info"]["focus"], "local")
        delta = base.masks["均衡"] != picked.masks["均衡"]
        self.assertTrue(delta[165:252, 75:145].any())
        self.assertFalse(delta[:, 250:].any())

    def test_original_grid_and_narrow_inputs(self):
        for h, w in [(1, 1), (1, 70), (2, 1), (57, 2601), (2703, 35)]:
            with self.subTest(shape=(h, w)):
                self.rgb = np.full((h, w, 3), 220, np.uint8)
                self.rgb[:, :w//2] = 26
                self.assertLessEqual(max(nature._grid(self.rgb).shape), 2304)
                result = self.convert(polarity="hybrid", denoise=0)
                self.assertEqual(result.lines.shape, (h, w))
                self.assertEqual(result.zones.shape, (h, w))
                if w > 1000:
                    mask = result.masks["均衡"]
                    self.assertTrue(mask[:, :w//2-15].all())
                    self.assertFalse(mask[:, w//2+15:].any())

    def test_rejects_scan_guide_and_invalid_photo_settings(self):
        for change in (dict(mode="scan"), dict(guide=self.rgb), dict(background=101),
                       dict(detail=-1), dict(point=(.2, 1.1))):
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                self.convert(**change)

    def test_cancel_before_contours(self):
        def cancel(percent, message):
            if percent == 39:
                raise Cancelled()
        with reporting(cancel), self.assertRaises(Cancelled):
            self.convert()
