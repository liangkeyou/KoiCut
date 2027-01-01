"""Architectural conversion using synthetic facades, arches and oblique lines."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from koicut.converters import SCHEMES, architecture, face, get_converter, nature, scene, subject
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting


def facade():
    rng = np.random.default_rng(81)
    gray = np.full((300, 460), 220., np.float32)
    gray[70:] = rng.normal(128., 20., (230, 460))
    cv2.line(gray, (0, 250), (459, 105), 58, 3)
    for x in range(14, 460, 54):
        cv2.rectangle(gray, (x, 84), (x+24, 134), 76, 2)
    return np.repeat(np.uint8(gray)[:, :, None], 3, axis=2)


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.rgb = facade()

    def convert(self, **changes):
        params = dict(converter="architecture", polarity="auto", preset="studio",
                      denoise=2, trace_limit=0)
        params.update(changes)
        return prepare(self.rgb, **params)

    def test_independent_converter_and_unmodified_input(self):
        original = self.rgb.copy()
        self.assertIs(get_converter("architecture"), architecture.convert)
        with patch.object(nature, "_study", side_effect=AssertionError), \
                patch.object(face, "_detector", side_effect=AssertionError), \
                patch.object(subject, "_confidence", side_effect=AssertionError):
            work = self.convert()
        np.testing.assert_array_equal(self.rgb, original)
        self.assertEqual(work.params["converter_info"], {"focus": "cityscape"})
        self.assertIn("background", work.params)
        self.assertEqual(work.params["converter"], "architecture")
        self.assertFalse(work.masks["均衡"][:30].any())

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

    def test_low_contrast_windows_on_opposite_facades(self):
        self.rgb.fill(210)
        self.rgb[65:, 230:] = 34
        starts = (40, 92, 144, 270, 322, 374)
        for x in starts:
            for y in (94, 166, 238):
                self.rgb[y:y+38, x:x+26] = 192 if x < 230 else 52
        work = self.convert(polarity="hybrid")
        for x in starts:
            line = work.lines if x < 230 else work.cuts
            for y in (94, 166, 238):
                self.assertGreater(line[y:y+38, x-2:x+3].any(axis=1).mean(), .87)

    def test_chromatic_arch_without_luminance_edge(self):
        self.rgb[:] = (156, 120, 100)
        cv2.circle(self.rgb, (230, 207), 117, (34, 180, 111), -1)
        self.assertLessEqual(np.ptp(cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)), 1)
        result = self.convert(polarity="hybrid")
        y, x = np.ogrid[:300, :460]
        r = np.hypot(y-207, x-230)
        marked = result.lines | result.cuts
        self.assertFalse(marked[np.abs(r-117) > 6].any())
        self.assertGreater(marked[:210, 115:345].any(axis=0).mean(), .97)

    def test_flat_areas_do_not_gain_invented_contours(self):
        for value in (0, 128, 255):
            self.rgb.fill(value)
            result = self.convert(polarity="hybrid", point=(.34, .42))
            self.assertFalse(result.lines.any() or result.cuts.any())
            self.assertTrue(all(np.ptp(m.astype(np.uint8)) == 0 for m in result.masks.values()))

    def test_simplification_keeps_perspective_line(self):
        def boundaries(background):
            m = self.convert(background=background, polarity="hybrid").masks["均衡"]
            x = np.arange(18, 414)
            y = np.rint(250-145*x/459).astype(int)
            self.assertGreater(m[y+np.arange(-2, 3)[:, None], x].any(axis=0).mean(), .95)
            return np.count_nonzero(m[252:, :-1] != m[252:, 1:])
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
                self.assertLessEqual(max(scene.grid(self.rgb).shape), 2304)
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
