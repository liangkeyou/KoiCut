"""Integration of signed detail fields, original pigments and paper structure."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from koicut.converters import artback, artblend, artdepth, artfigure
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting


class BlendTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((132, 180, 3), (119, 158, 186), np.uint8)
        self.rgb[38:95, 5:72] = (223, 175, 156)
        self.rgb[58:68, 16:24] = self.rgb[58:68, 52:60] = 27
        self.rgb[80:82, 32:44] = 66
        self.rgb[8:100:5, 92:170] = 127

    def test_overlap_foreground_wins_background_fades(self):
        shape = self.rgb.shape[:2]
        fg = np.zeros(shape, np.float32)
        fg[:, :75] = 1.
        feature = np.zeros_like(fg)
        feature[:, 74:90] = 1.
        self.enterContext(patch.object(artfigure, "analyze", return_value=(fg, feature, 1)))
        self.enterContext(patch.object(artfigure, "detail_delta", return_value=-8*fg))
        self.enterContext(patch.object(artback, "analyze", return_value=(1.-fg, fg, feature)))
        self.enterContext(patch.object(artback, "detail_delta", return_value=np.full_like(fg, 12)))
        self.enterContext(patch.object(artdepth, "detail_delta", return_value=np.zeros_like(fg)))
        out = artblend.study(self.rgb, SimpleNamespace(art_mode="mixed", point=None), 0)
        shift = out.image.astype(np.int16)-self.rgb
        self.assertTrue((shift[:, :74] == -8).all())
        self.assertTrue((shift[:, 75:90] == 0).all())
        self.assertTrue((shift[:, 100:] == 12).all())
        self.assertTrue((shift[:, 90] < 12).all())
        self.assertEqual(out.metadata["art_faces"], 1)
        self.assertEqual(out.priority.max(), 127)

    def test_no_halo_from_focus_on_uniform_wash(self):
        rgb = self.rgb.copy()
        rgb[:, :90] = 185
        rgb[:, 90:] = 99
        options = SimpleNamespace(art_mode="mixed", point=(.25, .5), mode="balanced",
                                  background=100, detail=100, denoise=2)
        out = artblend.study(rgb, options, 0)
        np.testing.assert_array_equal(out.image[:, :74], rgb[:, :74])
        self.assertGreater(out.priority[66, 45], 123)

    def test_dedicated_modes_do_not_call_unselected_analyses(self):
        for choice, other in (("figure", artback), ("background", artfigure)):
            with patch.object(other, "analyze", side_effect=AssertionError):
                result = prepare(self.rgb, art_mode=choice, denoise=2, point=(.3, .6))
                self.assertEqual(result.params["point"], (.3, .6))
                self.assertIn("joins_px", result.params["converter_info"])
        with patch.object(artblend, "study", side_effect=AssertionError):
            prepare(self.rgb, art_mode="structure", denoise=2)
            self.assertEqual(prepare(self.rgb).params["art_mode"], "legacy")

    def test_guide_and_scan_bypass_all_enhancement(self):
        for params in (dict(mode="scan"), dict(guide=255-self.rgb)):
            with patch.object(artblend, "study", side_effect=AssertionError):
                a = prepare(self.rgb, denoise=2, **params)
                b = prepare(self.rgb, denoise=2, art_mode="mixed", **params)
                self.assertNotIn("joins_px", b.params.get("converter_info", {}))
                for k in a.masks:
                    np.testing.assert_array_equal(a.masks[k], b.masks[k])

    def test_no_semantic_adjustment_of_halftones_or_binary_lines(self):
        binary = np.where(self.rgb > 156, 255, 0).astype(np.uint8)
        binary[:] = binary[:, :, :1]
        for rgb, pitch in [(self.rgb, 3), (binary, 0), (self.rgb[:15], 0)]:
            study = artblend.study(rgb, None, pitch)
            self.assertIs(study.image, rgb)
            self.assertIsNone(study.priority)

    def test_glint_recovery_across_tile_boundary_requires_a_solid_frame(self):
        rgb = np.full((60, 570, 3), 25, np.uint8)
        template = np.ones(rgb.shape[:2], bool)
        marks = SimpleNamespace(lines=template.copy(), masks={"a":template.copy(), "b":template.copy()})
        for x in [20, 42, 80, 150, 511]:
            rgb[24:28, x:x+4] = 240
        rgb[25, 21] = 25  # ring, would create an isolated piece
        marks.masks["b"][23, 42] = False
        rgb[24:28, 80:84] = 189
        focus = np.ones_like(template, np.uint8)
        focus[:, 130:156] = 0
        self.assertEqual(artfigure.reopen_glints(rgb, focus, marks), 1)
        self.assertFalse(marks.lines[24:28, 511:515].any())
        for mask in marks.masks.values():
            self.assertEqual(cv2.connectedComponents(mask.view(np.uint8), connectivity=4)[0], 2)
            self.assertFalse(mask[24:28, 511:515].any())

    def test_all_polarities_preserve_layers_and_input(self):
        original = self.rgb.copy()
        for polarity in ("positive", "negative", "hybrid"):
            work = prepare(self.rgb, art_mode="mixed", preset="studio", denoise=2,
                           point=(.23, .46), polarity=polarity)
            np.testing.assert_array_equal(work.masks["均衡"], work.masks["自定义"])
            for mask in work.masks.values():
                self.assertTrue((mask[work.lines] == (polarity != "negative")).all())
                if work.cuts is not None:
                    self.assertFalse(mask[work.cuts].any())
            if work.zones is not None:
                self.assertGreater(int(work.zones[60, 41]) & 127, 120)
        np.testing.assert_array_equal(self.rgb, original)

    def test_validation_and_cancellation(self):
        for opts in [dict(art_mode="unregistered"), dict(art_mode="figure", converter="nature"),
                     dict(art_mode="mixed", point=(1.1, .2)), dict(art_mode="background", background=-1)]:
            with self.assertRaises(ValueError):
                prepare(self.rgb, **opts)

        def cancel(progress, message):
            if progress == 25:
                raise Cancelled

        with reporting(cancel), self.assertRaises(Cancelled):
            prepare(self.rgb, art_mode="mixed")
