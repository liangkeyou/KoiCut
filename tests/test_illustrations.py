"""Synthetic illustrations only; pixels are deliberately aligned with the guide."""
import unittest

import numpy as np

from inkcut.design import designs
from inkcut.lines import extract


def canvas(h=160, w=200, paper=240):
    return np.full((h, w, 3), paper, np.uint8), np.zeros((h, w), bool)


def cell(rgb, lines, x, y, w, h, pigment):
    rgb[y:y+h, x:x+w] = pigment
    box = lines[y:y+h, x:x+w]
    box[[0, -1], :] = True
    box[:, [0, -1]] = True


class IllustrationDesignTests(unittest.TestCase):
    def test_presets_and_bias(self):
        rgb, lines = canvas()
        for x, value in zip((10, 70, 130), (50, 125, 157)):
            cell(rgb, lines, x, 25, 55, 100, value)
        classic = designs(rgb, lines)
        low = designs(rgb, lines, -30, "studio")
        high = designs(rgb, lines, 30, preset="studio")
        self.assertEqual(list(classic), ["清透", "均衡", "浓墨"])
        self.assertEqual(list(low), [*classic, "精雕", "强对比", "自定义"])
        for name, mask in low.items():
            self.assertEqual(mask.dtype, np.bool_)
            self.assertTrue(mask[lines].all())
            self.assertFalse(mask[:25].any())
            if name in classic:
                np.testing.assert_array_equal(mask, classic[name])
            if name != "自定义":
                np.testing.assert_array_equal(mask, high[name])
        self.assertLess(low["自定义"].sum(), high["自定义"].sum())
        self.assertTrue(np.all(low["自定义"] <= high["自定义"]))
        with self.assertRaises(ValueError):
            designs(rgb, lines, preset="unknown")

    def test_studio_open_paper_returns_independent_masks(self):
        rgb, lines = canvas()
        lines[60, 10:50] = True
        masks = designs(rgb, lines, preset="studio")
        self.assertEqual(len(masks), 6)
        for mask in masks.values():
            np.testing.assert_array_equal(mask, lines)
        masks["自定义"][0, 0] = True
        self.assertFalse(masks["均衡"][0, 0])
        self.assertFalse(lines[0, 0])

    def test_framed_background_and_nested_ornament(self):
        rgb, lines = canvas(paper=90)
        cell(rgb, lines, 4, 4, 192, 152, 90)
        cell(rgb, lines, 40, 35, 115, 90, 36)
        cell(rgb, lines, 60, 50, 75, 60, 78)
        cell(rgb, lines, 85, 65, 20, 20, 20)
        for mask in designs(rgb, lines, 30, "studio").values():
            self.assertFalse(mask[15, 15])
            self.assertTrue(mask[45, 55])
            self.assertFalse(mask[55, 70])
            self.assertTrue(mask[75, 95])

    def test_neighboring_wash_and_local_contrast(self):
        rgb, lines = canvas()
        cell(rgb, lines, 15, 20, 70, 105, 137)
        cell(rgb, lines, 84, 20, 70, 105, 146)
        masks = designs(rgb, lines, preset="studio")
        self.assertEqual(masks["均衡"][60, 40], masks["均衡"][60, 120])
        # Equal luminance, different saturation: strong contrast favors color.
        rgb, lines = canvas()
        cell(rgb, lines, 15, 20, 70, 105, 177)
        cell(rgb, lines, 84, 20, 70, 105, (250, 168, 32))
        masks = designs(rgb, lines, preset="studio")
        self.assertFalse(masks["均衡"][60, 120])
        self.assertFalse(masks["强对比"][60, 40])
        self.assertTrue(masks["强对比"][60, 120])

    def test_engraving_preserves_shallow_glints_and_small_counters(self):
        rgb, lines = canvas()
        cell(rgb, lines, 20, 30, 100, 95, 52)
        rgb[60:63, 40:52] = 82
        cell(rgb, lines, 150, 60, 7, 7, 90)
        masks = designs(rgb, lines, preset="studio")
        for y, x in ((61, 45), (63, 153)):
            self.assertTrue(masks["均衡"][y, x])
            self.assertFalse(masks["精雕"][y, x])
        self.assertTrue(masks["精雕"][65, 45])


class IllustrationLineTests(unittest.TestCase):
    def test_noisy_scan_on_uneven_paper(self):
        noise = np.random.default_rng(1).normal(0, 5, (512, 512))
        gray = np.clip(np.linspace(200, 245, 512) + noise, 0, 255).astype(np.uint8)
        gray[200, 30:480] -= 30
        mask = extract(np.repeat(gray[..., None], 3, axis=2), "scan")
        self.assertGreater(mask[200, 30:480].sum(), 435)
        self.assertLess(mask.sum() - mask[200].sum(), 200)

    def test_wide_frame_corner_and_junction(self):
        rgb, lines = canvas(1200, 1200)
        lines[60:92, 60:1140] = True
        lines[60:1140, 60:92] = True
        lines[60:1140, 590:622] = True
        lines[400:402, 590:622] = False
        rgb[lines] = 35
        for mode in ("balanced", "scan"):
            mask = extract(rgb, mode)
            np.testing.assert_array_equal(mask, lines)

    def test_equal_luma_color_strokes_leave_neutral_gap_and_keep_accent(self):
        rgb, lines = canvas(100, 160, 150)
        lines[20:23, 10:150] = lines[26:29, 10:150] = True
        rgb[lines] = (250, 110, 94)
        lines[45, 15:18] = True
        rgb[45, 15:18] = 20
        np.testing.assert_array_equal(extract(rgb), lines)
