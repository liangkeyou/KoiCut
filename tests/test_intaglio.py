from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from inkcut.pipeline import prepare
from inkcut.storage import export_bundle, paper


class IntaglioTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((240, 320, 3), 18, np.uint8)
        self.rgb[60:160, 110:210] = 95
        self.rgb[100:104, 120:155] = 46
        self.rgb[190:193, 15:310] = 85

    def test_shadow_and_light_on_dark_field(self):
        work = prepare(self.rgb, polarity="auto", preset="studio", denoise=2)
        self.assertTrue(work.params["negative"])
        self.assertEqual(len(work.masks), 6)
        mask = work.masks["均衡"]
        self.assertTrue(mask[101, 130])
        self.assertFalse(mask[125, 160])
        self.assertFalse(mask[191, 30])
        self.assertTrue(mask[5, 5])
        for candidate in work.masks.values():
            self.assertFalse((candidate & work.lines).any())
        np.testing.assert_array_equal(mask, work.masks["自定义"])

    def test_light_rim_and_manual_override(self):
        self.rgb[:15] = self.rgb[-15:] = 245
        self.rgb[:, :20] = self.rgb[:, -20:] = 245
        auto = prepare(self.rgb, polarity="auto")
        self.assertFalse(auto.params["negative"])
        self.assertTrue(prepare(self.rgb, polarity="negative").params["negative"])
        np.testing.assert_array_equal(auto.lines, prepare(self.rgb).lines)
        inspected = prepare(self.rgb, mode="inspect", polarity="negative")
        self.assertTrue(inspected.masks["原稿"][191, 30])

    def test_white_layers_reproduce_design_on_black(self):
        work = prepare(self.rgb, polarity="negative", denoise=3)
        overlay, report = work.check("均衡", 280, 0)
        with TemporaryDirectory() as folder:
            path = export_bundle(folder, work.lines, work.masks, "均衡", overlay, report)
            with Image.open(path/"00_阴刻黑底.png") as bg:
                result = bg.convert("RGBA")
            for layer in ("02_透明线稿", "03_透明填充"):
                with Image.open(path/(layer+".png")) as image:
                    result.alpha_composite(image)
            np.testing.assert_array_equal(np.asarray(result.convert("L")), paper(work.masks["均衡"]))

    def test_alternating_screen_not_plain_pixel_edges(self):
        y, x = np.indices((240, 320))
        screen = (((x//8 + y//8) % 2)*120 + 30).astype(np.uint8)
        screen = np.repeat(screen[..., None], 3, axis=2)
        work = prepare(screen, polarity="auto", denoise=2)
        self.assertEqual(work.params["screen_pitch"], 8)
        self.assertFalse(work.lines[24:-24, 24:-24].any())
        flat = screen.copy()
        flat[:, :160] = 20
        flat[:, 160:] = 130
        self.assertEqual(prepare(flat, polarity="negative", denoise=2).params["screen_pitch"], 0)
