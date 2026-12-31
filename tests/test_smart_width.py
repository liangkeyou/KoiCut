import unittest
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from koicut.pipeline import prepare
from koicut.storage import export_bundle, paper


class SmartWidthTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((180, 320, 3), 245, np.uint8)
        self.rgb[:, :160] = 10
        self.rgb[90, 20:140] = 245
        self.rgb[90, 180:300] = 10
        self.rgb[90, 220:228] = 237  # faint ink
        self.rgb[90, 250:258] = 245  # intentional gap
        self.rgb[40, 180:300] = self.rgb[43, 180:300] = 10
        cv2.rectangle(self.rgb, (210, 120), (270, 150), (10, 10, 10))

    def assert_same_pieces(self, before, after):
        # Check the correspondence, not just net counts. Padding connects
        # exterior white regions so interior white labels represent holes.
        for color in (True, False):
            def label(mask):
                phase = np.pad(mask, 1) == color
                return cv2.connectedComponents(phase.astype(np.uint8), connectivity=4)

            n, a = label(before)
            k, b = label(after)
            overlap = (a > 0) & (b > 0)
            pairs = np.unique(a[overlap] * k + b[overlap])
            self.assertEqual(n, k)
            self.assertEqual(len(pairs), n - 1)
            self.assertEqual(len(np.unique(pairs // k)), n - 1)
            self.assertEqual(len(np.unique(pairs % k)), k - 1)

    def test_width_preserves_pieces_and_holes_in_every_variant(self):
        for mode in ("positive", "negative", "hybrid"):
            options = dict(polarity=mode, denoise=2, preset="studio")
            base = prepare(self.rgb, smart_width=0, **options)
            self.assertIsNone(base.emphasis)
            for level in (1, 2, 3):
                with self.subTest(mode=mode, level=level):
                    work = prepare(self.rgb, smart_width=level, **options)
                    delta = work.lines & ~base.lines
                    self.assertFalse((base.lines & ~work.lines).any())
                    self.assert_same_pieces(base.lines, work.lines)
                    if mode == "hybrid":
                        self.assertFalse((work.lines & work.cuts).any())
                        self.assertFalse((base.cuts & ~work.cuts).any())
                        self.assert_same_pieces(base.cuts, work.cuts)
                        delta |= work.cuts & ~base.cuts
                    self.assertTrue(delta.any())
                    np.testing.assert_array_equal(work.emphasis, delta)
                    self.assertEqual(work.params["emphasized_pixels"], delta.sum())
                    for name, mask in work.masks.items():
                        self.assert_same_pieces(base.masks[name], mask)
                        self.assertFalse(((base.masks[name] ^ mask) & ~delta).any())

    def test_trace_and_width_distinguish_faint_ink_from_a_gap(self):
        opts = dict(polarity="hybrid", denoise=2)
        off = prepare(self.rgb, trace_limit=0, **opts)
        self.assertFalse(off.lines[90, 220:228].any())
        for level in range(4):
            work = prepare(self.rgb, smart_width=level, **opts)
            self.assertTrue(work.restored[90, 220:228].all())
            self.assertTrue(work.lines[90, 220:228].all())
            self.assertFalse(work.lines[90, 250:258].any())
            self.assertFalse(work.lines[41:43, 190:290].any())

    def test_background_retains_long_contour_and_suppresses_stipple(self):
        rgb = np.full((300, 500, 3), 235, np.uint8)
        rgb[10:290, 40:42] = rgb[10:290, 249:251] = 174
        rgb[10:290:6, 70:120:6] = 140
        opts = dict(polarity="hybrid", point=(.5, .5), smart_width=3)
        before = prepare(rgb, background=0, **opts)
        after = prepare(rgb, background=100, **opts)
        self.assertGreater(before.lines[:, 65:130].sum(), 100)
        self.assertLess(after.lines[:, 65:130].sum(), before.lines[:, 65:130].sum() / 4)
        self.assertTrue(after.lines[20:280, 40].all())
        self.assertTrue(after.lines[20:280, 249].all())

    def test_legacy_layers_recompose_without_auxiliary_maps(self):
        work = prepare(self.rgb, polarity="hybrid", denoise=2, smart_width=3)
        overlay, report = work.check("均衡", 280, 0)
        with TemporaryDirectory() as folder:
            path = export_bundle(folder, work.lines, work.masks, "均衡", overlay, report,
                                 cuts=work.cuts, zones=work.zones, restored=work.restored,
                                 emphasis=work.emphasis)
            result = Image.new("RGBA", work.lines.shape[::-1], "white")
            for name in ("03_透明填充", "02_阳刻黑线", "02b_阴刻白线"):
                with Image.open(path / (name + ".png")) as layer:
                    result.alpha_composite(layer)
            np.testing.assert_array_equal(np.asarray(result.convert("L")), paper(work.masks["均衡"]))
            with Image.open(path / "11b_智能线宽_白色为加宽像素.png") as image:
                np.testing.assert_array_equal(np.asarray(image) == 255, work.emphasis)

    def test_external_guide_is_exempt_and_invalid_levels_rejected(self):
        guide = np.full_like(self.rgb, 255)
        guide[70, 20:290] = 0
        base = prepare(self.rgb, guide=guide)
        work = prepare(self.rgb, guide=guide, smart_width=3)
        self.assertIsNone(work.emphasis)
        np.testing.assert_array_equal(base.lines, work.lines)
        for name in base.masks:
            np.testing.assert_array_equal(base.masks[name], work.masks[name])
        for level in (-1, 4):
            with self.assertRaises(ValueError):
                prepare(self.rgb, smart_width=level)
