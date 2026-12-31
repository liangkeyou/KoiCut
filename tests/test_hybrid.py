import unittest
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from inkcut.pipeline import prepare
from inkcut.storage import export_bundle, paper


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((300, 500, 3), 220, np.uint8)
        self.rgb[:, :250] = 35
        self.rgb[145:148, 50:200] = 105
        self.rgb[145:148, 300:450] = 150

    def test_opposite_strokes_inside_one_page(self):
        w = prepare(self.rgb, polarity="hybrid", preset="studio", denoise=2)
        self.assertTrue(w.cuts[146, 120])
        self.assertTrue(w.lines[146, 380])
        self.assertFalse((w.cuts & w.lines).any())
        self.assertEqual(len(w.masks), 6)
        for m in w.masks.values():
            self.assertFalse(m[w.cuts].any())
            self.assertTrue(m[w.lines].all())
            self.assertTrue(m[90, 120])
            self.assertFalse(m[90, 380])
        np.testing.assert_array_equal(w.masks["均衡"], w.masks["自定义"])

    def test_focus_moves_without_repositioning_source(self):
        source = self.rgb.copy()
        for x in (.2, .8):
            w = prepare(self.rgb, polarity="hybrid", point=(x, .5))
            priority = w.zones & 127
            self.assertGreater(priority[150, int(x*500)], 110)
            self.assertLess(priority[150, int((1-x)*500)], 20)
            np.testing.assert_array_equal(source, self.rgb)

    def test_three_ps_layers_match_selected(self):
        work = prepare(self.rgb, polarity="hybrid", denoise=2)
        overlay, data = work.check("均衡", 280, 0)
        with TemporaryDirectory() as folder:
            path = export_bundle(folder, work.lines, work.masks, "均衡", overlay, data,
                                 cuts=work.cuts, zones=work.zones)
            result = Image.new("RGBA", (500, 300), "white")
            for name in ("03_透明填充", "02_阳刻黑线", "02b_阴刻白线"):
                with Image.open(path/(name+".png")) as layer:
                    result.alpha_composite(layer)
            np.testing.assert_array_equal(np.array(result.convert("L")), paper(work.masks["均衡"]))
