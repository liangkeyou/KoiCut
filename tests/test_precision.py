import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from koicut.precision import enlarge_rgb, outline, target_size, topology, enhance


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((96, 120), bool)
        self.mask[3:85, 3:40] = self.mask[3:85, 70:110] = True
        self.mask[50, 40:70] = True
        self.mask[10, 20] = False
        self.mask[20:60, 76:92] = False
        self.mask[30:40, 79:83] = True
        self.mask[85:92, 110:117] = np.eye(7, dtype=bool)
        self.mask[62:82, 76:96] = np.tri(20, dtype=bool)

    def test_single_pixel_necks_holes_islands_and_diagonal_contacts(self):
        src = self.mask.copy()
        original = topology(src)
        self.assertEqual(original, {"pieces": 9, "holes": 3})
        for value in (0, .15, .35):
            v = outline(src, value)
            self.assertLessEqual(v.stats["max_deviation_px"], value+1e-8)
            self.assertEqual(bool(v.stats["curves"]), value != 0)
            np.testing.assert_array_equal(v.raster((120, 96)) < 128, src)
            bigger = v.raster((960, 768)) < 128
            self.assertEqual(topology(bigger), original)
            np.testing.assert_array_equal(bigger[4::8, 4::8], src)
            repeated = src.repeat(8, 0).repeat(8, 1)
            self.assertEqual(np.any(bigger != repeated), value != 0)
        np.testing.assert_array_equal(self.mask, src)

    def test_border_and_ambiguous_junctions(self):
        for mask in (np.ones((1, 17), bool), np.zeros((8, 9), bool),
                     np.random.default_rng(3).random((60, 83)) < .55):
            v = outline(mask)
            np.testing.assert_array_equal(v.raster(mask.shape[::-1]) < 128, mask)

    def test_exact_page_and_correct_real_size(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            opts = dict(vectors=True, mode=-1, custom=521, tolerance=.32, color=False)
            stats = enhance(root, self.mask, None, 2.5, opts)
            svg = ElementTree.parse(next(root.glob("*.svg"))).getroot()
            self.assertEqual(svg.attrib["viewBox"], "0 0 120 96")
            self.assertEqual(float(svg.attrib["width"][:-2]), 300)
            self.assertEqual(svg[0].attrib["fill-rule"], "evenodd")
            self.assertIn("C", svg[0].attrib["d"])
            data = next(root.glob("*.pdf")).read_bytes()
            self.assertNotIn(b"/Image", data)
            self.assertIn(b"/MediaBox [0 0 850.3937", data)
            self.assertEqual(stats["raster_topology"], topology(self.mask))
            with Image.open(next(root.glob("*.tif"))) as im:
                self.assertEqual(im.mode, "1")
                self.assertEqual(im.size, (521,417))
                self.assertAlmostEqual(im.width*25.4/im.info["dpi"][0], 300, places=3)
                self.assertAlmostEqual(im.height*25.4/im.info["dpi"][1], 240, places=3)

    def test_sizing_and_local_color_clamp(self):
        self.assertEqual(target_size((1188,840), 420, 600), (9921,14031))
        with self.assertRaises(ValueError):
            target_size((1188,840), 420, 1200)
        rgb = np.zeros((10, 12, 3), np.uint8)
        rgb[:, :6] = (25, 55, 200)
        rgb[:, 6:] = (180, 55, 30)
        out = np.array(enlarge_rgb(rgb, (48,40)))
        self.assertEqual(out.shape, (40, 48, 3))
        self.assertTrue(np.all(out[:, :21] == (25, 55, 200)))
        self.assertTrue(np.all(out[:, 27:] == (180, 55, 30)))
        self.assertTrue(np.all(out[:, :, 1] == 55))
