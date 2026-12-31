import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from koicut.storage import export_bundle, load_rgb, paper


class PhotoshopRoundTrip(unittest.TestCase):
    def test_file_preview_uses_oriented_dimensions(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"portrait.jpg"
            info = Image.Exif()
            info[274] = 6
            Image.new("RGB", (2800, 1400), "white").save(path, exif=info)
            small, dimensions = load_rgb(path, thumbnail=1200)
            self.assertEqual(dimensions, (1400, 2800))
            self.assertEqual(small.shape, (1200, 600, 3))
            self.assertEqual(load_rgb(path).shape, (2800, 1400, 3))

    def test_stack_and_reimport(self):
        mask = np.eye(32, dtype=bool)
        lines = np.tri(32, dtype=bool)
        with TemporaryDirectory() as root:
            path = export_bundle(root, mask, {"方案": lines}, "方案",
                                 paper(lines, True), {"mm_per_pixel": 0.1})
            with Image.open(path / "02_透明线稿.png") as a, Image.open(path / "03_透明填充.png") as b:
                self.assertAlmostEqual(a.info["dpi"][0], 254, places=1)
                Image.alpha_composite(a, b).save(path / "合并.png")
            np.testing.assert_array_equal(load_rgb(path / "合并.png")[:, :, 0], paper(lines))
