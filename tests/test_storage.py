import unittest
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from inkcut.storage import export_bundle, load_rgb, paper


class PhotoshopRoundTrip(unittest.TestCase):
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
