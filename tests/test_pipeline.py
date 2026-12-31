import unittest
import numpy as np

from inkcut.pipeline import prepare
from inkcut.storage import paper


class Workflow(unittest.TestCase):
    def test_broad_pigment_and_counter(self):
        rgb = np.full((420, 420, 3), 240, np.uint8)
        rgb[100:320, 100:320] = 45
        rgb[180:240, 180:240] = 245
        work = prepare(rgb)
        self.assertFalse(work.lines[140, 140])
        for key, mask in work.masks.items():
            self.assertTrue(mask[140, 140])
            self.assertFalse(mask[210, 210])
            self.assertFalse(mask[60, 60])
            flat = np.repeat(paper(mask)[..., None], 3, axis=2)
            reread = prepare(flat, "inspect")
            np.testing.assert_array_equal(reread.masks["原稿"], mask)
            self.assertEqual(reread.check("原稿", 210, 0)[1]["components"], 1)

    def test_external_guide_must_match(self):
        rgb = np.full((100, 100, 3), 240, np.uint8)
        with self.assertRaises(ValueError):
            prepare(rgb, guide=rgb[1:])
