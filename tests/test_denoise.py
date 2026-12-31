import unittest

import numpy as np

from koicut.denoise import clean
from koicut.pipeline import prepare


class CleanupTests(unittest.TestCase):
    def test_ps_copy_preserves_original_and_open_slits(self):
        mask = np.zeros((100, 120), bool)
        mask[:70, 20:90] = True
        mask[0:2, 40] = mask[30, 50] = False
        mask[85, 10] = True
        rgb = np.repeat((~mask).astype(np.uint8)[..., None] * 255, 3, axis=2)
        original, copy = prepare(rgb, "inspect", denoise=2).masks.values()
        np.testing.assert_array_equal(original, mask)
        self.assertTrue(copy[30, 50])
        self.assertFalse(copy[85, 10])
        self.assertFalse(copy[:2, 40].any())

    def test_hairline_corner_and_diagonal(self):
        mask = np.eye(100, dtype=bool)
        mask[10:41, 65] = mask[40, 65:91] = True
        for level in (1, 2, 3):
            out = clean(mask, level)
            self.assertTrue(out.diagonal()[1:-1].all())
            self.assertTrue(out[11:41, 65].all() and out[40, 65:90].all())

    def test_all_presets_keep_line_layer(self):
        rgb = np.full((160, 200, 3), 255, np.uint8)
        rgb[20:140, 30:180] = 15
        rgb[23:137, 33:177] = 110
        for level in (0, 1, 2, 3):
            work = prepare(rgb, denoise=level, preset="studio")
            self.assertTrue(work.lines[20:23, 60:120].any())
            for mask in work.masks.values():
                self.assertTrue(mask[work.lines].all())
