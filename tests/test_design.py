import unittest

import numpy as np

from koicut.design import designs


def box(lines, x, y, side):
    cell = lines[y:y + side, x:x + side]
    cell[[0, -1], :] = True
    cell[:, [0, -1]] = True


class DesignTests(unittest.TestCase):
    def test_levels_and_bias(self):
        lines = np.zeros((80, 240), bool)
        rgb = np.full((*lines.shape, 3), 245, np.uint8)
        for x, value in zip((10, 90, 170), (45, 120, 160)):
            box(lines, x, 10, 60)
            rgb[10:70, x:x + 60] = value
        low, normal, high = [designs(rgb, lines, b) for b in (-30, 0, 30)]
        self.assertEqual(list(normal), ["清透", "均衡", "浓墨"])
        for i, (key, mask) in enumerate(normal.items(), 1):
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.shape, lines.shape)
            self.assertEqual(mask[40, [40, 120, 200]].sum(), i)
            self.assertTrue(mask[lines].all())
            self.assertTrue(np.all(low[key] <= mask))
            self.assertTrue(np.all(mask <= high[key]))
        self.assertLess(low["均衡"].sum(), high["均衡"].sum())

    def test_gap_is_virtual_and_dark_exterior_stays_white(self):
        lines = np.zeros((96, 96), bool)
        box(lines, 12, 12, 72)
        lines[12, 40] = False
        rgb = np.full((*lines.shape, 3), 25, np.uint8)
        original = lines.copy()
        for mask in designs(rgb, lines).values():
            self.assertTrue(mask[35, 35])
            self.assertFalse(mask[12, 40])
            self.assertFalse(mask[:12].any())
            self.assertTrue(mask[original].all())
        np.testing.assert_array_equal(lines, original)

    def test_ornament_and_highlight(self):
        lines = np.zeros((100, 100), bool)
        box(lines, 5, 5, 90)
        box(lines, 30, 30, 18)
        rgb = np.full((*lines.shape, 3), 40, np.uint8)
        rgb[31:47, 31:47] = 240
        rgb[65:68, 60:70] = 190
        for mask in designs(rgb, lines, 30).values():
            self.assertFalse(mask[31:47, 31:47].any())
            self.assertFalse(mask[65:68, 60:70].any())
            self.assertTrue(mask[55, 55])
            self.assertTrue(mask[lines].all())

    def test_open_strokes_only(self):
        lines = np.eye(64, dtype=bool)
        rgb = np.zeros((64, 64, 3), np.uint8)
        for mask in designs(rgb, lines).values():
            np.testing.assert_array_equal(mask, lines)
