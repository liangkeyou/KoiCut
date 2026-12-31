import json
import unittest

import numpy as np

from koicut.structure import analyze


class StructureTests(unittest.TestCase):
    def test_diagonal_contact_is_an_island(self):
        mask = np.zeros((9, 12), bool)
        mask[1:3, 1:3] = True
        mask[3:8, 3:10] = True
        original = mask.copy()
        image, stats = analyze(mask, 6, 0)
        self.assertEqual(stats["components"], 2)
        self.assertEqual(stats["islands"], 1)
        self.assertEqual(stats["mm_per_pixel"], 0.5)
        self.assertEqual(stats["narrow_pixels"], 0)
        self.assertEqual(image.shape, (9, 12, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(tuple(image[1, 1]), (255, 0, 0))
        self.assertEqual(tuple(image[4, 4]), (80, 80, 80))
        self.assertEqual(tuple(image[0, 0]), (255, 255, 255))
        np.testing.assert_array_equal(mask, original)
        json.dumps(stats, allow_nan=False)

    def test_bridge_width_and_orientation(self):
        for thickness in (1, 2, 3, 4):
            mask = np.zeros((17, 35), bool)
            mask[2:15, 1:12] = mask[2:15, 23:34] = True
            mask[6:6 + thickness, 12:23] = True
            for sample in (mask, mask.T):
                width = sample.shape[1] * 0.5
                point = (6 + thickness // 2, 17)
                if sample is not mask:
                    point = point[::-1]
                with self.subTest(thickness=thickness, shape=sample.shape):
                    for limit in (0, thickness * 0.5):
                        _, stats = analyze(sample, width, limit)
                        self.assertEqual(stats["narrow_pixels"], 0)
                    image, stats = analyze(sample, width, thickness * 0.5 + 0.1)
                    self.assertEqual(stats["components"], 1)
                    self.assertGreater(stats["narrow_pixels"], 0)
                    self.assertEqual(tuple(image[point]), (255, 145, 0))

    def test_empty_and_full_canvas(self):
        mask = np.zeros((16, 20), bool)
        image, stats = analyze(mask, 20, 4)
        self.assertTrue(np.all(image == 255))
        self.assertEqual(stats["components"], 0)
        self.assertEqual(stats["islands"], 0)
        _, stats = analyze(~mask, 20, 4)
        self.assertEqual(stats["components"], 1)
        self.assertEqual(stats["narrow_pixels"], 0)
