import json
import unittest

import cv2
import numpy as np

from koicut.progress import Cancelled, reporting
from koicut.structure import _open_ends, analyze


class BreakCoverageTests(unittest.TestCase):
    def test_first_page_covers_distant_tips_despite_dense_top_corners(self):
        mask = np.zeros((192, 192), bool)
        mask[:16] = np.bitwise_xor.outer(np.arange(16) % 2, np.arange(192) % 2)
        mask[30, 12:25] = mask[30, 28:40] = True
        mask[110:122, 37] = mask[128:140, 37] = True
        mask[185, 182] = mask[186, 183] = True
        original = mask.copy()
        labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)[1]
        first = _open_ends(labels)
        data = analyze(mask, 200, 0)[1]
        self.assertEqual(300, len(first))
        self.assertEqual(first, data["open_ends"][:300])
        self.assertIn([24, 30, 28, 30], first)
        self.assertIn([37, 121, 37, 128], first)
        self.assertIn([182, 185, 183, 186], first)
        self.assertFalse(data["open_ends_truncated"])
        self.assertEqual(data["open_ends_total"], 15*191 + 3)
        self.assertEqual(len(data["open_ends"]), data["open_ends_total"])
        np.testing.assert_array_equal(mask, original)
        json.dumps(data, allow_nan=False)

    def test_tile_boundary_owns_maximum_gap_and_corner_exactly_once(self):
        # With 192 px on each side, the region boundaries are multiples of 24.
        mask = np.zeros((192, 192), bool)
        mask[48:51, 30:37] = mask[48:51, 61:68] = True
        mask[95, 95] = mask[96, 96] = True
        mask[120, 127:134] = mask[120, 159:166] = True  # 25 empty pixels: too far.
        for vertical in (False, True):
            points = analyze(mask.T if vertical else mask, 200, 0)[1]["open_ends"]
            gap = [48, 36, 48, 61] if vertical else [36, 48, 61, 48]
            self.assertCountEqual(points, [gap, [95, 95, 96, 96]])

    def test_large_list_reports_total_without_sacrificing_spatial_coverage(self):
        mask = np.bitwise_xor.outer(np.arange(128) % 2, np.arange(128) % 2).astype(bool)
        data = analyze(mask, 100, 0)[1]
        points = data["open_ends"]
        self.assertEqual(data["open_ends_total"], 127*127)
        self.assertTrue(data["open_ends_truncated"])
        self.assertEqual(len(points), 10_000)
        self.assertEqual(len(set(map(tuple, points))), len(points))
        for page in (points[:300], points[-300:]):
            self.assertEqual(len({(x//64, y//64) for x, y, _, _ in page}), 4)
        for x, y, xx, yy in points:
            self.assertTrue(mask[y, x] and mask[yy, xx])
            self.assertEqual((abs(yy-y), abs(xx-x)), (1, 1))

    def test_narrow_or_blank_canvas(self):
        for shape in ((1, 500), (500, 1), (1, 1), (8, 3)):
            mask = np.zeros(shape, bool)
            mask.flat[::4] = True
            points = analyze(mask, 100, 0)[1]
            if min(shape) == 1:
                self.assertEqual(points["open_ends_total"], 0)
            self.assertFalse(points["open_ends_truncated"])
            self.assertEqual(points["open_ends_total"], len(points["open_ends"]))

    def test_cancellation_while_scanning_regions(self):
        labels = np.arange(96*96, dtype=np.int32).reshape(96, 96)

        def stop(percent, message):
            raise Cancelled()

        with reporting(stop), self.assertRaises(Cancelled):
            _open_ends(labels)
