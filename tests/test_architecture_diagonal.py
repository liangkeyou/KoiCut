"""Rasterising measured sloping details must respect deliberate openings."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from koicut.converters import diagonal, Draft


def raster(lines, *, blank=False, cuts=None, deferred=None, repair=True, negative=False):
    rgb = np.full((*lines.shape, 3), 176, np.uint8)
    if not blank:
        rgb[lines] = 31
    if cuts is None:
        cuts = np.zeros_like(lines)
    common = cuts if negative else lines.copy()
    draft = Draft(technique="negative" if negative else "hybrid", lines=common,
                  cuts=None if negative else cuts, deferred=deferred,
                  masks={"均衡": lines.copy(), "自定义": lines.copy()})
    diagonal.refine(rgb, draft, SimpleNamespace(repair=repair, trace_limit=8, bias=0))
    np.testing.assert_array_equal(draft.masks["均衡"], draft.masks["自定义"])
    np.testing.assert_array_equal(common, cuts if negative else lines)
    return draft.masks["均衡"]


def count(mask):
    return cv2.connectedComponents(mask.view(np.uint8), connectivity=4)[0]-1


class DiagonalTests(unittest.TestCase):
    def setUp(self):
        self.stroke = np.zeros((121, 130), bool)
        i = np.arange(8, 111)
        self.stroke[i, i] = True

    def test_both_slopes_and_disjoint_strokes(self):
        for flip in (False, True):
            m = self.stroke | np.roll(self.stroke, 6, axis=1)
            if flip:
                m = np.fliplr(m).copy()
            corrected = raster(m)
            self.assertEqual(count(corrected), 2)
            self.assertTrue(corrected[m].all())
            self.assertEqual(corrected.sum(), 2*m.sum()-2)

    def test_incision_and_deferred_side_are_excluded(self):
        cuts = np.roll(self.stroke, 1, axis=1)
        other = np.roll(self.stroke, -1, axis=1)
        for negative in (False, True):
            m = raster(self.stroke, cuts=cuts, negative=negative)
            self.assertEqual(count(m), 1)
            self.assertFalse(m[cuts].any())
            m = raster(self.stroke, cuts=cuts, deferred=other, negative=negative)
            np.testing.assert_array_equal(m, self.stroke)

    def test_no_extension_in_gap_no_change_in_flat_area(self):
        self.stroke[40:45] = False
        result = raster(self.stroke)
        self.assertEqual(count(result), 2)
        self.assertFalse(result[40:45].any())
        for opts in (dict(blank=True), dict(repair=False)):
            np.testing.assert_array_equal(raster(self.stroke, **opts), self.stroke)

    def test_corner_of_two_blocks_is_not_a_line(self):
        m = np.zeros_like(self.stroke)
        m[20:49, 21:49] = True
        m[49:75, 49:75] = True
        np.testing.assert_array_equal(raster(m), m)
