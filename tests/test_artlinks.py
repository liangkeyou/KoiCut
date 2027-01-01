"""Original pigment, four-connected paper and eight-connected white space."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from koicut.converters import Draft, Options, SCHEMES, artlinks
from koicut.progress import Cancelled, reporting


SETTINGS = Options(mode="balanced", detail=50, bias=0, repair=True, preset="studio",
                   stroke=0, denoise=2, polarity="auto", background=55, point=None,
                   trace_limit=10, art_mode="structure")


def drawing(mask, technique="positive", cuts=None, deferred=None):
    hybrid = technique == "hybrid"
    return Draft(technique=technique, lines=(cuts if technique == "negative" else mask).copy(),
                 masks={name: mask.copy() for name in SCHEMES["studio"]}, deferred=deferred,
                 cuts=cuts.copy() if hybrid else None,
                 zones=np.full(mask.shape, 64, np.uint8) if hybrid else None)


def source(m):
    return np.repeat(np.where(m, 40, 210).astype(np.uint8)[:, :, None], 3, axis=2)


def groups(mask, connectivity):
    return cv2.connectedComponents(mask.view(np.uint8), connectivity=connectivity)


class ArtLinkTests(TestCase):
    def setUp(self):
        self.mask = np.zeros((88, 97), bool)
        self.mask[10:65, 11:43] = self.mask[15:72, 51:78] = True
        self.arc = source(self.mask)
        self.arc[36, 43:51] = 84
        self.arc[36, 44:50] = 210
        self.arc[35, 44:50] = 84

    def check_join(self, before, after, pixels):
        self.assertTrue(after[before].all())
        self.assertEqual(pixels, np.count_nonzero(after ^ before))
        self.assertEqual(groups(after, 4)[0], groups(before, 4)[0]-1)
        n, white = groups(~before, 8)
        self.assertEqual(groups(~after, 8)[0], n)
        self.assertEqual(len(np.unique(white[~after])), n-1)

    def test_curve_follows_pigment_and_never_closes_a_loop(self):
        m = self.mask
        m[24:29, 20:26] = False
        rgb = self.arc.copy()
        rgb[55, 43:51] = 100
        for mask, image in ((m, self.arc), (m.T, self.arc.transpose(1, 0, 2)), (m, rgb)):
            original = image.copy()
            draft = drawing(mask)
            counts = artlinks.refine(image, draft, SETTINGS)
            result = draft.masks["均衡"]
            self.check_join(mask, result, counts["均衡"])
            if image is not rgb:
                self.assertTrue(result[image[:, :, 0] == 84].all())
            np.testing.assert_array_equal(draft.masks["自定义"], result)
            np.testing.assert_array_equal(draft.lines, mask)
            np.testing.assert_array_equal(image, original)

    def test_diagonal_one_pixel_stair_and_span(self):
        m = np.zeros_like(self.mask)
        m[20:41, 12:43] = m[49:71, 51:78] = True
        rgb = source(m)
        y = np.arange(41, 49)
        rgb[y, y+2] = 55
        for limit in (7, 8):
            draft = drawing(m)
            counts = artlinks.refine(rgb, draft, replace(SETTINGS, trace_limit=limit))
            result = draft.masks["均衡"]
            if limit == 7:
                np.testing.assert_array_equal(result, m)
            else:
                self.check_join(m, result, counts["均衡"])
                self.assertTrue(result[y, y+2].all())

    def test_corner_requires_real_pigment_and_no_new_facing_tip(self):
        m = np.zeros_like(self.mask)
        m[6:41, 38:41] = m[41:49, 41:72] = True
        draft = drawing(m)
        self.assertFalse(any(artlinks.refine(source(m), draft, SETTINGS).values()))
        rgb = source(m)
        rgb[41, 40] = 42
        counts = artlinks.refine(rgb, draft, SETTINGS)
        self.check_join(m, draft.masks["均衡"], counts["均衡"])
        self.assertTrue(draft.masks["均衡"][41, 40])
        m[55:85, 40] = True
        draft = drawing(m)
        self.assertFalse(any(artlinks.refine(rgb, draft, SETTINGS).values()))

    def test_independent_custom_and_cut_layers(self):
        for technique in ("hybrid", "negative"):
            for block in ("cut", "deferred"):
                cuts, deferred = np.zeros_like(self.mask), np.zeros_like(self.mask)
                (cuts if block == "cut" else deferred)[:, 46] = True
                draft = drawing(self.mask, technique, cuts, deferred.copy())
                counts = artlinks.refine(self.arc, draft, SETTINGS)
                self.assertFalse(any(counts.values()))
                np.testing.assert_array_equal(draft.deferred, deferred)
                np.testing.assert_array_equal(draft.cuts if technique == "hybrid" else draft.lines, cuts)
                if technique == "hybrid":
                    self.assertTrue((draft.zones == 64).all())
        draft = drawing(self.mask)
        draft.masks["自定义"][:] = False
        counts = artlinks.refine(self.arc, draft, replace(SETTINGS, bias=8, denoise=3))
        self.assertEqual(counts["自定义"], 0)
        self.assertGreater(counts["均衡"], 0)

    def test_keep_bright_parallel_gap_border_slot_and_unrelated_dot(self):
        border = self.mask.copy()
        border[30, :20] = border[30, 76:] = True
        dot = self.mask.copy()
        dot[34, 47] = True
        for m, rgb in ((border, self.arc), (dot, self.arc), (self.mask, source(self.mask)),
                       (self.mask, np.full_like(self.arc, 145))):
            draft = drawing(m)
            self.assertFalse(any(artlinks.refine(rgb, draft, SETTINGS).values()))
            np.testing.assert_array_equal(draft.masks["均衡"], m)

    def test_switches_and_cancel(self):
        draft = drawing(self.mask)
        for override in (dict(repair=False), dict(trace_limit=0), dict(stroke=1),
                         dict(stroke=-1), dict(denoise=0), dict(denoise=1)):
            self.assertEqual(artlinks.refine(self.arc, draft, replace(SETTINGS, **override)), {})

        def cancel(percent, message):
            raise Cancelled

        with reporting(cancel), self.assertRaises(Cancelled):
            artlinks.refine(self.arc, draft, SETTINGS)
        np.testing.assert_array_equal(draft.masks["均衡"], self.mask)

    def test_skip_fragmented_screens_before_labels(self):
        y, x = np.ogrid[:1100, :997]
        m = (y+x) % 2 == 0
        with patch.object(cv2, "connectedComponentsWithStats", side_effect=AssertionError):
            self.assertFalse(any(artlinks.refine(source(m), drawing(m), SETTINGS).values()))
