"""Ink connectivity, open white channels and immutable shared drawing layers."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from koicut.converters import Draft, Options, SCHEMES, artpaper
from koicut.progress import Cancelled, reporting


SETTINGS = Options(mode="balanced", detail=50, bias=0, repair=True, preset="studio",
                   stroke=0, denoise=2, polarity="auto", background=55, point=None,
                   trace_limit=10)


def pieces(layer, connectivity=4):
    return cv2.connectedComponents(layer.view(np.uint8), connectivity=connectivity)[0]-1


def draw(mask, technique="hybrid", cuts=None, deferred=None):
    if cuts is None:
        cuts = np.zeros_like(mask)
    hybrid = technique == "hybrid"
    return Draft(technique=technique, lines=(cuts if technique == "negative" else mask).copy(),
                 masks={k: mask.copy() for k in SCHEMES["studio"]},
                 cuts=cuts.copy() if hybrid else None, deferred=deferred,
                 zones=np.full(mask.shape, 17, np.uint8) if hybrid else None)


def image(mask):
    return np.repeat(np.where(mask, 35, 221).astype(np.uint8)[:, :, None], 3, axis=2)


class ArtPaperTests(TestCase):
    def setUp(self):
        self.ramp = np.eye(87, dtype=bool)
        self.ramp[:8] = self.ramp[-8:] = False

    def assert_white_open(self, original, edited):
        self.assertTrue(edited[original].all())
        n, labels = cv2.connectedComponents(np.uint8(~original), connectivity=8)
        # Adding paper cannot fuse white areas. If all original ones survive
        # and the count is unchanged, none were split either.
        self.assertEqual(len(np.unique(labels[~edited])), n-1)
        self.assertEqual(pieces(~edited, 8), n-1)

    def test_both_diagonals_and_independent_fills(self):
        for slope in (self.ramp, self.ramp[:, ::-1]):
            rgb = image(slope)
            draft = draw(slope)
            draft.masks["强对比"][:] = False
            draft.masks["自定义"][:] = False
            counts = artpaper.refine(rgb, draft, replace(SETTINGS, bias=8))
            self.assertEqual(pieces(draft.masks["均衡"]), 1)
            self.assertEqual(counts["均衡"], pieces(slope)-1)
            self.assertEqual(counts["自定义"], 0)
            self.assertEqual(counts["强对比"], 0)
            self.assert_white_open(slope, draft.masks["均衡"])
            np.testing.assert_array_equal(rgb, image(slope))
            np.testing.assert_array_equal(draft.lines, slope)
            self.assertTrue((draft.zones == 17).all())

    def test_open_white_path_into_a_loop(self):
        y, x = np.ogrid[-40:41, -40:41]
        ring = abs(y)+abs(x) == 26
        for m in (ring, ring | ((abs(y)+abs(x)) == 18)):
            draft = draw(m)
            counts = artpaper.refine(image(m), draft, SETTINGS)
            self.assertGreater(counts["均衡"], 0)
            for name, edited in draft.masks.items():
                self.assert_white_open(m, edited)
                self.assertEqual(counts[name], np.count_nonzero(m ^ edited))
            np.testing.assert_array_equal(draft.masks["均衡"], draft.masks["自定义"])

    def test_keep_slot_between_border_components(self):
        m = np.zeros_like(self.ramp)
        m[40, :41] = True
        m[41, 41:] = True
        draft = draw(m)
        counts = artpaper.refine(image(m), draft, SETTINGS)
        self.assertEqual(sum(counts.values()), 0)
        np.testing.assert_array_equal(draft.masks["均衡"], m)

    def test_incisions_and_deferred_paths_have_precedence(self):
        left, right = (np.roll(self.ramp, dx, axis=1) for dx in (1, -1))
        for technique in ("hybrid", "negative"):
            draft = draw(self.ramp, technique, left, right.copy())
            counts = artpaper.refine(image(self.ramp), draft, SETTINGS)
            self.assertEqual(sum(counts.values()), 0)
            np.testing.assert_array_equal(draft.deferred, right)
            np.testing.assert_array_equal(draft.cuts if technique == "hybrid" else draft.lines, left)

    def test_source_supported_span_only(self):
        m = np.zeros_like(self.ramp)
        m[10:70, 12:38] = m[10:70, 41:72] = True
        rgb = image(m)
        draft = draw(m, "positive")
        self.assertFalse(any(artpaper.refine(rgb, draft, SETTINGS).values()))
        rgb[23:25, 38:41] = rgb[40:42, 38:41] = 35
        counts = artpaper.refine(rgb, draft, replace(SETTINGS, denoise=3))
        self.assertEqual(counts["均衡"], 6)
        self.assertEqual(pieces(draft.masks["均衡"]), 1)
        self.assert_white_open(m, draft.masks["均衡"])
        np.testing.assert_array_equal(m, draft.lines)

    def test_skip_manual_width_disabled_and_flat_inputs(self):
        draft = draw(self.ramp)
        for override in (dict(repair=False), dict(denoise=0), dict(denoise=1),
                         dict(stroke=1), dict(stroke=-1), dict(trace_limit=0)):
            self.assertEqual(artpaper.refine(image(self.ramp), draft, replace(SETTINGS, **override)), {})
        blank = np.full((*self.ramp.shape, 3), 154, np.uint8)
        self.assertFalse(any(artpaper.refine(blank, draft, SETTINGS).values()))
        np.testing.assert_array_equal(self.ramp, draft.masks["均衡"])

    def test_skip_pathological_fragmentation_before_labelling(self):
        y, x = np.ogrid[:1100, :997]
        m = (y+x) % 2 == 0
        self.assertFalse(artpaper._fragmented(np.ones_like(m)))
        draft = draw(m)
        with patch.object(artpaper.bridges, "refine", side_effect=AssertionError), \
                patch.object(artpaper.diagonal, "isolated", side_effect=AssertionError):
            self.assertFalse(any(artpaper.refine(image(m), draft, SETTINGS).values()))

    def test_cancellation_before_edits(self):
        def stop(percent, message):
            raise Cancelled()
        draft = draw(self.ramp)
        with reporting(stop), self.assertRaises(Cancelled):
            artpaper.refine(image(self.ramp), draft, SETTINGS)
        np.testing.assert_array_equal(self.ramp, draft.masks["均衡"])
