import unittest
from dataclasses import replace

import cv2
import numpy as np

from koicut.converters import Draft, Options, fragments


class LandscapeFragmentTests(unittest.TestCase):
    def setUp(self):
        h, w = 270, 580
        self.options = Options(mode="balanced", detail=50, bias=0, repair=True,
                               preset="studio", stroke=0, denoise=2, polarity="auto",
                               background=55, point=None, trace_limit=10)
        self.rgb = np.full((h, w, 3), 120, np.uint8)
        self.mask = np.zeros((h, w), bool)
        self.mask[170:, 40:230] = True
        self.mask[50:53, 50:53] = True
        self.mask[105:109, 382:386] = True

    def render(self, *, lines=None, deferred=None, **options):
        layers = {k: self.mask.copy() for k in ("清透", "均衡", "自定义")}
        draft = Draft(masks=layers, technique="positive", deferred=deferred,
                      lines=np.zeros_like(self.mask) if lines is None else lines)
        fragments.simplify(self.rgb, draft, replace(self.options, **options))
        self.assertFalse(np.shares_memory(layers["均衡"], layers["自定义"]))
        if not options.get("bias"):
            np.testing.assert_array_equal(layers["均衡"], layers["自定义"])
        return layers["均衡"]

    def test_compact_weak_islands_only(self):
        self.rgb[105:109, 382:386] = 5
        self.mask[:2, 74:77] = True
        expected = self.mask.copy()
        expected[50:53, 50:53] = False
        np.testing.assert_array_equal(self.render(), expected)

    def test_keeps_both_types_of_line_decision(self):
        lines = np.zeros_like(self.mask)
        lines[50, 50] = True
        deferred = np.zeros_like(self.mask)
        deferred[107, 383] = True
        np.testing.assert_array_equal(self.render(lines=lines, deferred=deferred), self.mask)
        self.assertEqual(lines.sum(), 1)
        self.assertEqual(deferred.sum(), 1)

    def test_thin_strokes_and_diagonal_runs_survive(self):
        cv2.line(self.mask.view(np.uint8), (40, 40), (83, 83), 1, 1)
        self.mask[120, 135:142] = True
        result = self.render()
        np.testing.assert_array_equal(self.mask[:75], result[:75])
        self.assertTrue(result[120, 135:142].all())
        self.assertFalse(result[107, 384])

    def test_simplification_settings_and_local_selection(self):
        for params in (dict(background=0), dict(denoise=0), dict(denoise=1)):
            np.testing.assert_array_equal(self.render(**params), self.mask)
        result = self.render(point=(51/579, 51/269))
        self.assertTrue(result[51, 51])
        self.assertFalse(result[107, 384])
        self.assertTrue(self.render(detail=100)[107, 384])

    def test_without_a_dominant_piece_preserve_sparse_artwork(self):
        self.mask[170:] = False
        np.testing.assert_array_equal(self.render(), self.mask)

    def test_strong_filter_still_preserves_an_extended_feature(self):
        self.mask[80:96, 70:86] = True
        strong = self.render(denoise=3, detail=0, background=100)
        self.assertTrue(strong[80:96, 70:86].all())
        self.assertFalse(strong[51, 51])
