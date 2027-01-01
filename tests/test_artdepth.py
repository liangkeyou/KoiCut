"""Control repeated light and dark detail without changing a drawing's planes."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from koicut.converters import Options, artback, artblend, artdepth, scene
from koicut.lines import extract
from koicut.progress import Cancelled, reporting


class ArtDepthTests(unittest.TestCase):
    def setUp(self):
        self.options = Options(mode="balanced", detail=50, repair=True, bias=0,
                               preset="studio", stroke=0, denoise=2, polarity="auto",
                               background=55, point=None, trace_limit=10, art_mode="mixed")

    @staticmethod
    def panel():
        y, x = np.ogrid[:318, :432]
        dots = (x % 12-6)**2+(y % 12-6)**2 <= 5
        ink = np.zeros(dots.shape, np.uint8)
        cv2.line(ink, (21, 65), (402, 258), 1, 2)
        cv2.line(ink, (16, 115), (385, 115), 1, 2)
        rgb = np.full((*dots.shape, 3), 170, np.uint8)
        rgb[dots] = 135
        rgb[ink > 0] = 107
        return rgb, dots & (ink == 0), ink > 0

    def test_opposite_polarities_long_lines_and_subject(self):
        rgb, dots, ink = self.panel()
        for source, sign in ((rgb, 1), (255-rgb, -1)):
            protect = np.zeros(dots.shape, np.float32)
            protect[100:200, :200] = 1.
            inputs = (source, *artback.analyze(source), protect)
            for data in inputs:
                data.setflags(write=False)
            delta = artdepth.detail_delta(*inputs, self.options)
            self.assertEqual(delta.dtype, np.float32)
            self.assertEqual(delta.shape, dots.shape)
            self.assertLessEqual(np.abs(delta).max(), 32.)
            self.assertFalse(delta[ink | (protect > 0)].any())
            outside = dots & (protect == 0)
            self.assertGreater(sign*delta[outside].mean(), 10.)
            if sign > 0:
                adjusted = artblend._adjust(source, delta)
                self.assertLess(extract(adjusted)[outside].mean(),
                                .5*extract(source)[outside].mean())
                np.testing.assert_array_equal(extract(adjusted)[ink], extract(source)[ink])

    def test_controls_and_manual_focus(self):
        rgb, dots, _ = self.panel()
        opts = replace(self.options, point=(.75, .4), art_mode="background")
        protect = scene.focus_at(dots.shape, opts.point)
        inputs = (rgb, *artback.analyze(rgb), protect)
        normal = artdepth.detail_delta(*inputs, opts)
        self.assertFalse(normal[protect > .7].any())
        self.assertGreater(normal[dots & (protect == 0)].mean(), 10.)
        for values in (dict(background=0), dict(denoise=0), dict(mode="scan")):
            self.assertFalse(artdepth.detail_delta(*inputs, replace(opts, **values)).any())
        for values in (dict(background=20), dict(denoise=1), dict(detail=90), dict(mode="fine")):
            less = artdepth.detail_delta(*inputs, replace(opts, **values))
            self.assertLess(np.abs(less).sum(), np.abs(normal).sum())

    def test_oblique_hairline_through_stipple(self):
        y, x = np.ogrid[:720, :840]
        dots = (x % 18-9)**2+(y % 18-9)**2 <= 12
        line = np.zeros(dots.shape, np.uint8)
        cv2.line(line, (50, 100), (650, 238), 1)
        gray = np.where(dots, 119, 164).astype(np.uint8)
        gray[line > 0] = 127
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        blank = np.zeros(gray.shape, np.float32)
        delta = artdepth.detail_delta(rgb, *artback.analyze(rgb), blank, self.options)
        self.assertGreater((delta[line > 0] == 0.).mean(), .75)
        self.assertGreater(delta[dots].mean(), 2.)

    def test_flat_washes_single_boundary_binary_ink_and_small_frames(self):
        for h, w in ((1, 231), (420, 39), (201, 291)):
            rgb = np.full((h, w, 3), 167, np.uint8)
            rgb[:, w//2:] = 76
            maps = [np.zeros((h, w), np.float32) for _ in range(4)]
            for source in (rgb, np.uint8(rgb > 99)*255):
                self.assertFalse(artdepth.detail_delta(source, *maps, self.options).any())
        rgb, _, _ = self.panel()
        rgb = np.uint8(rgb > 140)*255
        blank = np.zeros(rgb.shape[:2], np.float32)
        self.assertFalse(artdepth.detail_delta(rgb, blank, blank, blank, blank, self.options).any())

    def test_dark_grain_does_not_get_amplified_by_combined_adjustments(self):
        gray = np.random.default_rng(11).normal(42, 10, (270, 395)).clip(0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        maps = artback.analyze(rgb)
        context = artback.detail_delta(rgb, *maps, self.options)
        extra = artdepth.detail_delta(rgb, *maps, np.zeros_like(maps[0]), self.options)
        result = gray+context+extra
        self.assertLess(result.std(), (gray+context).std())
        self.assertLess(abs(result.mean()-gray.mean()), 1.)

    def test_cancellation(self):
        def cancel(percent, message):
            raise Cancelled()
        rgb, dots, _ = self.panel()
        zero = np.zeros(dots.shape, np.float32)
        with reporting(cancel), self.assertRaises(Cancelled):
            artdepth.detail_delta(rgb, zero, zero, zero, zero, self.options)
