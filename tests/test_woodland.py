"""Synthetic checks for fine branches, massed foliage and shadow detail."""
import unittest

import cv2
import numpy as np

from koicut.converters import nature, photo, woodland


def adjusted(source, air=True):
    gray = photo.blur(source, 1.14)
    near = photo.blur(gray, 5.3)
    wide = photo.blur(near, 21.)
    sky = np.full_like(gray, float(air))
    tone = np.full_like(gray, 26. if air else -55.)
    focus = np.zeros_like(gray)
    for field in (gray, near, wide, sky, focus):
        field.setflags(write=False)
    woodland.refine(gray, near, wide, sky, nature._direction(gray, 1.),
                    tone, 1., .5, focus+.55, focus)
    return tone < -22.


class WoodlandTests(unittest.TestCase):
    def test_equal_luminance_path_in_foliage(self):
        # Both colours round to the same gray, even off the central axis.
        field = np.full((240, 360, 3), (69, 96, 49), np.uint8)
        field[150:, 80:133] = (107, 73, 73)
        self.assertEqual(np.ptp(cv2.cvtColor(field, cv2.COLOR_RGB2GRAY)), 0)
        tone = np.full(field.shape[:2], -50., np.float32)
        woodland.clearing(field, tone, np.zeros_like(tone))
        self.assertGreater(tone[170:, 95:114].mean(), -22.)
        self.assertTrue((tone[:125] == -50.).all())
        self.assertTrue((tone[:, 155:] == -50.).all())

    def test_no_path_from_isolated_patch_or_open_field(self):
        field = np.full((240, 360, 3), (69, 96, 49), np.uint8)
        field[120:210, 100:154] = (101, 73, 73)
        field[120:, 300:] = (101, 73, 73)
        tone = np.full(field.shape[:2], -50., np.float32)
        woodland.clearing(field, tone, np.zeros_like(tone))
        self.assertTrue((tone == -50.).all())

    @staticmethod
    def stand(source, base=18., scale=1.):
        gray = photo.blur(source, 1.14*scale)
        near = photo.blur(gray, 5.3*scale)
        wide = photo.blur(near, 21*scale)
        sky = np.zeros_like(gray)
        tone = np.full_like(gray, base)
        woodland._stands(gray, near, wide, sky, nature._direction(gray, scale),
                         tone, scale, sky+.55, sky+1.)
        return tone < -22

    def test_repeated_leaning_trunks_survive_faint_bands(self):
        y, x = np.indices((440, 620))
        rng = np.random.default_rng(97)
        haze = 135.+10*np.sin(y/53.)+rng.normal(0., 2., x.shape)
        for slope, scale in ((0., 1.), (.125, .58), (-.25, 1.32)):
            with self.subTest(slope=slope, scale=scale):
                trunks = (x-slope*y) % 46 < 11
                source = np.float32(haze-trunks*15.)
                source[214:229] = haze[214:229]
                ink = self.stand(source, scale=scale)
                self.assertGreater(ink[trunks].mean(), .9)
                self.assertLess(ink[~trunks].mean(), .16)
                self.assertGreater(ink[214:229][trunks[214:229]].mean(), .55)

    def test_bank_and_ripples_do_not_create_stands(self):
        y, x = np.indices((360, 460))
        self.assertFalse(self.stand(np.float32(76.+80*(x > 250))).any())
        self.assertFalse(self.stand(np.float32(130.+14*np.sin(y/6.))).any())

    def test_smooth_dark_reflections_do_not_acquire_vertical_cuts(self):
        x = np.indices((300, 460))[1]
        smooth = np.float32(32.+9*np.sin(x/10.))
        self.assertTrue(self.stand(smooth, base=-65.).all())

    def test_texture_in_deep_shade_cannot_open_white_columns(self):
        y, x = np.indices((300, 460))
        rng = np.random.default_rng(137)
        field = np.float32(14.+18.*(x % 26 < 10)+rng.normal(0., 4., x.shape))
        self.assertTrue(self.stand(field, base=-63.).all())
        # Redistribute the same shapes over a clearly illuminated gap.
        lit = field+55.+30.*(x % 26 < 10)
        lit[140:149] = field[140:149]
        ink = self.stand(np.float32(lit), base=-63.)
        self.assertTrue(ink[143:146].all())
        self.assertLess(ink[20:90].mean(), .95)

    def test_standalone_branch_keeps_its_path_in_mist(self):
        source = np.full((360, 440), 196., np.float32)
        cv2.line(source, (160, 310), (285, 45), 166., 2)
        mask = adjusted(source)
        self.assertGreater(mask[source == 166.].mean(), .94)
        self.assertFalse(mask[:, :140].any())
        self.assertFalse(mask[:, 300:].any())

    def test_foliage_survives_but_adjacent_haze_stays_clear(self):
        rng = np.random.default_rng(2)
        y, x = np.indices((360, 440))
        source = np.float32(182.+rng.normal(0, 3, x.shape))
        crown = ((x-210)/138)**2+((y-100)/43)**2 < 1
        source[crown] = np.float32(142.+rng.normal(0, 7, crown.sum()))
        mask = adjusted(source)
        self.assertGreater(mask[crown].mean(), .6)
        self.assertLess(mask[~crown].mean(), .001)

    def test_vertical_gaps_open_without_lifting_horizontal_ripples(self):
        x = np.indices((240, 360))[1]
        source = np.float32(np.where(x % 18 < 4, 58., 35.))
        mask = adjusted(source, air=False)
        self.assertLess(mask[:, 2::18].mean(), .05)
        self.assertTrue(mask[:, 10::18].all())
        self.assertTrue(adjusted(source.T, air=False).all())
        self.assertFalse(adjusted(source.T).any())

    def test_no_speckling_on_uniform_grain(self):
        noise = np.random.default_rng(9).normal(0, 6, (240, 320)).astype(np.float32)
        self.assertFalse(adjusted(155.+noise).any())
        self.assertTrue(adjusted(45.+noise, air=False).all())
