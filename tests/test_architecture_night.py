"""Synthetic illuminated structures, haze and ordinary daylight."""
import unittest

import numpy as np

from koicut.converters import night, scene


class NightTests(unittest.TestCase):
    def test_blue_hour_sky_and_lit_tower(self):
        from koicut.pipeline import prepare
        frame = np.full((320, 480, 3), (44, 69, 96), np.uint8)
        frame[190:] = 18
        frame[50:225, 218:266] = 26
        for y in range(65, 220, 15):
            frame[y:y+6, 224:260] = (255, 200, 140)
        frame[42:69, 240:245] = 235
        old = frame.copy()
        work = prepare(frame, converter='architecture', preset='studio',
                       trace_limit=6, polarity='auto', denoise=2)
        np.testing.assert_array_equal(frame, old)
        m = work.masks['均衡']
        self.assertTrue(m[:40, :200].all())
        self.assertFalse(m[68:211:15, 228:256].any())
        self.assertTrue(m[75:211:15, 228:256].all())
        for mask in work.masks.values():
            if work.params["negative"]:
                self.assertFalse(mask[work.lines].any())
            else:
                self.assertTrue(mask[work.lines].all())
            if work.cuts is not None:
                self.assertFalse(mask[work.cuts].any())
        np.testing.assert_array_equal(m, work.masks['自定义'])

    def test_skyline_gate_rejects_dark_interior_with_a_large_window(self):
        gray = np.full((300, 420), 25., np.float32)
        gray[61:171, 52:194] = 244.
        for field in (gray, gray*.4, gray[:8]):
            rgb = np.repeat(field.astype(np.uint8)[:, :, None], 3, axis=2)
            self.assertEqual(night.exposure(rgb, field), 0.)

    def test_saturated_shop_signs_with_no_visible_sky(self):
        gray = np.full((240, 360), 80., np.float32)
        gray[116:] = 22.
        gray[:140, 2::9] = 230.
        gray[:140, 3::9] = 230.
        rgb = np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)
        rgb[:140, 2::9] = (255, 245, 12)
        rgb[:140, 3::9] = (255, 245, 12)
        self.assertGreater(night.exposure(rgb, gray), .8)

    def test_compact_weak_marks_respect_focus_and_linear_features(self):
        scores = np.full((160, 180), 31., np.float32)
        scores[50:54, 66:70] = -21.
        scores[80:84, 74:78] = -23.
        scores[95:99, 74:78] = -74.
        scores[102:132, 128] = -17.
        simplify = np.full_like(scores, .55)
        simplify[40:60] = 0.
        night._speckle(scores, 1., simplify, .5, np.zeros_like(scores))
        self.assertGreater(scores[81, 76], 0.)
        self.assertLess(scores[51, 68], 0.)
        self.assertLess(scores[96, 75], 0.)
        self.assertLess(scores[115, 128], 0.)

    def refine(self, gray, noise=None, simplify=.55):
        original = gray.copy()
        tone = np.where(gray >= 80., 35., -52.).astype(np.float32)
        lines = np.zeros_like(gray)
        local = lines.copy() if noise is None else noise.copy()
        edge = local.copy()
        night.refine(gray, .48, lines, scene.directionality(gray, .48), .5,
                     lines+simplify, lines.copy(), tone, local, edge)
        np.testing.assert_array_equal(gray, original)
        return tone, local, edge

    def test_luminous_sky_stops_at_sign_and_preserves_lettering(self):
        y, x = np.ogrid[:240, :320]
        field = 15+172*np.exp(-((x-164.)**2+(y-119.)**2)/2800.)
        field[130:198, 72:242] = 186
        field[150:180, 90:231:17] = 116
        field[137:145, 90:228] = 245
        tone, _, _ = self.refine(field.astype(np.float32))
        self.assertLess(tone[98:116, 150:180].max(), -35)
        self.assertGreater(tone[141, 100:216].min(), -10)
        self.assertLess(tone[154:175, 107].max(), -35)
        self.assertGreater(tone[154:175, 114].min(), -10)

    def test_dark_frames_and_daylight_are_unchanged(self):
        gray = np.full((132, 245), 204., np.float32)
        gray[56:80, 70:150] = 20.
        gray[20:47] = 230.
        for field in (gray, gray*.2, np.full_like(gray, 240.), gray[:2]):
            tone, _, _ = self.refine(field)
            np.testing.assert_array_equal(tone, np.where(field >= 80., 35., -52.))

    def test_texture_suppression_respects_background_control(self):
        rng = np.random.default_rng(77)
        gray = np.full((200, 310), 16., np.float32)
        gray[72:162, 45:265] = rng.uniform(93., 245., (90, 220))
        noise = rng.normal(0, 35, gray.shape).astype(np.float32)
        _, local, edge = self.refine(gray, noise, 0.)
        np.testing.assert_array_equal(local, noise)
        np.testing.assert_array_equal(edge, noise)
        _, local, edge = self.refine(gray, noise, .85)
        for field in (local, edge):
            self.assertLess(field[90:140, 100:200].std(), 25.)
            np.testing.assert_array_equal(field[:30], noise[:30])

    def test_shadowed_daylight_uses_ambient_light_below_roof(self):
        rng = np.random.default_rng(65)
        for h, w in ((248, 420), (379, 211)):
            gray = np.full((h, w), 19., np.float32)
            gray[h*2//5:] = rng.normal(135., 8., gray[h*2//5:].shape)
            gray[h//2:3*h//4, ::4] = 240.
            gray[:h*2//5, ::14] = 55.
            self.assertEqual(night._lighting(gray), (0., 0.))
            tone, _, _ = self.refine(gray)
            np.testing.assert_array_equal(tone, np.where(gray >= 80., 35., -52.))

    def test_broad_daylit_window_is_not_a_lamp(self):
        gray = np.full((240, 360), 22., np.float32)
        gray[84:196, 28:158] = 235.
        gray[84:196, 92:95] = 37.
        self.assertEqual(night._lighting(gray), (0., 0.))

    def test_neon_requires_contrast_when_sky_is_occluded(self):
        street = np.full((300, 450), 100., np.float32)
        street[164:] = 18.
        street[13:157, 12::24] = 244.
        street[13:157, 15::24] = 244.
        night_level, sky_level = night._lighting(street)
        self.assertGreater(night_level, .7)
        self.assertEqual(sky_level, 0.)
        street[13:157] = 100.
        street[56:86, 42:222] = 244.
        self.assertEqual(night._lighting(street), (0., 0.))
