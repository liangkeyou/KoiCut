"""Small controlled studies of lit panels, foregrounds and weak edges."""
import unittest

import cv2
import numpy as np

from koicut.converters import neon, scene


class NeonTests(unittest.TestCase):
    def render(self, rgb, strength=1.):
        src = rgb.copy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        blank = np.zeros_like(gray)
        fields = [blank+32., blank.copy(), blank.copy()]
        neon.refine(rgb, gray, .65, blank, scene.directionality(gray, .65),
                    .5, blank+.55, blank, strength, *fields)
        np.testing.assert_array_equal(rgb, src)
        for field in fields:
            self.assertTrue(np.isfinite(field).all())
            self.assertEqual(field.dtype, np.float32)
        return fields

    def test_saturated_board_preserves_dark_strokes_and_bright_spaces(self):
        rgb = np.full((171, 363, 3), (245, 247, 195), np.uint8)
        for x in range(33, 335, 16):
            rgb[30:129, x:x+6] = (244, 98, 18)
        tone, _, _ = self.render(rgb)
        self.assertLess(tone[44:116, 35:330:16].max(), -22.)
        self.assertGreater(tone[44:116, 44:330:16].min(), -22.)

    def test_flat_light_and_disabled_path_do_not_add_artificial_marks(self):
        for shade in (25, 199, 255):
            rgb = np.full((153, 216, 3), shade, np.uint8)
            tone, local, edge = self.render(rgb)
            self.assertFalse(local.any() or edge.any())
            self.assertTrue((tone == 32.).all())
        rgb[40:80, :60] = 0
        for field in (rgb, rgb[:1], rgb[:, :1]):
            tone, local, edge = self.render(field, 0.)
            self.assertTrue((tone == 32.).all())
            self.assertFalse(local.any() or edge.any())

    def test_street_adjustment_needs_a_pavement_at_the_frame_boundary(self):
        gray = np.full((200, 380), 100., np.float32)
        peak = gray.copy()
        peak[:85, ::2] = 240.
        gray[139:155] = 23.
        tone = np.full_like(gray, -60.)
        edge = np.zeros_like(gray)
        edge[165:, 128:136] = -60.
        neon._street(gray, peak, .5, np.full_like(gray, .55), tone, edge, 1.)
        self.assertTrue((tone[:135] == -60.).all())
        self.assertTrue((tone[175:, 128:136] == -60.).all())
        self.assertGreater(tone[190, 208], -22.)

    def test_faint_vertical_edge_survives_but_uniform_gradient_is_rejected(self):
        gray = np.full((200, 300), 68., np.float32)
        gray[:, 160:] = 78.
        tone = np.full_like(gray, -55.)
        path = neon._skyline(gray, .65, tone)
        self.assertGreater(path[:, 156:164].max(axis=1).mean(), .85)
        self.assertFalse(path[:, :145].any())
        ramp = np.tile(np.linspace(20., 60., 300, dtype=np.float32), (200, 1))
        self.assertFalse(neon._skyline(ramp, .65, tone).any())
