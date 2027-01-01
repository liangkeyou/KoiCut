"""Low-contrast scenery should gain structure only along visible edges."""
import unittest

import numpy as np

from koicut.converters import atmosphere, nature, photo


def strokes(field, *, scale=.48, base=30., focus=None, sky=None):
    gray = photo.blur(field.astype(np.float32), 1.14*scale)
    near = photo.blur(gray, max(1.7, 5.3*scale))
    wide = photo.blur(near, max(4., 21*scale))
    if sky is None:
        sky = nature._open_sky(gray, near, scale)
    zeros = np.zeros_like(gray)
    tone = zeros+base
    edge = zeros.copy()
    weight = nature._focus(gray.shape, focus)
    atmosphere.refine(near, wide, sky, tone, edge, scale, .5, .55*(1-weight), weight)
    return (tone < -22) & (edge < -26)


class AtmosphereTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.ogrid[:340, :560]
        self.ridge = 135+16*np.cos(self.x/30.)
        self.scene = np.where(self.y > 246, 90., np.where(self.y < self.ridge, 210., 198.))

    def test_faint_ridge_uses_actual_boundary(self):
        for scale in (.48, .8, 1.2):
            with self.subTest(scale=scale):
                ink = strokes(self.scene, scale=scale)
                self.assertGreater(ink.any(axis=0).mean(), .95)
                self.assertFalse(ink[np.abs(self.y-self.ridge) > 6*scale].any())

    def test_smooth_sky_and_grain_do_not_generate_stripes(self):
        rng = np.random.default_rng(543)
        for h, w in ((82, 112), (340, 560)):
            ramp = np.tile(np.linspace(25, 224, h)[:, None], (1, w))
            sky = np.ones_like(ramp, np.float32)
            with self.subTest(size=h):
                self.assertFalse(strokes(np.floor(ramp), sky=sky).any())
                self.assertFalse(strokes(ramp+rng.normal(0, 4, ramp.shape), sky=sky).any())

    def test_only_pale_atmospheric_areas_receive_ink(self):
        self.assertFalse(strokes(self.scene, base=-44.).any())
        empty = np.zeros_like(self.scene, np.float32)
        self.assertFalse(strokes(self.scene, sky=empty).any())

    def test_local_focus_does_not_extend_a_whole_cloud(self):
        delta = strokes(self.scene) != strokes(self.scene, focus=(.5, .4))
        self.assertTrue(delta.any())
        self.assertFalse(delta[:, :200].any() or delta[:, 360:].any())
