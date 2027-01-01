import unittest

import numpy as np

from koicut.lighting import complex_lighting


def _rgb(values):
    gray = np.clip(values, 0, 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


class LightingTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[0:1:256j, 0:1:320j]

    def spot(self, x, y, radius):
        distance = (self.x - x)**2 + (self.y - y)**2
        return np.exp(-distance / (2 * radius**2))

    def test_mixed_light_pools_across_resolutions(self):
        values = 18 + 215 * self.spot(.27, .30, .13) + 186 * self.spot(.72, .63, .16)
        rgb = _rgb(values)
        original = rgb.copy()
        for view in (rgb, rgb[::2, ::2], np.repeat(np.repeat(rgb, 3, 0), 3, 1)):
            self.assertIs(complex_lighting(view), True)
        np.testing.assert_array_equal(rgb, original)

    def test_backlit_shadows_and_dappled_light(self):
        backlit = 230 - 200 * self.spot(.26, .36, .14) - 210 * self.spot(.74, .68, .14)
        dappled = 128 + 110 * np.cos(self.x * 16) * np.sin(self.y * 16)
        self.assertTrue(complex_lighting(_rgb(backlit)))
        self.assertTrue(complex_lighting(_rgb(dappled)))
        self.assertFalse(complex_lighting(_rgb(dappled * .25)))

    def test_window_and_smaller_pools_of_indirect_light(self):
        window = 24 + 225 * self.spot(.81, .25, .14)
        reflections = (110 * self.spot(.51, .63, .095) + 120 * self.spot(.2, .19, .068)
                       + 112 * self.spot(.12, .77, .073))
        self.assertFalse(complex_lighting(_rgb(window)))
        self.assertTrue(complex_lighting(_rgb(window + reflections)))
        self.assertFalse(complex_lighting(_rgb(20 + self.y * 80 + 195 * self.spot(.5, .5, .11))))

    def test_single_light_and_gradients(self):
        for values in (self.x * 255, (self.x + self.y) * 125,
                       245 * self.spot(.64, .52, .15), 255 - 220 * self.spot(.5, .5, .25),
                       240 * self.spot(.25, .25, .15), 255 - 240 * self.spot(.4, .4, .3)):
            self.assertFalse(complex_lighting(_rgb(values)))

    def test_flat_paint_and_line_art(self):
        y, x = np.indices((820, 1140))
        cells = ((x // 120 + 2 * (y // 140)) % 4)
        palette = np.array([[10, 6, 7], [240, 230, 200], [45, 90, 60], [195, 85, 40]], np.uint8)
        self.assertFalse(complex_lighting(palette[cells]))
        lines = ((x + 2 * y) % 7 == 0) | (cells == 1)
        self.assertFalse(complex_lighting(_rgb(lines * 255)))

    def test_subject_on_plain_dark_or_light_background(self):
        subject = ((self.x - .5) / .3)**2 + ((self.y - .5) / .45)**2 < 1
        shading = 128 + 100 * np.cos(18 * self.x) * np.sin(14 * self.y)
        for background in (12, 240):
            self.assertFalse(complex_lighting(_rgb(np.where(subject, shading, background))))

    def test_noise_uniform_and_small_images(self):
        noise = np.random.default_rng(42).integers(0, 256, (256, 320, 3), dtype=np.uint8)
        self.assertFalse(complex_lighting(noise))
        self.assertFalse(complex_lighting(np.full_like(noise, (20, 15, 18))))
        self.assertFalse(complex_lighting(noise[:4]))
