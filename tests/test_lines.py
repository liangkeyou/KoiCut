import unittest

import numpy as np

from koicut.lines import extract


def rgb(gray):
    return np.repeat(gray[..., None], 3, axis=2)


class LineTests(unittest.TestCase):
    def test_single_filled_stroke_on_tone_boundary(self):
        image = np.full((80, 120), 240, np.uint8)
        image[:, 60:] = 150
        image[37:44, 10:110] = 25
        mask = extract(rgb(image))
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(mask, image == 25)

    def test_shadow_and_grain(self):
        y, x = np.indices((256, 256))
        shadow = 65 * np.exp(-((x - 130)**2 + (y - 100)**2) / 5000)
        noise = np.random.default_rng(12).normal(0, 5, shadow.shape)
        image = (230 - shadow + noise).astype(np.uint8)
        image[125, 20:235] = 40
        mask = extract(rgb(image), mode="clean")
        self.assertTrue(mask[125, 20:235].all())
        self.assertLess(mask.sum(), 225)

    def test_pencil_and_detail(self):
        image = np.full((60, 90), 245, np.uint8)
        image[30, 5:85] = 225
        for mode in ("scan", "fine"):
            self.assertTrue(extract(rgb(image), mode)[30, 10:80].all())
        self.assertFalse(extract(rgb(image), detail=0).any())
        self.assertTrue(extract(rgb(image), detail=100)[30, 10:80].all())

    def test_repair_needs_continuous_pixel_evidence(self):
        image = np.full((40, 100), 255, np.uint8)
        image[20, 5:95] = 0
        image[20, 15:17] = 248
        image[20, 30] = 255
        image[20, 45:48] = 248
        image[20, 70:72] = [248, 255]
        original = extract(rgb(image), repair=False)
        repaired = extract(rgb(image))
        self.assertFalse(original[20, 15:17].any())
        expected = original.copy()
        expected[20, 15:17] = True
        np.testing.assert_array_equal(repaired, expected)
        self.assertFalse(repaired[image == 255].any())

    def test_no_wraparound_or_specks(self):
        image = np.full((48, 60), 230, np.uint8)
        image[:, :12] = 90
        image[25, 40] = 0
        for mode in ("clean", "balanced", "fine", "scan"):
            self.assertFalse(extract(rgb(image), mode).any())

    def test_invalid_input(self):
        image = np.zeros((10, 10, 3), np.uint8)
        for bad in (image[..., 0], image.astype(float), image[:0]):
            with self.assertRaises(ValueError):
                extract(bad)
        for options in ({"mode": "other"}, {"detail": -1}, {"detail": 101}):
            with self.assertRaises(ValueError):
                extract(image, **options)


if __name__ == "__main__":
    unittest.main()
