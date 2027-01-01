"""Generated paper scans and graphic accents, without third-party images."""
import unittest
from unittest.mock import patch

import numpy as np

from koicut.denoise import paper_grain
from koicut.pipeline import prepare


def scan():
    gray = np.full((240, 350), 20, np.uint8)
    rng = np.random.default_rng(7)
    gray[20:-20, 20:-20] = np.clip(rng.normal(225, 8, (200, 310)), 0, 255)
    gray[99:101, 35:-35] -= 26
    gray[130:133, 35:-35] = 25
    gray[160:162, 35:-35] = 255
    return gray


class AdaptiveGrainTests(unittest.TestCase):
    def test_faint_lines_survive_on_noisy_paper(self):
        gray = scan()
        original = gray.copy()
        out = paper_grain(gray)
        np.testing.assert_array_equal(original, gray)
        sky = np.s_[30:75, 30:-30]
        self.assertLess(out[sky].std(), gray[sky].std() * .5)
        self.assertLess(out[99, 45:-45].mean(), 205)
        np.testing.assert_array_equal(out[130, 45:-45], gray[130, 45:-45])
        np.testing.assert_array_equal(out[160, 45:-45], gray[160, 45:-45])

    def test_sparse_stars_and_shadow_detail_are_untouched(self):
        gray = np.full((200, 260), 224, np.uint8)
        gray[:, :130] = np.random.default_rng(4).integers(35, 90, (200, 130))
        gray[7::20, 8:130:20] = 241
        gray[9::20, 144::20] = 192
        np.testing.assert_array_equal(paper_grain(gray), gray)
        np.testing.assert_array_equal(paper_grain(gray[:1, :1]), gray[:1, :1])

    def test_strip_boundary_matches_single_pass(self):
        # A 1000 px row puts the first strip boundary at y = 1000.
        gray = np.random.default_rng(10).integers(209, 245, (1040, 1000), dtype=np.uint8)
        result = paper_grain(gray)
        window = paper_grain(gray[960:])
        np.testing.assert_array_equal(result[980:1020], window[20:60])
        gray -= 65
        result = paper_grain(gray, negative=True)
        window = paper_grain(gray[960:], negative=True)
        np.testing.assert_array_equal(result[980:1020], window[20:60])
        self.assertLess(result[980:1020].std(), gray[980:1020].std() * .6)

    def test_pipeline_preserves_thin_ink_and_uses_the_requested_scope(self):
        rgb = np.repeat(scan()[..., None], 3, axis=2)
        for mode, module in (("negative", "intaglio"), ("hybrid", "hybrid")):
            with self.subTest(mode=mode), patch(
                    "koicut." + module + ".paper_grain", wraps=paper_grain) as grain:
                work = prepare(rgb, polarity=mode, denoise=2)
                mask = work.masks["均衡"]
                self.assertGreater(mask[99, 45:-45].mean(), .70)
                self.assertTrue(mask[130, 45:-45].all())
                self.assertFalse(mask[160, 45:-45].any())
                self.assertLess(mask[30:75, 30:-30].mean(), .001)
                prepare(rgb, polarity=mode, denoise=2, guide=rgb)
                prepare(rgb, polarity=mode, denoise=1)
                prepare(rgb, polarity=mode, mode="scan", denoise=2)
                grain.assert_called_once()
