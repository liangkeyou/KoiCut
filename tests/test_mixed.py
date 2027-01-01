"""Automatic photo routing, bounded substudies and continuous composition."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from koicut.converters import bodies, face, mixed
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting


class MixedPhotoTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(16).integers(0, 256, (180, 270, 3), dtype=np.uint8)
        self.body = np.zeros(self.rgb.shape[:2], np.float32)
        self.built = self.body.copy()
        self.sky = self.body.copy()
        self.locate = self.enterContext(patch.object(face, "locate_group", return_value=()))
        self.segment = self.enterContext(patch.object(mixed.subject, "group_foreground", return_value=None))
        self.enterContext(patch.object(mixed.habitat, "analyze", return_value=(self.built, self.sky)))
        self.person = face.Face((26, 36, 69, 82), np.array(
            [[43, 68], [78, 68], [60, 83], [48, 101], [74, 101]], np.float32), .97)

    def test_single_scene_uses_manual_converter_exactly(self):
        for expect in ("nature", "architecture"):
            if expect == "architecture":
                self.built[50:] = .9
                self.sky[:50] = 1.
            auto = prepare(self.rgb, converter="auto", preset="studio", polarity="auto")
            manual = prepare(self.rgb, converter=expect, preset="studio", polarity="auto")
            self.assertEqual(auto.params["converter_info"]["applied"], expect)
            for k, mask in manual.masks.items():
                np.testing.assert_array_equal(auto.masks[k], mask)
            np.testing.assert_array_equal(auto.lines, manual.lines)

    def test_person_present_or_absent_and_no_identity_data(self):
        self.locate.return_value = (self.person,)
        self.assertEqual(mixed.recommend(self.rgb)["recommended"], "portrait")
        self.locate.return_value = ()
        self.body[:, :180] = .9
        self.segment.return_value = self.body
        with patch.object(bodies, "locate", return_value=(bodies.Body((0, 0, 180, 180), .8),)):
            self.assertEqual(mixed.recommend(self.rgb)["recommended"], "people")
        with patch.object(bodies, "locate", return_value=()):
            info = mixed.recommend(self.rgb)
            self.assertEqual(info["recommended"], "nature")
            self.assertNotIn("landmarks", json.dumps(info))

    def test_unsupported_blobs_do_not_join_a_small_body(self):
        self.segment.return_value = np.ones_like(self.body)
        with patch.object(bodies, "locate", return_value=(bodies.Body((72, 51, 50, 45), .8),)):
            a = mixed._analyze(self.rgb).human
        self.assertEqual(a[70, 90], 1.)
        self.assertFalse(a[125:].any())
        self.assertTrue(np.any((a > .1) & (a < .9)))

    def test_heterogeneous_scene_invokes_each_exposure_then_one_render(self):
        self.locate.return_value = (self.person,)
        self.body[:, :114] = .9
        self.segment.return_value = self.body
        self.sky[:31, 120:] = 1.
        self.built[60:, 148:228] = 1.
        original = self.rgb.copy()
        steps = []
        calls = [self.enterContext(patch.object(module, method, wraps=getattr(module, method)))
                 for module, method in ((mixed.nature, "_study"), (mixed.architecture, "_study"),
                                        (mixed.people, "_expose"), (mixed.portrait, "_study"),
                                        (mixed.photo, "render"))]
        with reporting(lambda n, s: steps.append(n) if n is not None else None):
            work = prepare(self.rgb, converter="mixed", preset="studio", polarity="hybrid",
                           denoise=2, background=0, point=(.73, .8))
        self.assertEqual(steps, sorted(steps))
        for call in calls:
            call.assert_called_once()
        self.segment.assert_called_once()
        self.assertTrue(np.array_equal(self.rgb, original))
        info = work.params["converter_info"]
        self.assertEqual(info["applied"], "mixed")
        self.assertEqual(info["faces"], 1)
        self.assertTrue(all(0. < v < 1. for v in info["shares"].values()))
        self.assertAlmostEqual(sum(info["shares"].values()), 1., places=5)
        json.dumps(work.params)
        self.assertEqual(len(work.masks), 6)
        self.assertFalse((work.lines & work.cuts).any())
        for mask in work.masks.values():
            self.assertTrue(mask[work.lines].all())
            self.assertFalse(mask[work.cuts].any())

    def test_automatic_mixed_matches_forced_mixed_in_all_cutting_modes(self):
        self.built[:, :78] = 1.
        for polarity in ("positive", "negative", "hybrid", "auto"):
            auto = prepare(self.rgb, converter="auto", polarity=polarity)
            manual = prepare(self.rgb, converter="mixed", polarity=polarity)
            self.assertEqual(auto.params["converter_info"]["applied"], "mixed")
            for key, mask in manual.masks.items():
                np.testing.assert_array_equal(mask, auto.masks[key])

    def test_silhouette_keeps_dark_core(self):
        self.rgb[:] = 225
        self.rgb[32:150, 100:138] = 2
        self.body[32:150, 100:138] = 1.
        self.segment.return_value = self.body
        with patch.object(bodies, "locate", return_value=(bodies.Body((100, 32, 38, 118), .8),)):
            work = prepare(self.rgb, converter="mixed")
        self.assertGreater(work.masks["均衡"][50:125, 105:130].mean(), .98)

    def test_unsupported_input_and_cancellation(self):
        for key in ("mixed", "auto"):
            with self.assertRaises(ValueError):
                prepare(self.rgb, converter=key, guide=self.rgb)
            with self.assertRaises(ValueError):
                prepare(self.rgb, converter=key, mode="scan")

        def abort(percent, message):
            if percent is not None and percent >= 26:
                raise Cancelled()

        with reporting(abort), self.assertRaises(Cancelled):
            prepare(self.rgb, converter="mixed")
