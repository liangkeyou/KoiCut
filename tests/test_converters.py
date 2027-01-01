"""A test algorithm can reuse the studio workflow without drawing logic."""
import json
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from koicut import converters
from koicut.converters import Draft, SCHEMES, TECHNIQUES
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting
from koicut.storage import export_bundle, paper
from koicut.trials import compare_techniques, trial_inputs


def _stripe(rgb, guide, options):
    """Test-only rasterizer with its own automatic choice and no line extraction."""
    technique = "hybrid" if options.polarity == "auto" else options.polarity
    retained = np.zeros(rgb.shape[:2], bool)
    retained[3:-3, 4:12] = True
    ink = np.zeros_like(retained)
    ink[3:-3, 4] = True
    white = np.zeros_like(ink)
    white[3:-3, 12] = True
    mixed = technique == "hybrid"
    return Draft(technique=technique, lines=white if technique == "negative" else ink,
                 masks={name: retained.copy() for name in SCHEMES[options.preset]},
                 cuts=white if mixed else None,
                 zones=white.astype(np.uint8)*128 if mixed else None,
                 metadata={"components": 123, "mm_per_pixel": 456})


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((64, 80, 3), 234, np.uint8)
        self.convert = Mock(side_effect=_stripe)
        self.enterContext(patch.dict(converters._CONVERTERS, {"test-stripe": self.convert}))

    def test_trial_and_full_size_use_the_same_algorithm(self):
        settings = dict(converter="test-stripe", polarity="auto", stroke=2, trace_limit=8)
        guide = self.rgb.copy()
        thumb, size, scaled = trial_inputs(self.rgb, guide, settings, 40)
        with patch("koicut.converters.illustration._automatic", side_effect=AssertionError), \
                patch("koicut.converters.illustration._screen_pitch", side_effect=AssertionError):
            work = prepare(self.rgb, guide=guide, denoise=2, smart_width=2, **settings)
            self.assertIsNone(work.emphasis)
            self.assertEqual(work.params["technique"], "hybrid")
            self.assertEqual(work.params["converter"], "test-stripe")
            self.assertIs(self.convert.call_args.args[1], guide)
            trials = compare_techniques(thumb, scaled)
        self.assertEqual(size, (80, 64))
        self.assertEqual(list(trials), list(TECHNIQUES))
        self.assertEqual(self.convert.call_count, 4)
        for mode, call in zip(TECHNIQUES, self.convert.call_args_list[1:]):
            rgb, ref, opts = call.args
            self.assertEqual(rgb.shape, ref.shape)
            self.assertEqual((opts.polarity, opts.trace_limit, opts.stroke), (mode, 4, 1))
            self.assertEqual(tuple(trials[mode]), SCHEMES["studio"])

    def test_custom_draft_roundtrips_all_layer_conventions(self):
        for mode in TECHNIQUES:
            with self.subTest(mode=mode), TemporaryDirectory() as temp:
                w = prepare(self.rgb, converter="test-stripe", polarity=mode)
                overlay, record = w.check("均衡", 80, 0)
                folder = export_bundle(temp, w.lines, w.masks, "均衡", overlay, record,
                                       cuts=w.cuts, zones=w.zones)
                params = json.loads((folder/"检测记录.json").read_text(encoding="utf8"))
                self.assertEqual(params["converter"], "test-stripe")
                self.assertEqual(params["components"], 1)
                self.assertEqual(params["mm_per_pixel"], 1.)
                self.assertEqual(params["converter_info"]["components"], 123)
                canvas = Image.new("RGBA", self.rgb.shape[1::-1],
                                   "black" if params["negative"] else "white")
                for pattern in ("03_*.png", "02_*.png", "02b_*.png"):
                    for path in folder.glob(pattern):
                        with Image.open(path) as layer:
                            canvas.alpha_composite(layer)
                np.testing.assert_array_equal(canvas.convert("L"), paper(w.masks["均衡"]))

    def test_no_silent_fallback_and_inspection_is_independent(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            prepare(self.rgb, converter="missing")
        work = prepare(self.rgb, "inspect", converter="missing")
        self.assertIsNone(work.lines)
        self.assertNotIn("converter", work.params)
        self.assertEqual(prepare(self.rgb).params["converter"], "illustration")

    def test_malformed_drafts_rejected_before_shared_emphasis(self):
        prepare(self.rgb, converter="test-stripe")
        draft = _stripe(*self.convert.call_args.args)
        self.convert.side_effect = None
        bad = [replace(draft, technique="negative"),
               replace(draft, cuts=draft.lines),
               replace(draft, technique="hybrid", cuts=draft.lines),
               replace(draft, lines=draft.lines[1:]),
               replace(draft, restored=draft.lines.astype(np.uint8)),
               replace(draft, masks={"missing": draft.lines}),
               replace(draft, masks={**draft.masks, "均衡": draft.lines[:, 1:]})]
        with patch("koicut.pipeline.emphasize", side_effect=AssertionError):
            for i, invalid in enumerate(bad):
                self.convert.return_value = invalid
                with self.subTest(i=i), self.assertRaises(ValueError):
                    prepare(self.rgb, converter="test-stripe", smart_width=2,
                            polarity="auto" if invalid.technique == "hybrid" else "positive")

    def test_cancellation_aborts_shared_processing(self):
        def stop(percent, message):
            if percent == 68:
                raise Cancelled()

        with self.assertRaises(Cancelled), reporting(stop):
            prepare(self.rgb, converter="test-stripe")
        self.convert.assert_called_once()
