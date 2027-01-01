"""Local photo conversions use the same source grid as all export layers."""
from copy import deepcopy
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from koicut import regions
from koicut.converters import PHOTO_CATEGORIES, SCHEMES
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting
from koicut.render import paper
from koicut.storage import export_bundle


def scene():
    rgb = np.full((221, 321, 3), (210, 205, 192), np.uint8)
    rgb[55:, 20:180] = (69, 75, 105)
    for x in range(34, 170, 34):
        for y in range(65, 200, 39):
            rgb[y:y+19, x:x+16] = (238, 208, 147)
    cv2.line(rgb, (20, 200), (300, 90), (34, 30, 45), 2)
    cv2.circle(rgb, (220, 114), 58, (33, 105, 42), -1)
    noise = np.random.default_rng(16).normal(0, 9, rgb.shape)
    return np.clip(rgb+noise, 0, 255).astype(np.uint8)


def layers(work):
    for name in ("lines", "cuts", "zones", "restored", "emphasis", "deferred"):
        yield getattr(work, name)
    yield from work.masks.values()


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = scene()
        self.box = (89, 56, 230, 151)

    def assert_outside(self, old, edited, box):
        x0, y0, x1, y1 = box
        outside = np.ones(old.lines.shape, bool)
        outside[y0:y1, x0:x1] = False
        self.assertEqual(tuple(old.masks), tuple(edited.masks))
        for a, b in zip(layers(old), layers(edited)):
            if a is not None and b is not None:
                self.assertFalse(np.shares_memory(a, b))
            if a is None:
                a = np.zeros_like(outside)
            if b is None:
                b = np.zeros_like(outside)
            np.testing.assert_array_equal(a[outside], b[outside])

    def test_stacked_edits_undo_and_json_replay(self):
        first = prepare(self.rgb, converter="nature", polarity="auto", preset="studio",
                        smart_width=1, point=(.5, .5))
        original = deepcopy(first)
        a = regions.reprocess(first, self.box, "architecture", np.int64(98))
        b = regions.reprocess(a, [124, 10, 321, 196], "nature", 2)
        self.assert_outside(first, a, self.box)
        self.assert_outside(a, b, (124, 10, 321, 196))
        self.assertTrue((first.masks["均衡"] != a.masks["均衡"]).any())
        self.assertTrue((a.masks["均衡"] != b.masks["均衡"]).any())
        self.assertEqual(first.params, original.params)
        for old, saved in zip(layers(first), layers(original)):
            np.testing.assert_array_equal(old, saved)
        np.testing.assert_array_equal(first.rgb, original.rgb)
        self.assertEqual(a.params["regions"], [{"box": list(self.box),
                                                "converter": "architecture", "detail": 98}])
        entries = json.loads(json.dumps(b.params["regions"]))
        self.assertEqual(len(entries), 2)
        again = regions.replay(first, entries)
        for old, replayed in zip(layers(b), layers(again)):
            np.testing.assert_array_equal(old, replayed)
        self.assertEqual(b.params, again.params)
        self.assertIs(regions.replay(first, []), first)

    def test_context_focus_and_resolved_polarity(self):
        base = prepare(self.rgb, converter="nature", point=(.5, .5), polarity="auto")
        with patch.object(regions, "prepare", wraps=prepare) as convert:
            regions.reprocess(base, self.box, "architecture", 70)
            patch_rgb = convert.call_args.args[0]
            args = convert.call_args.kwargs
            ph, pw = patch_rgb.shape[:2]
            self.assertGreater(ph, 95)
            self.assertGreater(pw, 141)
            self.assertLess(pw, self.rgb.shape[1])
            x, y = args["point"]
            np.testing.assert_array_equal(patch_rgb[round(y*(ph-1)), round(x*(pw-1))],
                                          self.rgb[110, 160])
            self.assertEqual(args["polarity"], base.params["technique"])
            regions.reprocess(base, (155, 111, 156, 112), "architecture", 40)
            self.assertIsNone(convert.call_args.kwargs["point"])

    def test_full_selection_matches_direct_conversion(self):
        settings = dict(polarity="hybrid", preset="studio", denoise=1, stroke=1,
                        background=35, bias=3, mode="fine", trace_limit=7, smart_width=1)
        base = prepare(self.rgb, converter="nature", **settings)
        direct = prepare(self.rgb, converter="architecture", detail=79, **settings)
        result = regions.reprocess(base, (0, 0, 321, 221), "architecture", 79)
        for target, actual in zip(layers(direct), layers(result)):
            np.testing.assert_array_equal(target, actual)

    def test_shared_seam_on_source_edge_and_deferred_coordinates(self):
        rgb = np.full_like(self.rgb, 245)
        rgb[64:] = 15
        base = prepare(rgb, converter="nature", repair=False)
        patch_work = prepare(rgb[20:], converter="nature", repair=False)
        for layer in (base.lines, *base.masks.values()):
            layer[:] = False
        for layer in (patch_work.lines, *patch_work.masks.values()):
            layer[:] = True
        # A selection covering the whole width starts four rows before the
        # photograph's edge. The patch has 40 extra rows above the selection.
        patch_work.deferred = np.zeros_like(patch_work.lines)
        patch_work.deferred[62, 30:33] = True
        with patch.object(regions, "prepare", return_value=patch_work):
            result = regions.reprocess(base, (0, 60, 321, 221), "nature", 60)
        for layer in (result.lines, *result.masks.values()):
            self.assertFalse(layer[:64].any())
            self.assertTrue(layer[64:].all())
        self.assertEqual(result.params["deferred_pixels"], 3)
        self.assertEqual(result.params["deferred_points"], [[30, 82, 3]])
        self.assertEqual(result.params["deferred_strokes"], 1)
        cleared = regions.reprocess(result, (0, 0, 321, 221), "nature", 60)
        self.assertIsNone(cleared.deferred)
        self.assertNotIn("deferred_points", cleared.params)

    def test_photo_sources_and_manual_targets(self):
        for source in PHOTO_CATEGORIES:
            with self.subTest(source=source):
                base = prepare(self.rgb, converter=source)
                target = source if source not in ("mixed", "auto") else "portrait"
                result = regions.reprocess(base, self.box, target, 80)
                self.assert_outside(base, result, self.box)
                self.assertEqual(result.params["converter"], source)
                self.assertEqual(result.params.get("converter_info"), base.params.get("converter_info"))

    def test_local_people_retain_scene_across_all_layers_and_replay(self):
        base = prepare(self.rgb, converter="nature", polarity="hybrid", preset="studio",
                       smart_width=1, denoise=2)

        def group(rgb, gray):
            matte = np.zeros_like(gray)
            matte[50:124, 76:116] = 1
            matte[66:84, 149:156] = 1  # A second, distant figure without a face.
            return matte

        with patch.object(regions.face, "locate_group", return_value=()), \
                patch.object(regions.subject, "group_foreground", side_effect=group):
            local, src, figures = regions._convert(base, self.box, "people", 90)
            self.assertTrue(figures[33, 112])
            self.assertFalse(figures[:, :19].any())
            result = regions.reprocess(base, self.box, "people", 90)
            again = regions.replay(base, result.params["regions"])
        self.assert_outside(base, result, self.box)
        dest = np.s_[56:151, 89:230]
        changed = result.masks["均衡"][dest] != base.masks["均衡"][dest]
        self.assertTrue(changed.any())
        self.assertFalse(changed[~figures].any())
        for a, b, c in zip(layers(base), layers(result), layers(again)):
            np.testing.assert_array_equal(b, c)
            if a is None:
                a = np.zeros_like(base.lines)
            if b is not None:
                np.testing.assert_array_equal(a[dest][~figures], b[dest][~figures])
        for mask in result.masks.values():
            self.assertTrue(mask[result.lines].all())
            self.assertFalse(mask[result.cuts].any())
        np.testing.assert_array_equal(result.masks["均衡"][dest][33, 112],
                                      local.masks["均衡"][src][33, 112])

    def test_portrait_hair_outside_face_is_included_and_no_matte_keeps_strokes(self):
        base = prepare(self.rgb, converter="architecture", polarity="positive")
        box = (94., 76., 35., 41.)
        landmarks = np.array([[102, 90], [121, 90], [112, 97], [104, 107], [119, 107]],
                             np.float32)

        def hair(rgb, gray, centre):
            matte = np.zeros_like(gray)
            matte[51:114, 91:132] = 1
            return matte

        with patch.object(regions.portrait, "_region", return_value=(box, landmarks, "auto", ())), \
                patch.object(regions.subject, "foreground", side_effect=hair):
            _, _, use = regions._convert(base, self.box, "portrait", 95)
            self.assertTrue(use[16, 70])  # Scalp is 20 px above the face.
            self.assertFalse(use[16, 10])
        with patch.object(regions.face, "locate", return_value=None), \
                patch.object(regions.face, "locate_group", return_value=()), \
                patch.object(regions.subject, "group_foreground", return_value=None):
            for converter in ("portrait", "people"):
                local, src, use = regions._convert(base, self.box, converter, 95)
                self.assertTrue(use.any())
                np.testing.assert_array_equal(use, local.lines[src])
                result = regions.reprocess(base, self.box, converter, 95)
                self.assertTrue(result.masks["均衡"][base.masks["均衡"]].all())

    def test_full_width_and_height_keep_regular_person_conversion(self):
        base = prepare(self.rgb, converter="architecture", polarity="negative")
        with patch.object(regions, "_figures", side_effect=AssertionError):
            for converter in ("people", "portrait"):
                direct = prepare(self.rgb, converter=converter, polarity="negative")
                result = regions.reprocess(base, (0, 0, 321, 221), converter, 50)
                for actual, expected in zip(layers(result), layers(direct)):
                    np.testing.assert_array_equal(actual, expected)

    def test_all_layers_and_export_composition(self):
        for technique in ("positive", "negative", "hybrid"):
            with self.subTest(technique=technique), TemporaryDirectory() as folder:
                base = prepare(self.rgb, converter="nature", polarity=technique,
                               preset="studio", smart_width=2)
                work = regions.reprocess(base, self.box, "architecture", 90)
                self.assert_outside(base, work, self.box)
                self.assertEqual(tuple(work.masks), SCHEMES["studio"])
                for mask in work.masks.values():
                    self.assertTrue((mask[work.lines] == (technique != "negative")).all())
                    if work.cuts is not None:
                        self.assertFalse(mask[work.cuts].any())
                if work.zones is not None:
                    self.assertEqual(work.params["dark_fraction"], (work.zones >= 128).mean())
                for k, layer in (("restored", work.restored), ("deferred", work.deferred),
                                 ("emphasized", work.emphasis)):
                    self.assertEqual(work.params[k+"_pixels"], np.count_nonzero(layer))
                for x, y, _ in work.params.get("deferred_points", []):
                    self.assertTrue(work.deferred[y, x])
                overlay, report = work.check("均衡", 280, 0)
                path = export_bundle(folder, work.lines, work.masks, "均衡", overlay, report,
                                     cuts=work.cuts, zones=work.zones, restored=work.restored,
                                     emphasis=work.emphasis, deferred=work.deferred)
                saved = json.loads((path/"检测记录.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["regions"], work.params["regions"])
                canvas = Image.new("RGBA", (321, 221), "black" if work.params["negative"] else "white")
                for pattern in ("03_*.png", "02_*.png", "02b_*.png"):
                    for file in path.glob(pattern):
                        with Image.open(file) as layer:
                            canvas.alpha_composite(layer)
                np.testing.assert_array_equal(np.asarray(canvas.convert("L")), paper(work.masks["均衡"]))

    def test_invalid_requests_and_cancel(self):
        base = prepare(self.rgb, converter="nature")
        for box in (None, [0, 1], (0, 0, 322, 221), (0, -1, 4, 4), (1, 1, 1, 3),
                    (False, 0, 2, 2), (1.3, 2, 4, 4)):
            with self.assertRaises(ValueError):
                regions.reprocess(base, box, "nature", 50)
        for converter in ("mixed", "auto", "illustration", "unknown", None):
            with self.assertRaises(ValueError):
                regions.reprocess(base, self.box, converter, 50)
        for detail in (True, -1, 101, "5", 1.5):
            with self.assertRaises(ValueError):
                regions.reprocess(base, self.box, "nature", detail)
        with self.assertRaises(ValueError):
            regions.reprocess(prepare(self.rgb, mode="inspect"), self.box, "nature", 0)
        for entries in (None, [{}], "x", [{"box": []}]):
            with self.assertRaises(ValueError):
                regions.replay(base, entries)

        def stop(value, message):
            if value == 74:
                raise Cancelled()

        with reporting(stop), self.assertRaises(Cancelled):
            regions.reprocess(base, self.box, "nature", 50)
        self.assertNotIn("regions", base.params)
