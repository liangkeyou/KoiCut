import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from koicut import precision as p
from koicut.progress import Cancelled, reporting


def reference(mask):
    ink = mask.astype(np.uint8)
    void = np.pad(1-ink, 1, constant_values=1)
    return dict(pieces=cv2.connectedComponents(ink, connectivity=4)[0]-1,
                holes=cv2.connectedComponents(void, connectivity=8)[0]-2)


class SmoothTests(unittest.TestCase):
    def test_nodes_and_roundtrip(self):
        y, x = np.ogrid[:200, :200]
        for mask in (x < y, (x-100)**2+(y-100)**2 < 90**2):
            plain = p.outline(mask)
            model = p.outline(mask, smooth=True)
            s = model.stats
            self.assertFalse(plain.stats["smooth"])
            self.assertEqual(s["baseline_nodes"], plain.stats["nodes"])
            self.assertLess(s["nodes"], s["baseline_nodes"]*.5)
            self.assertGreater(s["long_curves"], 100)
            self.assertEqual(s["nodes"], sum(op in ("L", "C") for op, _ in p._commands(model.path)))
            self.assertNotIn("fallback_pixels", s)
            self.assertEqual(s["roundtrip_errors"], 0)
            self.assertLessEqual(s["max_deviation_px"], .32)
            big = model.raster((1600, 1600)) < 128
            np.testing.assert_array_equal(big[4::8, 4::8], mask)
            self.assertEqual(reference(big), reference(mask))
            self.assertEqual(p.preview(mask, None, .32, (99, 99), smooth=True)[1], s)

    def test_actual_cubics_against_source_edges(self):
        # Independently sample exported controls and both directions of error.
        y, x = np.ogrid[:33, :46]
        mask = (x-22)**2+2*(y-16)**2 < 210
        polygon = np.array([list(map(float, args.split())) for op, args in
                            p._commands(p.outline(mask, 0).path) if op in ("M", "L")])
        lo = np.minimum(polygon[:-1], polygon[1:])
        hi = np.maximum(polygon[:-1], polygon[1:])
        for tol in (.15, .32, .35):
            model = p.outline(mask, tol, smooth=True)
            samples = []
            t = np.linspace(0, 1, 401)[:, None]
            for op, args in p._commands(model.path):
                pts = np.fromstring(args, sep=" ").reshape(-1, 2) if args else []
                if op == "C":
                    a, b, end = pts
                    arc = ((1-t)**3*last + 3*(1-t)**2*t*a + 3*(1-t)*t*t*b + t**3*end)
                    gap = np.maximum(np.maximum(lo-arc[:, None], arc[:, None]-hi), 0)
                    self.assertLessEqual(np.linalg.norm(gap, axis=2).min(1).max(), tol+1e-6)
                    samples.append(arc)
                elif op == "L":
                    samples.append(last*(1-t)+pts[0]*t)
                if len(pts):
                    last = pts[-1]
            cloud = np.concatenate(samples)
            for corner in polygon:
                self.assertLessEqual(np.linalg.norm(cloud-corner, axis=1).min(), tol+.001)

    def test_shallow_stairs_have_long_spans_and_shared_tangents(self):
        y, x = np.ogrid[:50, :200]
        mask = x < 6*y
        model = p.outline(mask, smooth=True)
        spans = joins = 0
        tangent = None
        for op, args in p._commands(model.path):
            if op == "Z":
                break
            pts = np.fromstring(args, sep=" ").reshape(-1, 2)
            if op == "C" and abs(pts[-1, 0]-last[0]) >= 6:
                spans += 1
                if tangent is not None:
                    np.testing.assert_allclose(pts[0]-last, tangent)
                    joins += 1
                tangent = pts[-1]-pts[-2]
            else:
                tangent = None
            last = pts[-1]
        self.assertGreater(spans, 25)
        self.assertGreater(joins, 24)
        self.assertEqual(model.stats["roundtrip_errors"], 0)

    def test_protected_features_and_contact(self):
        mask = np.zeros((82, 100), bool)
        mask[3:75, 4:44] = mask[3:75, 45:94] = True
        mask[29, 44] = True
        mask[10:55, 50:87] = False
        mask[31, 18] = False
        mask[20:42, 57:79] = np.tri(22, dtype=bool)
        mask[75:81, 94:] = np.eye(6, dtype=bool)
        for tol in (0, .15, .32, .35):
            model = p.outline(mask, tol, smooth=True)
            hi = model.raster((800, 656)) < 128
            self.assertEqual(reference(hi), reference(mask))
            np.testing.assert_array_equal(hi[4::8, 4::8], mask)
            for y, x in ((3, 4), (31, 18), (28, 44), (29, 44), (75, 94)):
                self.assertTrue(np.all(hi[y*8:y*8+8, x*8:x*8+8] == mask[y, x]))
            if not tol:
                np.testing.assert_array_equal(hi, mask.repeat(8, 0).repeat(8, 1))

    def test_frontier_rejoins_and_diagonal_voids(self):
        rng = np.random.default_rng(5)
        for rows in (1, 3, 11):
            for density in (.2, .5, .8):
                mask = rng.random((63, 79)) < density
                with patch.object(p, "_STRIP_PIXELS", rows*79):
                    self.assertEqual(p.topology(mask), reference(mask))

    def test_strip_output_and_png_streams(self):
        y, x = np.ogrid[:80, :96]
        mask = (x-50)**2+(y-40)**2 < 33**2
        rgb = np.random.default_rng(2).integers(0, 256, (80, 96, 3), dtype=np.uint8)
        size = (192, 160)
        model = p.outline(mask, .32, rgb, smooth=True)
        expected = model.raster(size)
        aa = model.raster(size, aa=True)
        opts = dict(mode=2, custom=0, tolerance=.32, smooth=True, vectors=False, color=True)
        with tempfile.TemporaryDirectory() as temp, patch.object(p, "_STRIP_PIXELS", 192*7):
            folder = Path(temp)
            stats = p.enhance(folder, mask, rgb, .2, opts)
            self.assertNotIn("raster_fallback", stats)
            self.assertEqual(stats["raster_topology"], reference(mask))
            for filename in (next(folder.glob("*.tif")), next(folder.glob("13_放*.png"))):
                with Image.open(filename) as im:
                    np.testing.assert_array_equal(np.asarray(im.convert("L")), expected)
            with Image.open(next(folder.glob("13_抗*.png"))) as im:
                np.testing.assert_allclose(np.asarray(im), aa, atol=1)
            with Image.open(next(folder.glob("14*.png"))) as im:
                im.load()
                np.testing.assert_array_equal(np.asarray(im), np.asarray(p.enlarge_rgb(rgb, size)))

    def test_rejected_raster_and_cooperative_cancel(self):
        mask = np.tri(61, 79, dtype=bool)
        opts = dict(mode=4, custom=0, tolerance=.32, smooth=True, vectors=False, color=False)
        render = p.Outline._render

        def damaged(self, size, *args):
            strip = render(self, size, *args)
            if size[0] == 316:
                strip[:] = 255
            return strip

        with tempfile.TemporaryDirectory() as temp, patch.object(p.Outline, "_render", damaged):
            stats = p.enhance(Path(temp), mask, None, .1, opts)
            self.assertTrue(stats["raster_fallback"])
            self.assertGreater(stats["rejected_centres"], 0)
            self.assertEqual(stats["raster_topology"], reference(mask))

        def cancel(*args):
            raise Cancelled

        model = p.outline(mask, smooth=True)
        with reporting(cancel):
            with self.assertRaises(Cancelled):
                model.raster((316, 244))
            with self.assertRaises(Cancelled):
                p.outline(mask, smooth=True)
