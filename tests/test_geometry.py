import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QFileDialog

from koicut.geometry import Geometry, local_width
from koicut.geometry_ui import GeometryDialog


def drawing():
    mask = np.zeros((120, 160), bool)
    mask[:, 20:32] = True
    mask[40:80, 90:110] = True
    rgb = np.full((*mask.shape, 3), 255, np.uint8)
    cv2.polylines(rgb, [np.int32([[31, 60], [60, 35], [90, 60]])], False, (0, 0, 0), 2)
    return rgb, mask


class GeometryTests(unittest.TestCase):
    def test_ink_precedes_shortcut_and_only_guides_export(self):
        rgb, mask = drawing()
        originals = rgb.copy(), mask.copy()
        g = Geometry(mask, 80)
        routes = g.routes(rgb, g.largest[0])
        self.assertGreaterEqual(len(routes), 2)
        self.assertGreater(routes[0].ink, .9)
        self.assertGreater(routes[0].length_mm, min(r.length_mm for r in routes))
        for r in routes:
            self.assertEqual(g.labels[tuple(r.points[0][::-1])], g.largest[0])
            self.assertEqual(g.labels[tuple(r.points[-1][::-1])], g.main)
            layer = np.asarray(g.layer(r))
            self.assertEqual(layer.shape, (120, 160, 4))
            self.assertFalse(layer[mask, 3].any())
            self.assertEqual(np.count_nonzero(layer[:, :, 3])*.25, r.area_mm2)
            self.assertGreater(r.area_mm2, 0)
        np.testing.assert_array_equal(rgb, originals[0])
        np.testing.assert_array_equal(mask, originals[1])

    def test_topology_and_widths(self):
        _, mask = drawing()
        self.assertEqual(local_width(mask, 21, 50), 12)
        self.assertEqual(local_width(mask, 43, 50), 58)
        self.assertIsNone(local_width(mask, 0, 0))
        mask[45:70, 95:105] = False
        mask[80, 110] = True  # corner contact only
        g = Geometry(mask, 80)
        self.assertEqual((g.islands, g.holes, g.paths), (2, 1, 4))
        self.assertAlmostEqual(g.ratio, mask.mean())
        self.assertGreater(g.length, 0)
        self.assertGreater(g.density, 0)
        self.assertEqual(g.widths[1], 6)
        larger = Geometry(mask, 160)
        self.assertAlmostEqual(larger.length, g.length*2)
        np.testing.assert_allclose(larger.widths, g.widths*2)

    def test_empty_solid_and_spike(self):
        for value in (0, 255):
            g = Geometry(np.full((513, 128), value, np.uint8), 35)
            self.assertEqual((g.islands, g.holes, g.length), (0, 0, 0))
            self.assertEqual(g.paths, int(bool(value)))
        triangle = np.zeros((100, 100), np.uint8)
        cv2.fillConvexPoly(triangle, np.int32([[10, 90], [20, 10], [30, 90]]), 255)
        self.assertEqual(Geometry(triangle, 100).turns, 1)

    def test_large_grid_reprojects_single_pixel_island(self):
        mask = np.zeros((1600, 2600), bool)
        mask[:, :50] = True
        mask[700, 2400] = True
        g = Geometry(mask, 260)
        rgb = np.full((*mask.shape, 3), 255, np.uint8)
        r = g.routes(rgb, g.largest[0])[0]
        self.assertEqual(tuple(r.points[0]), (2400, 700))
        self.assertAlmostEqual(r.length_mm, 235, delta=2)
        self.assertGreater(g.step, 1)


class GeometryDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait(self, dialog):
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        dialog.pending.ready.connect(loop.quit)
        timer.start(10000)
        self.app.processEvents()
        if not dialog.search.isEnabled():
            loop.exec()
        self.assertTrue(timer.isActive())

    def test_inspect_calibrate_and_export(self):
        rgb, mask = drawing()
        with TemporaryDirectory() as folder:
            settings = QSettings(folder+"/geometry.ini", QSettings.Format.IniFormat)
            with patch("koicut.geometry_ui.QSettings", return_value=settings):
                d = GeometryDialog(None, rgb, mask, 80)
            self.addCleanup(d.close)
            d.show()
            self.wait(d)
            self.assertIn("A3", d.sheets.text())
            d._locate()
            self.assertEqual(d.canvas.island_point, (90, 40))
            d.canvas.grab()
            d.mode.setCurrentIndex(1)
            d._measure(20, 20)
            d._measure(23, 24)
            self.assertIn("2.500 mm", d.readout.text())

            def calibrate():
                modal = self.app.activeModalWidget()
                modal.findChild(QDoubleSpinBox).setValue(60)
                modal.accept()

            QTimer.singleShot(0, calibrate)
            d._actual()
            self.assertTrue(math.isclose(d.canvas.zoom, 2.))
            d.search.click()
            self.wait(d)
            self.assertTrue(d.export.isEnabled())
            d.options.setCurrentIndex(1)
            d._focus()
            d.canvas.grab()
            output = Path(folder)/"建议.png"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
                d.export.click()
            with Image.open(output) as image:
                self.assertEqual(image.mode, "RGBA")
                self.assertAlmostEqual(image.info["dpi"][0], 50.8, places=1)
                np.testing.assert_array_equal(np.asarray(image), np.asarray(d.model.layer(d.routes[1])))
