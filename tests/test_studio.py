"""Exercise the complete desktop workflow without touching personal settings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from koicut.desktop import Studio
from koicut.pipeline import prepare
from koicut.storage import export_bundle, load_rgb
import numpy as np


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait(self, window):
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        window.ready.connect(loop.quit)
        timer.start(20000)
        loop.exec()
        window.ready.disconnect(loop.quit)
        self.assertTrue(timer.isActive(), "worker timed out")
        self.assertFalse(self.warning.called, self.warning.call_args)

    def test_six_schemes_to_ps_and_independent_recheck(self):
        with TemporaryDirectory() as folder, patch.object(QMessageBox, "warning") as self.warning:
            settings = QSettings(folder + "/test.ini", QSettings.Format.IniFormat)
            with patch("koicut.desktop.QSettings", return_value=settings):
                w = Studio()
            self.wait(w)
            self.assertEqual(len(w.work.masks), 6)
            w.view(5)
            w.bias.setValue(15)
            self.assertFalse(w.save.isEnabled())
            w.generate()
            self.wait(w)
            self.assertEqual(w.active, "自定义")
            w.set_size("A2")
            self.wait(w)
            self.assertEqual(w.report["width_mm"], 404)
            self.assertIn("A2", w.sheet_info.text())
            w.set_size("A4")
            self.wait(w)
            w.resolution.setCurrentIndex(2)
            with patch.object(QFileDialog, "getExistingDirectory", return_value=folder):
                w.export()
                self.wait(w)
            target = next(Path(folder).glob("KoiCut_*"))
            data = json.loads((target / "检测记录.json").read_text(encoding="utf8"))
            self.assertEqual(data["width_mm"], 194)
            self.assertEqual(data["selected"], w.active)
            with Image.open(next(target.glob("*.tif"))) as result:
                self.assertAlmostEqual(result.width / result.info["dpi"][0] * 25.4, 194, delta=.03)
            expected = w.work.masks[w.active]
            w.generate(str(next(target.glob("04*.png"))), "精修稿", True)
            self.wait(w)
            np.testing.assert_array_equal(w.work.masks["原稿"], expected)
            w.polarity.setCurrentIndex(w.polarity.findData("negative"))
            w.generate(np.full((120, 160, 3), 28, np.uint8), "夜景")
            self.wait(w)
            self.assertEqual(w.view_buttons.button(2).text(), "阴刻")
            w.view(1)
            self.assertFalse(w.canvas.pixels.any())
            w.polarity.setCurrentIndex(w.polarity.findData("positive"))
            self.assertFalse(w.save.isEnabled())
            w.polarity.setCurrentIndex(w.polarity.findData("hybrid"))
            w.pinpoint(.25, .45)
            self.wait(w)
            self.assertEqual(w.report["point"], (.25, .45))
            w.view(8)
            self.assertEqual(w.canvas.pixels.shape, (120, 160, 3))
            w.generate(np.full((140, 160, 3), 180, np.uint8), "换图")
            self.wait(w)
            self.assertIsNone(w.report["point"])
            rgb = np.full((140, 160, 3), 245, np.uint8)
            rgb[70, 10:150] = 20
            rgb[70, 75:81] = 237
            w.generate(rgb, "弱线")
            self.wait(w)
            self.assertTrue(w.trace_next.isEnabled())
            w.next_trace()
            self.assertEqual(w.last_view, 9)
            self.assertEqual(w.canvas.pixels[70, 78].tolist(), [255, 35, 25])
            w.trace_limit.setValue(0)
            w.generate()
            self.wait(w)
            self.assertFalse(w.trace_button.isEnabled())
            w.enlarge.setCurrentIndex(1)
            w.try_large()
            self.wait(w)
            self.assertEqual(w.work.rgb.shape, (280, 320, 3))
            self.assertTrue(w.undo_large.isEnabled())
            self.assertEqual(w.enlarge.currentData(), 0)
            w.restore_native()
            self.wait(w)
            np.testing.assert_array_equal(w.work.rgb, rgb)
            self.assertFalse(w.undo_large.isEnabled())
            w.close()

    def test_shrinking_print_warns_on_lost_bridge(self):
        rgb = np.full((200, 200, 3), 255, np.uint8)
        rgb[20:180, 20:80] = rgb[20:180, 120:180] = 0
        rgb[100, 70:130] = 0
        work = prepare(rgb, "inspect")
        overlay, report = work.check("原稿", 25.4 / 3, 0)
        with TemporaryDirectory() as folder:
            target = export_bundle(folder, None, work.masks, "原稿", overlay, report, dpi_copy=300)
            self.assertTrue((target / "注意_打印稿连通性变化.txt").exists())
            reread = load_rgb(next(target.glob("*.tif")))
            self.assertEqual(prepare(reread, "inspect").check("原稿", 8.47, 0)[1]["components"], 2)
