import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QColorDialog, QFileDialog, QMessageBox

from koicut.showcase import Showcase, _preview_mask, render


COLORS = ((162, 44, 31), (241, 225, 200))


class PaperTests(unittest.TestCase):
    def test_shadow_crosses_tile_boundaries_and_follows_light(self):
        mask = np.zeros((600, 620), bool)
        mask[:, 480:512] = True
        mask.setflags(write=False)
        for light, dark, bright in (("左侧", 517, 475), ("右侧", 475, 517)):
            rgb = np.asarray(render(mask, COLORS, 62, light=light))
            self.assertLess(rgb[512, dark, 0], 200)
            # The contact shadow still slightly darkens the illuminated side.
            self.assertGreater(rgb[512, bright, 0], 230)
            np.testing.assert_array_equal(rgb[510, 512:], rgb[513, 512:])
        flat = np.asarray(render(mask, COLORS, 62, shadow=0))
        self.assertTrue((flat[~mask] == COLORS[1]).all())

    def test_texture_is_repeatable_and_preview_preserves_hairlines(self):
        mask = np.zeros((1600, 3200), bool)
        mask[:, ::4] = True
        preview = _preview_mask(mask, 800)
        self.assertEqual(preview.shape, (400, 800))
        np.testing.assert_allclose(preview, .25, atol=1/255)
        paper = np.ones((140, 160), bool)
        a = np.asarray(render(paper, COLORS, 100, material="宣纸"))
        b = np.asarray(render(paper, COLORS, 100, material="宣纸"))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.abs(a.astype(float)-render(paper, COLORS, 100)).mean(), 2)

    def test_image_cover_is_centered_and_never_painted_in_place(self):
        image = Image.new("RGB", (300, 100), "black")
        image.paste("orange", (100, 0, 200, 100))
        mask = np.zeros((100, 100), bool)
        mask[40:60] = True
        result = render(mask, COLORS, 100, background=image)
        self.assertEqual(result.getpixel((2, 10)), (255, 165, 0))
        self.assertEqual(result.getpixel((97, 10)), (255, 165, 0))
        self.assertEqual(image.getpixel((150, 50)), (255, 165, 0))

    def test_dialog_exports_full_resolution_with_physical_width(self):
        app = QApplication.instance() or QApplication([])
        mask = np.zeros((666, 1332), bool)
        mask[100:450, 10:500] = True
        original = mask.copy()
        colors = list(COLORS)
        dialog = Showcase(None, mask, colors, 180)
        with TemporaryDirectory() as folder, patch.object(QMessageBox, "warning") as warning:
            back = Path(folder)/"衬底.png"
            Image.new("RGBA", (90, 120), (15, 40, 90, 255)).save(back)
            dialog.palette_box.setCurrentIndex(2)
            with patch.object(QColorDialog, "getColor", return_value=QColor("#901043")):
                dialog.pick(0)
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(back), "")):
                dialog.choose_background()
            dialog.material.setCurrentIndex(1)
            dialog.light.setCurrentIndex(1)
            dialog.refresh()
            target = Path(folder)/"展示.png"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")):
                dialog.export()
            loop = QEventLoop()
            dialog.worker.finished.connect(loop.quit)
            QTimer.singleShot(15000, loop.quit)
            loop.exec()
            app.processEvents()
            self.assertIsNone(dialog.worker)
            warning.assert_not_called()
            with Image.open(target) as image:
                self.assertEqual(image.size, mask.shape[::-1])
                self.assertAlmostEqual(image.width*25.4/image.info["dpi"][0], 180, delta=.03)
                self.assertEqual(image.getpixel((1000, 600)), (15, 40, 90))
                np.testing.assert_allclose(np.asarray(image)[200:300, 100:200].mean((0, 1)),
                                           (144, 16, 67), atol=10)
            dialog.clear_background()
            self.assertIsNone(dialog.background)
            self.assertEqual(colors, list(COLORS))
            np.testing.assert_array_equal(mask, original)
        dialog.close()
        dialog.deleteLater()
