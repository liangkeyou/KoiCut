"""Source recognition, region selection, replay, and export with isolated settings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QLabel, QMessageBox, QScrollArea

from koicut.compare import CompareDialog, TechniqueDialog
from koicut.converters import PHOTO_CATEGORIES
from koicut.desktop import Studio
from koicut.render import paper
from koicut.trials import scaled_regions


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder = self.enterContext(TemporaryDirectory())
        settings = QSettings(self.folder + "/studio.ini", QSettings.Format.IniFormat)
        self.rgb = np.full((160, 240, 3), (163, 204, 245), np.uint8)
        self.rgb[85:] = [97, 135, 87]
        self.rgb[45:135, 30:155] = 67
        self.rgb[50:130:6, 35:150] = 172
        self.rgb[80:145, 177:199] = 29
        self.warning = self.enterContext(patch.object(QMessageBox, "warning"))
        with patch("koicut.desktop.QSettings", return_value=settings), \
                patch("koicut.desktop.sample", return_value=self.rgb):
            self.w = Studio()
        self.addCleanup(self.w.close)
        self.w.resize(1024, 680)
        self.w.show()
        self.wait()

    def wait(self):
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        self.w.ready.connect(loop.quit)
        timer.start(20000)
        loop.exec()
        self.w.ready.disconnect(loop.quit)
        self.assertTrue(timer.isActive(), "worker timed out")
        self.warning.assert_not_called()
        self.app.processEvents()

    def select(self, source="nature"):
        w = self.w
        w.source_buttons[source].click()
        w.generate_button.click()
        self.wait()
        self.assertEqual(w.report["converter"], source)
        self.assertTrue(w.region_select.isEnabled())

    def draw(self):
        w = self.w
        w.view(5)
        w.region_select.click()
        self.assertEqual(w.last_view, 2)
        canvas = w.canvas
        a, b = canvas.mapFromScene(153.5, 142.5), canvas.mapFromScene(20.5, 30.5)
        QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=a)
        QTest.mouseMove(canvas.viewport(), b)
        QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=b)
        self.assertTrue(w.region_apply.isEnabled())
        for value, expected in zip(canvas.box, (20, 30, 154, 143)):
            self.assertLessEqual(abs(value-expected), 1)
        w.region_source.setCurrentIndex(w.region_source.findData("architecture"))
        w.region_detail.setValue(88)
        return list(canvas.box)

    def test_illustration_switches_restore_and_legacy_presets(self):
        w = self.w
        self.assertEqual(w.work.params["art_mode"], "mixed")
        self.assertTrue(w.art_mode.isVisible())
        self.assertFalse(w.mix_box.isHidden())
        w.art_mode.setCurrentIndex(w.art_mode.findData("beta1"))
        self.assertEqual(w.parameters()["art_mode"], "beta1")
        self.assertFalse(w.mix_box.isHidden())
        old = w.parameters()
        del old["art_mode"]
        self.assertTrue(w.set_parameters(old))
        self.assertEqual(w.art_mode.currentData(), "legacy")
        w.art_mode.setCurrentIndex(w.art_mode.findData("figure"))
        self.assertTrue(w.background.isHidden())
        w.mode.setCurrentIndex(w.mode.findData("scan"))
        self.assertFalse(w.art_mode.isEnabled())
        w.mode.setCurrentIndex(w.mode.findData("balanced"))
        self.assertTrue(w.art_mode.isEnabled())
        w.pinpoint(.25, .51)
        self.wait()
        self.assertEqual(w.work.params["art_mode"], "figure")
        self.assertEqual(w.work.params["point"], (.25, .51))
        self.assertEqual(w.settings.value("art_mode"), "figure")
        self.select()
        self.assertTrue(w.art_mode.isHidden())
        self.assertNotIn("art_mode", w.work.params)
        w.set_converter("illustration")
        self.assertEqual(w.art_mode.currentData(), "figure")

    def test_lighting_hint_tracks_source_without_changing_masks(self):
        w = self.w
        with patch("koicut.desktop.complex_lighting", return_value=True) as detect:
            w.generate(self.rgb.copy(), "复杂光影")
            self.wait()
            self.assertTrue(w.light_hint.isVisible())
            self.assertIn("双色剪纸", w.light_hint.text())
            before = w.work.masks
            detect.return_value = False
            w.generate(self.rgb.copy(), "简单光影")
            self.wait()
            self.assertTrue(w.light_hint.isHidden())
            for key in before:
                np.testing.assert_array_equal(before[key], w.work.masks[key])
            detect.return_value = True
            self.select()
            self.assertTrue(w.light_hint.isVisible())
            detect.reset_mock()
            w.generate(self.rgb.copy(), "成稿", inspect=True)
            self.wait()
            self.assertTrue(w.light_hint.isHidden())
            detect.assert_not_called()

    def test_preview_lighting_hint_does_not_replace_document_warning(self):
        w = self.w
        original = w.light_hint.isHidden()
        shown = []

        def inspect_preview(dialog):
            shown.append(dialog.findChild(QLabel, "lightHint") is not None)
            return QDialog.DialogCode.Rejected

        with patch.object(CompareDialog, "exec", inspect_preview):
            for warn in (True, False):
                with patch("koicut.desktop.complex_lighting", return_value=warn):
                    w.quick_preview()
                    self.wait()
                self.assertEqual(w.light_hint.isHidden(), original)
        self.assertEqual(shown, [True, False])

    def test_recommendation_and_mixed_source(self):
        w = self.w
        self.assertTrue(w.region_box.isHidden())
        for source in ("auto", "mixed"):
            self.select(source)
            info = w.report["converter_info"]
            self.assertIn(PHOTO_CATEGORIES[info["recommended"]], w.scene_info.text())
            self.assertIn(PHOTO_CATEGORIES[info["applied"]], w.scene_info.text())
            self.assertIn("%", w.scene_info.text())
            self.assertNotIn("regions", w.parameters())

    def test_drag_export_undo_and_history(self):
        w = self.w
        self.select()
        original = w.work
        box = self.draw()
        w.region_apply.click()
        self.wait()
        self.assertEqual(w.report["regions"], [dict(converter="architecture", detail=88, box=box)])
        self.assertEqual(w.tabs.widget(0).findChild(QScrollArea).horizontalScrollBar().maximum(), 0)
        outside = np.ones(self.rgb.shape[:2], bool)
        x, y, right, bottom = box
        outside[y:bottom, x:right] = False
        edited = w.work.masks
        for key in original.masks:
            np.testing.assert_array_equal(original.masks[key][outside], edited[key][outside])
            self.assertEqual(w.report["comparisons"][key]["ink_fraction"], edited[key].mean())
        self.assertTrue(any(np.any(original.masks[k] != edited[k]) for k in edited))
        np.testing.assert_array_equal(w.canvas.pixels, paper(edited[w.active]))
        w.favorite()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=self.folder):
            w.export()
            self.wait()
        record, = Path(self.folder).glob("KoiCut_*/检测记录.json")
        self.assertEqual(json.loads(record.read_text("utf-8"))["regions"], w.edits())
        with Image.open(next(record.parent.glob("04*.png"))) as image:
            np.testing.assert_array_equal(np.asarray(image.convert("L")), paper(edited[w.active]))
        w.region_undo.click()
        self.wait()
        self.assertFalse(w.edits())
        for key in original.masks:
            np.testing.assert_array_equal(original.masks[key], w.work.masks[key])
        w.restore_history()
        self.wait()
        for key in edited:
            np.testing.assert_array_equal(edited[key], w.work.masks[key])
        with patch.object(CompareDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            w.quick_preview()
            self.wait()
        self.assertEqual(w.trial_review.total, 0)
        self.assertEqual(w.edits()[0]["box"], box)
        w.detail.setValue(20)
        self.assertFalse(w.region_box.isEnabled())
        w.activateWindow()
        self.app.processEvents()
        QTest.keyClick(w.canvas, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)
        self.assertIsNotNone(w.job)
        self.wait()
        self.assertEqual(w.edits()[0]["box"], box)
        w.region_clear.click()
        self.wait()
        self.assertFalse(w.edits())
        w.restore_history()
        self.wait()
        self.assertEqual(w.edits()[0]["box"], box)
        w.generate(self.rgb.copy(), "新照片")
        self.wait()
        self.assertFalse(w.edits())
        self.assertIsNone(w.canvas.box)

    def test_cancel_and_escape_leave_current_mask_untouched(self):
        w = self.w
        self.select()
        original = w.work
        self.draw()
        w.region_apply.click()
        w.interrupt()
        self.wait()
        self.assertIs(w.work, original)
        self.assertTrue(w.canvas.selecting)
        QTest.keyClick(w.canvas, Qt.Key.Key_Escape)
        self.assertFalse(w.canvas.selecting)
        self.assertIsNone(w.canvas.box)
        self.assertTrue(w.save.isEnabled())

    def test_multiple_regions_follow_photo_trials_only(self):
        w = self.w
        self.select("mixed")
        box = self.draw()
        w.region_apply.click()
        self.wait()
        w.region_source.setCurrentIndex(w.region_source.findData("nature"))
        w.region_apply.click()
        self.wait()
        self.assertEqual([e["converter"] for e in w.edits()], ["architecture", "nature"])
        w.region_undo.click()
        self.wait()
        self.assertEqual([e["converter"] for e in w.edits()], ["architecture"])
        self.select("nature")
        self.assertEqual(w.edits()[0]["box"], box)

        def select(dialog):
            dialog.select("negative")
            return dialog.result()

        with patch.object(TechniqueDialog, "exec", select):
            w.try_techniques()
            self.wait()
        self.assertEqual(w.trial_review.total, 0)
        self.assertEqual(w.report["technique"], "negative")
        w.enlarge.setCurrentIndex(1)
        w.try_large()
        self.wait()
        self.assertEqual(w.edits()[0]["box"], [i*2 for i in box])
        w.restore_native()
        self.wait()
        self.assertEqual(w.edits()[0]["box"], box)
        w.source_buttons["illustration"].click()
        w.generate()
        self.wait()
        self.assertTrue(w.region_box.isHidden())
        self.assertNotIn("regions", w.report)

    def test_scale_half_open_box(self):
        entry = dict(box=[999, 399, 1000, 400], converter="people", detail=50)
        scaled, = scaled_regions([entry], (400, 1000), (40, 100))
        self.assertEqual(scaled["box"], [99, 39, 100, 40])
        self.assertEqual(entry["box"], [999, 399, 1000, 400])
