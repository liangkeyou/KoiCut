"""Converter selection across the desktop workflow, isolated from user settings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from koicut.desktop import Studio


class ConverterDesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder = self.enterContext(TemporaryDirectory())
        settings = QSettings(self.folder + "/studio.ini", QSettings.Format.IniFormat)
        legacy = dict(mode="fine", detail=67, bias=0, repair=True)
        settings.setValue("presets", json.dumps({"旧预设": legacy}))
        self.rgb = np.full((96, 128, 3), 238, np.uint8)
        self.rgb[22:71, 33:98] = 45
        self.warning = self.enterContext(patch.object(QMessageBox, "warning"))
        with patch("koicut.desktop.QSettings", return_value=settings), \
                patch("koicut.desktop.sample", return_value=self.rgb):
            self.w = Studio()
        self.addCleanup(self.w.close)
        self.wait()

    def wait(self):
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        self.w.ready.connect(loop.quit)
        timer.start(10000)
        loop.exec()
        self.w.ready.disconnect(loop.quit)
        self.assertTrue(timer.isActive(), "worker timed out")
        self.warning.assert_not_called()

    def exported_record(self):
        with patch.object(QFileDialog, "getExistingDirectory", return_value=self.folder):
            self.w.export()
            self.wait()
        record, = Path(self.folder).glob("KoiCut_*/检测记录.json")
        return json.loads(record.read_text(encoding="utf-8"))

    def test_legacy_preset_save_restore_and_export(self):
        w = self.w
        w.converter = "other"  # A legacy preset must replace the current selection.
        w.use_preset(w.presets.findText("旧预设"))
        self.assertEqual(w.parameters()["converter"], "illustration")
        self.assertEqual(w.detail.value(), 67)
        with patch.object(QInputDialog, "getText", return_value=("新预设", True)):
            w.save_preset()
        saved = json.loads(w.settings.value("presets"))
        self.assertEqual(saved["新预设"]["converter"], "illustration")
        w.detail.setValue(22)
        w.use_preset(w.presets.findText("新预设"))
        w.generate()
        self.wait()
        w.favorite()
        self.assertEqual(w.selected_revision().params["converter"], "illustration")
        w.converter = "other"
        w.detail.setValue(23)
        w.restore_history()
        self.wait()
        self.assertEqual(w.work.params["detail"], 67)
        for record in (w.parameters(), w.work.params, w.report, self.exported_record()):
            self.assertEqual(record["converter"], "illustration")

    def test_rechecking_existing_mask_does_not_apply_a_new_algorithm(self):
        w = self.w
        w.converter = "other"
        w.dirty()
        w.check(w.active, 4)
        self.wait()
        self.assertFalse(w.save.isEnabled())
        self.assertEqual(w.report["converter"], "illustration")

    def test_scene_focus_is_source_specific_and_survives_export(self):
        w = self.w
        w.source_buttons["nature"].click()
        w.pinpoint(.20, .32)
        self.wait()
        w.source_buttons["architecture"].click()
        self.assertIsNone(w.point)
        w.pinpoint(.72, .63)
        self.wait()
        record = self.exported_record()
        self.assertEqual(record["converter"], "architecture")
        self.assertEqual(record["point"], [.72, .63])
        self.assertEqual(record["converter_info"]["focus"], "local")
        w.source_buttons["nature"].click()
        self.assertEqual(w.point, (.20, .32))
        w.source_buttons["architecture"].click()
        self.assertEqual(w.point, (.72, .63))

    def test_unknown_preset_does_not_change_the_current_settings(self):
        w = self.w
        before = w.parameters()
        self.assertFalse(w.set_parameters(dict(before, converter="missing", detail=1)))
        self.assertEqual(w.parameters(), before)
        self.assertIn("missing", w.status.text())

    def test_inspection_bypasses_converter(self):
        w = self.w
        self.assertNotIn("converter", w.parameters(inspect=True))
        with patch("koicut.pipeline.get_converter", side_effect=AssertionError) as lookup:
            w.generate(self.rgb.copy(), "精修稿", inspect=True)
            self.wait()
            lookup.assert_not_called()
        self.assertIsNone(w.work.lines)
        np.testing.assert_array_equal(w.work.masks["原稿"], self.rgb[..., 0] < 128)
        for record in (w.work.params, w.report, self.exported_record()):
            self.assertEqual(record["mode"], "inspect")
            self.assertNotIn("converter", record)
