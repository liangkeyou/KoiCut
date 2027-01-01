"""Desktop source switching with synthetic layers and isolated settings."""
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QInputDialog, QMessageBox, QScrollArea

from koicut import converters
from koicut.compare import CompareDialog, TechniqueDialog
from koicut.desktop import Studio


def _portrait(rgb, guide, options):
    # Exercise focus handling without depending on a detector or real faces.
    if guide is not None or options.mode == "scan":
        raise AssertionError("unexpected PS input")
    draft = converters.illustration.convert(rgb, guide, options)
    draft.uses_focus = True
    draft.metadata = {"focus": "fallback" if options.point is None else "manual"}
    return draft


class PortraitDesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder = self.enterContext(TemporaryDirectory())
        settings = QSettings(self.folder + "/studio.ini", QSettings.Format.IniFormat)
        self.image = np.full((100, 150, 3), 235, np.uint8)
        self.image[25:65, 40:90] = 35
        self.convert = Mock(side_effect=_portrait)
        self.enterContext(patch.dict(converters._CONVERTERS, {"portrait": self.convert}))
        self.warning = self.enterContext(patch.object(QMessageBox, "warning"))
        with patch("koicut.desktop.sample", return_value=self.image), \
                patch("koicut.desktop.QSettings", return_value=settings):
            self.w = Studio()
        self.addCleanup(self.w.close)
        self.w.show()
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
        self.assertTrue(timer.isActive(), "desktop task timed out")
        self.warning.assert_not_called()

    def test_scan_and_portrait_remember_their_own_modes(self):
        w = self.w
        w.mode.setCurrentIndex(w.mode.findData("scan"))
        w.source_buttons["portrait"].click()
        w.mode.setCurrentIndex(w.mode.findData("fine"))
        w.source_buttons["illustration"].click()
        self.assertEqual(w.mode.currentData(), "scan")
        w.source_buttons["portrait"].click()
        self.assertEqual(w.mode.currentData(), "fine")

    def test_source_buttons_fit_the_creation_pane(self):
        w = self.w
        w.resize(1024, 680)
        self.assertEqual(set(w.source_buttons), {"illustration", *converters.PHOTO_CATEGORIES})
        pane = w.tabs.widget(0).findChild(QScrollArea)
        for key, button in w.source_buttons.items():
            button.click()
            self.app.processEvents()
            self.assertEqual(w.converter, key)
            self.assertGreaterEqual(button.width(), button.sizeHint().width())
            self.assertEqual(pane.horizontalScrollBar().maximum(), 0)

    def test_source_presets_focus_and_history(self):
        w = self.w
        w.mode.setCurrentIndex(w.mode.findData("scan"))
        w.polarity.setCurrentIndex(w.polarity.findData("hybrid"))
        w.pinpoint(.2, .7)
        self.wait()
        legacy = w.parameters()
        legacy.pop("converter")
        w.source_buttons["portrait"].click()
        self.assertFalse(w.save.isEnabled())
        self.assertIsNone(w.point)
        self.assertEqual(w.mode.currentData(), "balanced")
        self.assertEqual(w.mode.findData("scan"), -1)
        self.assertFalse(w.guide_button.isEnabled())
        w.polarity.setCurrentIndex(w.polarity.findData("positive"))
        w.background.setValue(77)
        w.generate()
        self.wait()
        self.assertTrue(w.mix_box.isVisible())
        self.assertTrue(w.view_buttons.button(8).isHidden())
        self.assertIn("Shift", w.focus_label.text())
        self.assertIn("脸部", w.status.text())
        self.assertTrue(w.save.isEnabled())
        w.pinpoint(.6, .4)
        self.wait()
        w.favorite()
        self.assertIn("写实人像", w.selected_revision().title())
        self.assertIn("77%", w.selected_revision().summary())
        with patch.object(QInputDialog, "getText", return_value=("人像", True)):
            w.save_preset()
        saved = json.loads(w.settings.value("presets"))["人像"]
        self.assertEqual(saved["converter"], "portrait")
        self.assertNotIn("point", saved)
        w.source_buttons["illustration"].click()
        self.assertEqual(w.mode.currentData(), "scan")
        self.assertEqual(w.point, (.2, .7))
        w.restore_history()
        self.wait()
        self.assertTrue(w.source_buttons["portrait"].isChecked())
        self.assertEqual(w.report["point"], (.6, .4))
        self.assertEqual(w.report["background"], 77)
        self.assertTrue(w.set_parameters(legacy))
        self.assertEqual(w.converter, "illustration")
        self.assertEqual(w.point, (.2, .7))
        w.set_parameters(saved)
        w.generate(self.image.copy(), "新图")
        self.wait()
        self.assertIsNone(w.point)

    def test_quick_and_three_way_trials_keep_one_portrait_focus(self):
        w = self.w
        w.source_buttons["portrait"].click()
        w.pinpoint(.33, .44)
        self.wait()
        self.convert.reset_mock()
        with patch.object(CompareDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            w.quick_preview()
            self.wait()

        def select(dialog):
            dialog.select("negative")
            return dialog.result()

        with patch.object(TechniqueDialog, "exec", select):
            w.try_techniques()
            self.wait()
        self.assertEqual(self.convert.call_count, 6)
        for call in self.convert.call_args_list:
            self.assertEqual(call.args[2].point, (.33, .44))
        self.assertEqual(w.report["technique"], "negative")
        self.assertTrue(w.mix_box.isVisible())
        self.assertTrue(w.view_buttons.button(8).isHidden())
        w.background.setValue(30)
        w.check(w.active, 4)
        self.wait()
        self.assertFalse(w.save.isEnabled())
        w.reset_focus.click()
        self.wait()
        self.assertIsNone(w.report["point"])
        self.assertTrue(w.save.isEnabled())

    def test_full_figures_have_their_own_source_point_and_history(self):
        w = self.w
        w.mode.setCurrentIndex(w.mode.findData("scan"))
        w.source_buttons["people"].click()
        self.assertEqual(w.mode.findData("scan"), -1)
        self.assertFalse(w.guide_button.isEnabled())
        self.assertEqual(w.parameters()["converter"], "people")
        w.polarity.setCurrentIndex(w.polarity.findData("positive"))
        w.generate()
        self.wait()
        self.assertTrue(w.mix_box.isVisible())
        self.assertIn("Shift", w.focus_label.text())
        w.pinpoint(.28, .65)
        self.wait()
        w.favorite()
        self.assertIn("全身与多人", w.selected_revision().title())
        w.source_buttons["portrait"].click()
        self.assertIsNone(w.point)
        w.source_buttons["illustration"].click()
        self.assertEqual(w.mode.currentData(), "scan")
        w.restore_history()
        self.wait()
        self.assertEqual(w.report["converter"], "people")
        self.assertEqual(w.point, (.28, .65))
        w.reset_focus.click()
        self.wait()
        self.assertIsNone(w.point)

    def test_nature_source_trials_focus_and_restore(self):
        self.check_scene_workflow("nature", "自然风景", "树", "landscape")

    def test_architecture_source_trials_focus_and_restore(self):
        self.check_scene_workflow("architecture", "建筑与城市", "窗", "cityscape")

    def check_scene_workflow(self, source, title, detail, focus):
        w = self.w
        w.mode.setCurrentIndex(w.mode.findData("scan"))
        w.source_buttons[source].click()
        self.assertEqual(w.mode.currentData(), "balanced")
        self.assertEqual(w.mode.findData("scan"), -1)
        self.assertFalse(w.guide_button.isEnabled())
        self.assertIn(title, w.polarity.itemText(w.polarity.findData("auto")))
        self.assertNotIn("脸", w.focus_label.text())
        self.assertIn(detail, w.background.toolTip())
        self.assertIn(detail, w.focus_label.text())
        w.background.setValue(65)
        w.pinpoint(.25, .34)
        self.wait()
        self.assertEqual(w.report["converter"], source)
        self.assertEqual(w.report["converter_info"]["focus"], "local")
        self.assertEqual(w.report["point"], (.25, .34))
        self.assertEqual(w.reset_focus.text(), "恢复全景处理")
        self.assertNotIn("脸", w.focus_label.text())
        w.favorite()
        self.assertIn(title, w.selected_revision().title())
        w.source_buttons["people"].click()
        self.assertIsNone(w.point)
        w.source_buttons["illustration"].click()
        self.assertEqual(w.mode.currentData(), "scan")
        w.restore_history()
        self.wait()
        self.assertEqual(w.report["converter"], source)
        self.assertEqual(w.report["background"], 65)
        self.assertEqual(w.point, (.25, .34))
        with patch.object(CompareDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            w.quick_preview()
            self.wait()

        def choose(dialog):
            dialog.select("negative")
            return dialog.result()

        with patch.object(TechniqueDialog, "exec", choose):
            w.try_techniques()
            self.wait()
        self.assertEqual(w.report["technique"], "negative")
        self.assertEqual(w.report["converter"], source)
        self.assertEqual(w.report["point"], (.25, .34))
        w.reset_focus.click()
        self.wait()
        self.assertEqual(w.report["converter_info"]["focus"], focus)
        self.assertIsNone(w.report["point"])
        self.assertTrue(w.save.isEnabled())

    def test_attached_guide_blocks_portrait_and_inspection_stays_independent(self):
        w = self.w
        file = self.folder + "/guide.png"
        Image.fromarray(self.image).save(file)
        w.generate(new_guide=file)
        self.wait()
        w.source_buttons["portrait"].click()
        self.assertIn("线稿", w.status.text())
        self.assertFalse(w.set_parameters(dict(w.parameters(), converter="portrait")))
        self.assertFalse(w.set_parameters(dict(w.parameters(), converter="people")))
        self.assertFalse(w.set_parameters(dict(w.parameters(), converter="nature")))
        self.assertFalse(w.set_parameters(dict(w.parameters(), converter="architecture")))
        self.assertTrue(w.source_buttons["illustration"].isChecked())
        self.assertIsNotNone(w.guide)
        w.toggle_guide()
        self.wait()
        w.source_buttons["portrait"].click()
        w.generate(self.image.copy(), "成稿", inspect=True)
        self.wait()
        self.convert.assert_not_called()
        self.assertNotIn("converter", w.report)
        w.source_buttons["illustration"].click()
        self.assertTrue(w.save.isEnabled())
