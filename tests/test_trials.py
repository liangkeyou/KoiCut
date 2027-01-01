"""Regression coverage for trial fidelity, automatic mode and full-size review."""
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from koicut.compare import CompareDialog, TechniqueDialog
from koicut.desktop import Studio
from koicut.design import designs
from koicut.pipeline import prepare
from koicut.storage import load_rgb
from koicut.trials import trial_inputs, TrialReview, TECHNIQUES


class TrialTests(unittest.TestCase):
    def test_virtual_dark_wash_gate_respects_paper_and_wide_openings(self):
        rgb = np.full((230, 230, 3), 239, np.uint8)
        rgb[21:209, 21:209] = 75
        lines = np.zeros((230, 230), bool)
        lines[[20, 209], 20:210] = True
        lines[20:210, [20, 209]] = True
        lines[20, 60:65] = False
        original = lines.copy()
        self.assertFalse(designs(rgb, lines)["均衡"][65, 65])
        mask = designs(rgb, lines, stabilize=True)["均衡"]
        self.assertTrue(mask[65, 65])
        self.assertFalse(mask[20, 60:65].any())
        self.assertFalse(mask[:20].any())
        np.testing.assert_array_equal(original, lines)
        lines[20, 60:90] = False
        self.assertFalse(designs(rgb, lines, stabilize=True)["均衡"][65, 65])

    def test_file_and_loaded_trials_use_the_same_matte_and_grid(self):
        pixels = np.random.default_rng(3).integers(0, 256, (257, 527, 4), np.uint8)
        with TemporaryDirectory() as folder:
            for tag, image in (("rgba", Image.fromarray(pixels)), ("indexed", Image.fromarray(pixels).quantize()),
                               ("rgb", Image.fromarray(pixels[..., :3]))):
                path = folder + "/" + tag + ".png"
                orientation = Image.Exif()
                orientation[274] = 6
                image.save(path, exif=orientation)
                settings = dict(stroke=0, trace_limit=10)
                trial, size, _ = trial_inputs(path, None, settings, 210)
                loaded, original, _ = trial_inputs(load_rgb(path), None, settings, 210)
                self.assertEqual(size, original)
                np.testing.assert_array_equal(trial, loaded)

    def test_many_changes_have_a_true_total_and_bounded_review(self):
        m = np.zeros((300, 300), bool)
        for x in range(10, 290, 24):
            for y in range(10, 290, 24):
                m[y:y+10, x:x+10] = True
        review = TrialReview.compare("均衡", np.zeros_like(m), m)
        self.assertEqual(144, review.total)
        self.assertEqual(40, len(review.changes))

    def test_automatic_on_coloured_ornament_manual_overrides_and_ps(self):
        rgb = np.zeros((320, 320, 3), np.uint8)
        rgb[:, :160] = (110, 60, 30)
        rgb[:, 160:] = (246, 201, 167)
        dots = np.random.default_rng(15).random((320, 320))
        rgb[dots > .77] = (252, 230, 204)
        rgb[dots < .20] = (22, 18, 12)
        auto = prepare(rgb, polarity="auto", denoise=2)
        self.assertEqual(auto.params["polarity"], "auto")
        self.assertEqual(auto.params["technique"], "hybrid")
        self.assertIsNotNone(auto.cuts)
        for mode in TECHNIQUES:
            w = prepare(rgb, polarity=mode, denoise=2)
            self.assertEqual(w.params["technique"], mode)
        self.assertIsNone(prepare(rgb, polarity="auto", guide=rgb).cuts)
        self.assertIsNone(prepare(rgb, polarity="auto", mode="scan").cuts)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.assertIsNone(prepare(np.repeat(gray[..., None], 3, axis=2), polarity="auto").cuts)

    def test_light_frame_around_a_night_scene(self):
        rgb = np.full((300, 300, 3), 225, np.uint8)
        rgb[9:-9, 9:-9] = 30
        rgb[185:250, 10:290] = 190
        rgb[10:180:3, 10:290:3] = 235
        self.assertTrue(prepare(rgb, polarity="auto").params["negative"])

    def test_midtone_fill_does_not_depend_on_bright_surround(self):
        for scale in (1, 3):
            lines = np.zeros((300*scale, 300*scale), bool)
            rgb = np.full((*lines.shape, 3), 255, np.uint8)
            cv2.rectangle(rgb, (120*scale, 50*scale), (134*scale, 240*scale),
                          (190, 133, 128), -1)
            lines[50*scale:240*scale+1, [120*scale, 134*scale]] = True
            lines[[50*scale, 240*scale], 120*scale:134*scale+1] = True
            masks = designs(rgb, lines, preset="studio")
            self.assertFalse(masks["均衡"][100*scale, 127*scale])
            self.assertTrue(masks["浓墨"][100*scale, 127*scale])
            np.testing.assert_array_equal(masks["自定义"], masks["均衡"])

    def test_scaled_inputs_are_aligned_and_options_not_mutated(self):
        rgb = np.full((800, 1600, 3), 220, np.uint8)
        options = dict(stroke=-4, trace_limit=12)
        thumb, size, out = trial_inputs(rgb, rgb, options)
        self.assertEqual((1600, 800), size)
        self.assertEqual(thumb.shape, (600, 1200, 3))
        self.assertEqual(out["guide"].shape, thumb.shape)
        self.assertEqual((out["stroke"], out["trace_limit"]), (-3, 9))
        self.assertEqual(options, dict(stroke=-4, trace_limit=12))
        with self.assertRaises(ValueError):
            trial_inputs(rgb, rgb[1:], options)

    def test_review_finds_fill_flips_without_modifying_either_mask(self):
        preview = np.zeros((120, 240), bool)
        preview[30:84, 10:100] = True
        native = preview.repeat(2, 0).repeat(2, 1)
        self.assertFalse(TrialReview.compare("均衡", preview, native).changes)
        native[60:168, 20:200] = False
        native[100:160, 300:350] = True
        native[:, -6] = True
        snapshot = native.copy()
        r = TrialReview.compare("均衡", preview, native)
        self.assertEqual([x[1] for x in r.changes], ["转白", "转黑"])
        for _, direction, x, y, *_ in r.changes:
            self.assertEqual(native[int(y), int(x)], direction == "转黑")
        np.testing.assert_array_equal(native, snapshot)
        np.testing.assert_array_equal(r.reference(native.shape)[::2, ::2]==0, preview)


class TrialWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_select_compare_review_and_clear_on_replace(self):
        rgb = np.full((140, 180, 3), 239, np.uint8)
        rgb[35:90, 50:110] = 50
        with TemporaryDirectory() as d, patch.object(QMessageBox, "warning") as warning, \
                patch("koicut.desktop.sample", return_value=rgb), \
                patch("koicut.desktop.QSettings", return_value=QSettings(d+"/test.ini", QSettings.Format.IniFormat)):
            w = Studio()
            self.addCleanup(w.close)
            w.show()

            def wait():
                loop = QEventLoop()
                timer = QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(loop.quit)
                w.ready.connect(loop.quit)
                timer.start(10000)
                loop.exec()
                w.ready.disconnect(loop.quit)
                self.assertTrue(timer.isActive())
                self.assertFalse(warning.called, warning.call_args)

            def choose(dialog):
                self.assertEqual(len(dialog.view.sources), 3)
                dialog.choice.setCurrentText("清透")
                dialog.show()
                self.app.processEvents()
                self.assertFalse(dialog.grab().isNull())
                dialog.select("hybrid")
                return dialog.result()

            wait()
            with patch.object(TechniqueDialog, "exec", choose):
                w.try_techniques()
                wait()
            self.assertEqual(w.active, "清透")
            self.assertEqual(w.work.params["technique"], "hybrid")
            self.assertTrue(w.review_button.isVisible())
            self.assertEqual(w.trial_review.changes, [])
            with patch.object(CompareDialog, "exec", return_value=QDialog.DialogCode.Rejected):
                w.review_trial()
            w.generate(rgb.copy(), "other")
            wait()
            self.assertIsNone(w.trial_review)
            self.assertTrue(w.review_button.isHidden())

    def test_review_dialog_locates_a_change(self):
        mask = np.zeros((180, 240), bool)
        mask[70:140, 33:102] = True
        r = TrialReview.compare("均衡", np.zeros((90, 120), bool), mask)
        rgb = np.zeros((*mask.shape, 3), np.uint8)
        dlg = CompareDialog(None, rgb, {"均衡": mask}, "均衡",
                            reference=(r.reference(mask.shape), "试算"), review=r)
        self.addCleanup(dlg.close)
        dlg.show()
        self.app.processEvents()
        dlg.locate.click()
        self.assertIn("转黑", dlg.locate.text())
        self.assertTrue(mask[int(dlg.view.centre.y()), int(dlg.view.centre.x())])
        self.assertFalse(dlg.grab().isNull())
