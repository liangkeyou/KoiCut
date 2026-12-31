"""User-visible 1.1 behaviour: alignment, history, cancellation and clean export."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QEventLoop, QPoint, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from koicut.compare import CompareDialog
from koicut.desktop import Studio
from koicut.pipeline import prepare
from koicut.progress import Cancelled, reporting
from koicut.revisions import History
from koicut.storage import export_bundle, paper


class StudioWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.image = np.full((128, 191, 3), 255, np.uint8)
        self.image[33:35, 10:160] = 20
        self.image[88:90, 10:160] = 20

    def test_cancel_export_does_not_expose_partial_folder(self):
        work = prepare(self.image, preset="studio")
        overlay, record = work.check("均衡", 100, 0)
        def stop(step, message):
            if step and step > 30:
                raise Cancelled()
        root = Path(self.tmp.name)
        old = root/"original.png"
        old.write_bytes(b"existing")
        with self.assertRaises(Cancelled), reporting(stop):
            export_bundle(root, work.lines, work.masks, "均衡", overlay, record)
        self.assertEqual(list(root.iterdir()), [old])
        self.assertEqual(old.read_bytes(), b"existing")

    def test_bounded_history_keeps_favorite_on_odd_width(self):
        history = History()
        work = prepare(self.image)
        mask = paper(work.masks["均衡"])
        history.save(work, "均衡", True)
        for detail in range(18):
            work.params["detail"] = detail
            history.save(work, "清透")
        self.assertEqual(len(history.entries), 12)
        favorite = next(e for e in history.entries if e.favorite)
        np.testing.assert_array_equal(favorite.image(), mask)

    def test_same_feature_in_both_panes_and_wipe(self):
        black = self.image[:, :, 0] == 20
        d = CompareDialog(None, self.image, {"test": black}, "test")
        d.show()
        self.app.processEvents()
        try:
            v = d.view
            v.zoom(3)
            origin = QPoint(v.width()//4, v.height()//2)
            QTest.mousePress(v, Qt.MouseButton.LeftButton, pos=origin)
            QTest.mouseMove(v, origin+QPoint(30, 30))
            QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=origin+QPoint(30, 30))
            self.assertAlmostEqual(v.centre.x(), 191/2-10)
            self.assertAlmostEqual(v.centre.y(), 64-10)
            d.mode.setCurrentIndex(1)
            grip = v.rect().center()
            QTest.mousePress(v, Qt.MouseButton.LeftButton, pos=grip)
            QTest.mouseMove(v, QPoint(v.width()//4, grip.y()))
            QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=grip)
            self.assertEqual(d.slider.value(), 25)
            d.mode.setCurrentIndex(2)
            self.assertAlmostEqual(v.centre.x(), 191/2-10)
            self.assertEqual(v.scale, 3)
        finally:
            d.close()

    def test_session_restore_cancel_and_peek(self):
        settings = QSettings(self.tmp.name+"/local.ini", QSettings.Format.IniFormat)
        with patch("koicut.desktop.sample", return_value=self.image), \
                patch("koicut.desktop.QSettings", return_value=settings), \
                patch.object(QMessageBox, "warning") as warning:
            w = Studio()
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
                self.assertTrue(timer.isActive(), "task timed out")
                self.assertFalse(warning.called, warning.call_args)
            try:
                wait()
                native = w.work
                w.favorite()
                w.smart.setCurrentIndex(2)
                w.generate()
                wait()
                self.assertEqual(w.report["smart_width"], 2)
                self.assertTrue(w.history.entries[0].favorite)
                w.restore_history()
                wait()
                self.assertEqual(w.smart.currentIndex(), 0)
                np.testing.assert_array_equal(w.work.masks["均衡"], native.masks["均衡"])
                output = w.canvas.pixels.copy()
                QTest.keyPress(w.canvas, Qt.Key.Key_Space)
                np.testing.assert_array_equal(w.canvas.pixels, self.image)
                QTest.keyRelease(w.canvas, Qt.Key.Key_Space)
                np.testing.assert_array_equal(w.canvas.pixels, output)
                with patch.object(CompareDialog, "exec", return_value=0):
                    w.quick_preview()
                    wait()
                previous = w.work
                w.generate(np.full((710, 760, 3), 188, np.uint8), "other")
                w.interrupt()
                wait()
                self.assertIs(w.work, previous)
                self.assertTrue(w.history.entries)
                w.generate(self.image.copy(), "new")
                wait()
                self.assertFalse(w.history.entries)
            finally:
                w.close()
