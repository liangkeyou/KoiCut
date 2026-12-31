"""Regenerate the public screenshots from the bundled drawing only."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QEventLoop, QSettings, QTimer, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from koicut.compare import CompareDialog
from koicut.desktop import Studio
from koicut.geometry_ui import GeometryDialog
from koicut.showcase import PALETTES, render
from koicut.storage import paper

DOCS = ROOT/"docs"


def grab(widget, width):
    QApplication.processEvents()
    im = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    frame = Image.frombytes("RGB", (im.width(), im.height()), im.constBits().tobytes(),
                            "raw", "RGB", im.bytesPerLine(), 1)
    return frame.resize((width, round(frame.height*width/frame.width)), Image.Resampling.LANCZOS)


def wait(signal):
    loop, timer = QEventLoop(), QTimer()
    signal.connect(loop.quit)
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(30000)
    loop.exec()
    signal.disconnect(loop.quit)
    if not timer.isActive():
        raise TimeoutError("demo processing timed out")


def compare(studio):
    d = CompareDialog(studio, studio.work.rgb, studio.work.masks, studio.active)
    d.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    d.resize(1080, 660)
    d.show()
    frames, times = [], []

    def snap(ms):
        frames.append(grab(d, 900))
        times.append(ms)

    snap(1650)
    d.mode.setCurrentIndex(1)
    for position in [*range(50, 83, 4), *range(78, 17, -4), *range(22, 51, 4)]:
        d.slider.setValue(position)
        snap(500 if position in (18, 50, 82) else 85)
    d.mode.setCurrentIndex(2)
    d.view.zoom(.72)
    for opacity in [50, 36, 22, 8, 0, 15, 30, 45, 60, 75, 90, 100, 85, 70, 55]:
        d.slider.setValue(opacity)
        snap(750 if opacity in (50, 0, 100, 55) else 110)
    d.close()
    swatch = Image.new("RGB", (450, 120*len(frames)))
    for n, frame in enumerate(frames):
        swatch.paste(frame.resize((450, 120)), (0, 120*n))
    palette = swatch.quantize(240)
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    frames[0].save(DOCS/"compare.gif", save_all=True, append_images=frames[1:],
                   duration=times, loop=0, optimize=True)


def capture():
    app = QApplication([])
    app.setStyle("Fusion")
    with TemporaryDirectory() as tmp:
        settings = QSettings(tmp+"/demo.ini", QSettings.Format.IniFormat)
        with patch("koicut.desktop.QSettings", return_value=settings), \
                patch("koicut.geometry_ui.QSettings", return_value=settings):
            window = Studio()
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            window.resize(1320, 870)
            window.show()
            wait(window.ready)
            window.view(3)
            grab(window, 1320).save(DOCS/"studio.png", optimize=True)
            work = window.work
            mask = work.masks[window.active]
            width = window.report["width_mm"]
            sheet = Image.new("RGB", (3*432+2*12, 432), "#dedfd9")
            for i, image in enumerate((Image.fromarray(work.rgb), Image.fromarray(paper(mask)),
                                       render(mask, PALETTES["象牙白 · 靛青"], width, material="宣纸"))):
                sheet.paste(image.resize((432, 432), Image.Resampling.LANCZOS), (444*i, 0))
            sheet.save(DOCS/"process.png", optimize=True)
            compare(window)
            g = GeometryDialog(window, work.rgb, mask, width)
            g.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            g.show()
            wait(g.pending.ready)
            g.search.click()
            wait(g.pending.ready)
            if g.routes:
                g._focus()
                g.canvas.set_zoom(min(1.35, g.canvas.zoom), "自由缩放")
            grab(g, 1100).save(DOCS/"geometry.png", optimize=True)
            g.close()
            window.close()


if __name__ == "__main__":
    capture()
