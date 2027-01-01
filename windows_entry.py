"""Windows GUI entry point; all paths at run time belong to this distribution."""
import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from koicut.desktop import Studio


def smoke_test():
    from tempfile import TemporaryDirectory
    from PySide6.QtCore import QThreadPool
    from koicut.compare import CompareDialog
    from koicut.converters import PHOTO_CATEGORIES, bodies, face, subject
    from koicut.geometry_ui import GeometryDialog
    from koicut.pipeline import prepare
    from koicut.regions import reprocess
    from koicut.sample import sample
    from koicut.showcase import export_png
    from koicut.storage import export_bundle, load_rgb
    import numpy as np

    with TemporaryDirectory() as tmp:
        # Exercise every bundled model inside the extracted distribution.
        face.self_test()
        subject.self_test()
        bodies.self_test()
        for converter in PHOTO_CATEGORIES:
            photo = prepare(sample()[::6, ::6].copy(), converter=converter, preset="studio",
                            denoise=2, polarity="auto")
            assert len(photo.masks) == 6 and photo.params["converter"] == converter
            if converter in ("auto", "mixed"):
                assert photo.params["converter_info"]["applied"] in PHOTO_CATEGORIES
                patch = reprocess(photo, (8, 8, 84, 84), "nature", 64)
                assert len(patch.params["regions"]) == 1
                assert np.array_equal(photo.lines[84:], patch.lines[84:])
        work = prepare(sample()[::4, ::4].copy(), polarity="hybrid", denoise=2,
                       preset="studio", smart_width=2, art_mode="mixed")
        assert work.params["art_mode"] == "mixed"
        assert "均衡" in work.params["converter_info"]["joins_px"]
        assert "均衡" in work.params["converter_info"]["large_joins_px"]
        overlay, data = work.check("均衡", 280, 0)
        mask = work.masks["均衡"]
        result = export_bundle(tmp, work.lines, work.masks, "均衡", overlay, data,
                               cuts=work.cuts, zones=work.zones, rgb=work.rgb, deferred=work.deferred,
                               restored=work.restored, emphasis=work.emphasis,
                               precision=dict(mode=2, vectors=True, smooth=True, tolerance=.32,
                                              custom=0, color=True))
        reread = load_rgb(next(result.glob("04*.png")))
        assert len(work.masks) == 6 and np.array_equal(mask, reread[..., 0] == 0)
        assert next(result.glob("*.pdf")).read_bytes().startswith(b"%PDF")
        assert next(result.glob("*.svg")).stat().st_size > 100
        assert load_rgb(next(result.glob("*.tif"))).shape[0] == 2*len(mask)
        dialog = CompareDialog(None, work.rgb, work.masks, "均衡")
        dialog.mode.setCurrentIndex(1)
        assert not dialog.grab().isNull()
        dialog.close()
        inspector = GeometryDialog(None, work.rgb, mask, 280)
        assert QThreadPool.globalInstance().waitForDone(15000)
        QApplication.processEvents()
        geometry = inspector.model
        assert geometry.islands == data["islands"]
        if geometry.islands:
            inspector.search.click()
            assert QThreadPool.globalInstance().waitForDone(15000)
            QApplication.processEvents()
            assert geometry.layer(inspector.routes[0]).size == mask.shape[::-1]
        inspector.close()
        show = result/"成品.png"
        export_png(show, mask, ((180, 25, 25), (255, 250, 245)), 280, material="宣纸")
        assert load_rgb(show).shape == work.rgb.shape


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("KoiCut.ico"))))
    if sys.argv[1:] == ["--self-test"]:
        smoke_test()
    else:
        window = Studio()
        window.show()
        sys.exit(app.exec())
