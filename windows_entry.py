"""Windows GUI entry point; all paths at run time belong to this distribution."""
import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from koicut.desktop import Studio


def smoke_test():
    from tempfile import TemporaryDirectory
    from koicut.pipeline import prepare
    from koicut.sample import sample
    from koicut.storage import export_bundle, load_rgb
    import numpy as np

    with TemporaryDirectory() as tmp:
        work = prepare(sample()[::4, ::4].copy(), polarity="hybrid", denoise=2, preset="studio")
        overlay, data = work.check("均衡", 280, 0)
        mask = work.masks["均衡"]
        result = export_bundle(tmp, work.lines, work.masks, "均衡", overlay, data,
                               cuts=work.cuts, zones=work.zones, rgb=work.rgb,
                               precision=dict(mode=2, vectors=True, tolerance=.32, custom=0, color=True))
        reread = load_rgb(next(result.glob("04*.png")))
        assert len(work.masks) == 6 and np.array_equal(mask, reread[..., 0] == 0)
        assert next(result.glob("*.pdf")).read_bytes().startswith(b"%PDF")
        assert next(result.glob("*.svg")).stat().st_size > 100
        assert load_rgb(next(result.glob("*.tif"))).shape[0] == 2*len(mask)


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
