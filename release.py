"""Build with .venv\\Scripts\\python.exe release.py on Windows x64."""
import hashlib
from importlib.metadata import distribution
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw
from koicut import __version__
from koicut.converters import bodies, face, subject


ROOT = Path(__file__).resolve().parent
BUILD = ROOT/"output"/"build"
NAME = f"KoiCut-{__version__}-Windows-x64"
MODELS = {"YuNet": face, "PPHumanSeg": subject, "NanoDet": bodies}


def icon():
    path = BUILD/"KoiCut.ico"
    im = Image.new("RGBA", (512, 512))
    pen = ImageDraw.Draw(im)
    pen.rounded_rectangle((16, 16, 496, 496), radius=104, fill="#a52d28")
    pen.rounded_rectangle((46, 46, 466, 466), radius=79, outline="#edaa88", width=6)
    paper = "#fff8e6"
    pen.polygon([(91, 256), (252, 95), (421, 256), (252, 417)], fill=paper)
    pen.polygon([(103, 247), (230, 247), (247, 123), (253, 239),
                 (386, 140), (272, 263), (312, 329), (251, 288),
                 (155, 390), (222, 272)], fill="#a52d28")
    pen.ellipse((296, 193, 335, 232), fill=paper)
    im.save(path, sizes=[(i, i) for i in (16, 24, 32, 48, 64, 128, 256)])
    return path


def notices(folder):
    folder.mkdir()
    shutil.copyfile(Path(sys.base_prefix)/"LICENSE.txt", folder/"Python.txt")
    for model in MODELS:
        for suffix in ("LICENSE.txt", "SOURCE.txt"):
            name = f"{model}-{suffix}"
            shutil.copyfile(ROOT/"koicut"/"models"/name, folder/name)
    for name in ("numpy", "pillow", "opencv-python-headless", "pyinstaller"):
        dist = distribution(name)
        for item in dist.files:
            if ".dist-info/" not in str(item):
                continue
            tail = str(item).split(".dist-info/")[1]
            if tail.startswith(("licenses/", "LICENSE")):
                target = folder/name/tail
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dist.locate_file(item), target)
    qt = distribution("PySide6_Essentials").version
    for name in ("LGPL-3.0-only.txt", "GPL-3.0-only.txt"):
        cache = BUILD/"licenses"/name
        if not cache.exists():
            cache.parent.mkdir(exist_ok=True)
            url = "https://raw.githubusercontent.com/spdx/license-list-data/main/text/"+name
            with urlopen(url, timeout=30) as response:
                body = response.read()
            if b"GENERAL PUBLIC LICENSE" not in body:
                raise RuntimeError("Missing license text")
            cache.write_bytes(body)
        shutil.copyfile(cache, folder/name)
    (folder/"Qt.txt").write_text(
        f"Qt, PySide6 and Shiboken {qt} — The Qt Company Ltd and contributors.\n"
        "Used under GNU LGPL version 3. See the included LGPL and GPL texts.\n"
        "These shared libraries are unmodified and can be replaced in _internal.\n"
        "Modification and reverse engineering for debugging such modifications are permitted.\n"
        "Corresponding source code:\n"
        f"https://download.qt.io/archive/qt/{qt.rsplit('.',1)[0]}/{qt}/submodules/\n"
        f"https://code.qt.io/cgit/pyside/pyside-setup.git/tag/?h=v{qt}\n", encoding="utf8")


def check_models(folder):
    for module in MODELS.values():
        path = folder/module.MODEL.name
        if hashlib.sha256(path.read_bytes()).hexdigest() != module.MODEL_SHA256:
            raise RuntimeError(f"模型校验失败：{path}")


def main():
    os.chdir(ROOT)
    check_models(ROOT/"koicut"/"models")
    BUILD.mkdir(parents=True, exist_ok=True)
    ico = icon()
    model_args = []
    for module in MODELS.values():
        model_args.extend(["--add-data", f"{module.MODEL}{os.pathsep}koicut/models"])
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir",
                    "--windowed", "--noupx", "--log-level", "WARN", "--name", "KoiCut",
                    "--icon", str(ico), "--add-data", f"{ico}{os.pathsep}.",
                    *model_args,
                    "--distpath", str(BUILD/"dist"), "--workpath", str(BUILD/"work"),
                    "--specpath", str(BUILD), "windows_entry.py"], check=True)
    app = BUILD/"dist"/"KoiCut"
    # OpenCV bundles a separate plug-in for video playback; KoiCut reads
    # still images through Pillow and has no video inputs.
    for video in (app/"_internal").rglob("opencv_videoio_ffmpeg*.dll"):
        video.unlink()
    notices(app/"licenses")
    for doc in ("LICENSE", "DESIGN.md"):
        shutil.copyfile(ROOT/doc, app/doc)
    (app/"使用说明.txt").write_text((ROOT/"portable.txt").read_text(encoding="utf8"),
                                    encoding="utf-8-sig")
    # Never archive a user's working tree, settings or output directory.
    out = ROOT/"output"/"release"
    out.mkdir(exist_ok=True)
    path = out/(NAME+".zip")
    archive = BUILD/(NAME+".zip")
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=7) as z:
        for file in sorted(app.rglob("*")):
            if file.is_file():
                rel = file.relative_to(app)
                if file.is_symlink() or set(rel.parts) & {"private", "output", ".git", ".venv"}:
                    raise ValueError(rel)
                z.write(file, Path(NAME)/rel)
    with TemporaryDirectory(prefix="KoiCut 验证 ", dir=BUILD) as tmp:
        with ZipFile(archive) as z:
            z.extractall(tmp)
        check_models(Path(tmp)/NAME/"_internal"/"koicut"/"models")
        env = {k:v for k,v in os.environ.items() if not k.startswith(("PYTHON", "QT_", "VIRTUAL_ENV"))}
        windows = os.environ["SystemRoot"]
        env["PATH"] = os.pathsep.join([str(Path(windows)/"System32"), windows])
        subprocess.run([str(Path(tmp)/NAME/"KoiCut.exe"), "--self-test"], cwd=tmp, env=env,
                       check=True, timeout=90)
    archive.replace(path)
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    path.with_suffix(".sha256").write_text(f"{checksum}  {path.name}\n", encoding="ascii")
    print(path.name, path.stat().st_size, checksum)


if __name__ == "__main__":
    main()
