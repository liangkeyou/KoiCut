"""Local paper mockups. Only the flattened presentation PNG leaves this dialog."""
from functools import lru_cache
from math import hypot
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QColorDialog, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QSizePolicy, QSlider, QVBoxLayout,
)


PALETTES = {
    "朱红 · 米白": ((175, 30, 39), (255, 247, 225)),
    "象牙白 · 靛青": ((252, 245, 223), (34, 57, 88)),
    "墨黑 · 素绢": ((37, 39, 38), (230, 218, 190)),
    "松绿 · 浅杏": ((25, 91, 79), (255, 235, 209)),
    "暖金 · 绛红": ((223, 181, 105), (105, 21, 35)),
}
# Coordinates point from the light towards the cast shadow.
LIGHTS = {"左上": (1, 1), "右上": (-1, 1), "左下": (1, -1), "右下": (-1, -1),
          "正上": (0, 1), "正下": (0, -1), "左侧": (1, 0), "右侧": (-1, 0)}


@lru_cache(maxsize=2)
def _texture(material):
    """Repeatable grain and long, partially embedded fibres on a seamless tile."""
    rng = np.random.default_rng(721)
    n = 1024
    grain = rng.standard_normal((n, n), dtype=np.float32)
    if material == "卡纸":
        return grain * 2.8 + cv2.GaussianBlur(grain, (3, 3), .7) * 4
    fibres = np.zeros_like(grain)
    for x, y, dx, dy, tone in rng.integers(
            (0, 0, -23, -14, -16), (n, n, 24, 15, 22), (6200, 5)).tolist():
        cv2.line(fibres, (x, y), (x+dx, y+dy), tone)
    cloud = cv2.resize(rng.standard_normal((68, 68), dtype=np.float32),
                       (n, n), interpolation=cv2.INTER_CUBIC)
    # Crossfade opposite halves to avoid a visible straight repeat in the wash.
    ramp = np.abs(np.linspace(-1, 1, n, dtype=np.float32))
    for axis, weight in ((0, ramp[:, None]), (1, ramp)):
        cloud = cloud*(1-weight) + np.roll(cloud, n//2, axis)*weight
    return grain*2 + cloud*6 + cv2.GaussianBlur(fibres, (3, 3), .55)


def _preview_mask(mask, limit=960):
    h, w = mask.shape
    scale = min(1., limit/max(h, w))
    size = max(1, round(w*scale)), max(1, round(h*scale))
    # Downsample coverage, not a thresholded silhouette.
    pixels = np.multiply(mask, 255, dtype=np.uint8)
    return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA).astype(np.float32)/255


def _cover(image, size):
    return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)


def render(mask, colors, width_mm, *, material="卡纸", light="左上", shadow=55,
           background=None):
    """Render bool or fractional coverage. Background is a PIL RGB image."""
    h, w = mask.shape
    paper, base = colors
    if background is None:
        result = Image.new("RGB", (w, h), base)
    else:
        result = _cover(background, (w, h))
    dx, dy = LIGHTS[light]
    # Bound the halo even on extremely narrow or high-density print layouts.
    pitch = min(28., max(1., w/width_mm))
    lift = .7 if material == "卡纸" else .4
    distance = max(1., pitch*lift)/hypot(dx, dy)
    sx, sy = round(dx*distance), round(dy*distance)
    radius = max(2, round(distance*1.35))
    halo = radius + max(abs(sx), abs(sy)) + 1
    texture = _texture(material)
    n = len(texture)
    # Work in overlapping tiles. Only the final image needs full-size RGB storage.
    for y in range(0, h, 512):
        for x in range(0, w, 512):
            right, bottom = min(w, x+512), min(h, y+512)
            left, top = max(0, x-halo), max(0, y-halo)
            area = mask[top:bottom+halo, left:right+halo].astype(np.float32)
            area = np.pad(area, 1)
            i, j = y-top+1, x-left+1
            rows, cols = bottom-y, right-x

            def sample(field, ox=0, oy=0):
                return field[i-oy:i-oy+rows, j-ox:j-ox+cols]

            alpha = sample(area)
            relief = sample(area, -dx, -dy) - sample(area, dx, dy)
            xx, yy = np.arange(x, right), np.arange(y, bottom)[:, None]
            grain = texture[yy % n, xx % n]
            lighting = dx*(.5-xx/w) + dy*(.5-yy/h)
            tone = grain + relief*23 + lighting.astype(np.float32)*11
            back = np.asarray(result.crop((x, y, right, bottom)), dtype=np.float32)
            if shadow:
                kernel = 2*radius+1
                blur = cv2.GaussianBlur(area, (kernel, kernel), radius/2.6,
                                        borderType=cv2.BORDER_CONSTANT)
                # Extract the translated blur, with zero coverage outside the canvas.
                cast = cv2.warpAffine(blur, np.float32([[1, 0, sx-j], [0, 1, sy-i]]),
                                      (cols, rows))
                back *= (1 - shadow/100*(.76*cast + .38*sample(blur)))[..., None]
            front = tone[..., None] + np.asarray(paper, dtype=np.float32)
            out = back + (front-back)*alpha[..., None]
            result.paste(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), (x, y))
    return result


def export_png(path, mask, colors, width_mm, **options):
    image = render(mask, colors, width_mm, **options)
    dpi = image.width*25.4/width_mm
    with NamedTemporaryFile(dir=Path(path).parent, delete_on_close=False) as tmp:
        image.save(tmp, format="PNG", dpi=(dpi, dpi))
        tmp.close()
        Path(tmp.name).replace(path)


class _Export(QThread):
    error = ""

    def run(self):
        try:
            export_png(*self.args, **self.options)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class Showcase(QDialog):
    def __init__(self, parent, mask, colors, width_mm):
        super().__init__(parent)
        self.setWindowTitle("成品模拟")
        self.resize(1020, 690)
        self.mask, self.width_mm = mask, width_mm
        self.small = _preview_mask(mask)
        self.colors = tuple(colors)
        self.background = self.thumb = self.worker = self.pix = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(20)
        self.view = QLabel()
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.view.setMinimumSize(300, 240)
        self.view.setStyleSheet("background:#dedfd9;border-radius:8px;padding:12px")
        layout.addWidget(self.view, 1)
        panel = QVBoxLayout()
        layout.addLayout(panel)
        panel.addWidget(QLabel("成品模拟", objectName="title"))
        h, w = mask.shape
        panel.addWidget(QLabel(f"{w} × {h} px  ·  宽 {width_mm:g} mm", objectName="muted"))
        panel.addWidget(QLabel("纸张与配色", objectName="header"))
        form = QFormLayout()
        panel.addLayout(form)
        self.material = QComboBox()
        self.material.addItems(["卡纸", "宣纸"])
        form.addRow("材质", self.material)
        self.palette_box = QComboBox()
        self.palette_box.addItem("当前配色", self.colors)
        for title, pair in PALETTES.items():
            self.palette_box.addItem(title, pair)
        self.palette_box.addItem("自选颜色")
        form.addRow("配色", self.palette_box)
        self.swatches = []
        for index, title in enumerate(("纸色", "衬底")):
            button = QPushButton()
            button.clicked.connect(lambda checked=False, i=index: self.pick(i))
            self.swatches.append(button)
            form.addRow(title, button)
        self.sync_colors()
        row = QHBoxLayout()
        panel.addLayout(row)
        choose = QPushButton("选择衬底图…")
        choose.clicked.connect(self.choose_background)
        row.addWidget(choose)
        self.clear = QPushButton("恢复纯色")
        self.clear.setEnabled(False)
        self.clear.clicked.connect(self.clear_background)
        row.addWidget(self.clear)
        self.caption = QLabel("图片居中裁切，铺满画面", objectName="muted")
        panel.addWidget(self.caption)
        panel.addWidget(QLabel("光影", objectName="header"))
        self.light = QComboBox()
        self.light.addItems(list(LIGHTS))
        self.shadow = QSlider(Qt.Orientation.Horizontal)
        self.shadow.setRange(0, 100)
        self.shadow.setValue(55)
        self.strength = QLabel("阴影 55%")
        form = QFormLayout()
        panel.addLayout(form)
        form.addRow("光源方向", self.light)
        form.addRow(self.strength, self.shadow)
        panel.addStretch()
        self.status = QLabel("仅导出展示图，原稿不变", objectName="muted")
        panel.addWidget(self.status)
        self.save = QPushButton("导出展示图 PNG…", objectName="export")
        self.save.clicked.connect(self.export)
        panel.addWidget(self.save)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        panel.addWidget(close)
        self.timer = QTimer(self, singleShot=True, interval=45)
        self.timer.timeout.connect(self.refresh)
        self.palette_box.currentIndexChanged.connect(self.preset)
        self.material.currentIndexChanged.connect(self.schedule)
        self.light.currentIndexChanged.connect(self.schedule)
        self.shadow.valueChanged.connect(self.schedule)
        self.refresh()

    def sync_colors(self):
        for button, rgb in zip(self.swatches, self.colors):
            color = QColor(*rgb)
            fg = "#202525" if color.lightness() > 135 else "white"
            button.setText(color.name().upper())
            button.setStyleSheet(f"background:{color.name()};color:{fg}")

    def preset(self):
        pair = self.palette_box.currentData()
        if pair:
            self.colors = pair
            self.sync_colors()
            self.clear_background()

    def pick(self, index):
        color = QColorDialog.getColor(QColor(*self.colors[index]), self, "自选颜色")
        if color.isValid():
            pair = list(self.colors)
            pair[index] = color.getRgb()[:3]
            self.colors = tuple(pair)
            self.palette_box.setCurrentIndex(self.palette_box.count()-1)
            self.sync_colors()
            if index:
                self.clear_background()
            self.schedule()

    def choose_background(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择衬底图", "", "图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if not path:
            return
        try:
            with Image.open(path) as source:
                if source.width*source.height > 40_000_000:
                    raise ValueError("衬底图超过 4000 万像素，请先缩小副本。")
                ImageOps.exif_transpose(source, in_place=True)
                if source.has_transparency_data:
                    rgba = source.convert("RGBA")
                    image = Image.new("RGB", source.size, self.colors[1])
                    image.paste(rgba, (0, 0), rgba)
                else:
                    image = source.convert("RGB")
                thumb = _cover(image, self.small.shape[::-1])
        except Exception as exc:
            QMessageBox.warning(self, "无法读取衬底图", str(exc))
            return
        self.background, self.thumb = image, thumb
        self.caption.setText("已铺满 · " + Path(path).name[:18])
        self.clear.setEnabled(True)
        self.schedule()

    def clear_background(self):
        self.background = self.thumb = None
        self.caption.setText("图片居中裁切，铺满画面")
        self.clear.setEnabled(False)
        self.schedule()

    def options(self):
        return dict(material=self.material.currentText(), light=self.light.currentText(),
                    shadow=self.shadow.value())

    def schedule(self):
        self.strength.setText(f"阴影 {self.shadow.value()}%")
        self.timer.start()

    def refresh(self):
        image = render(self.small, self.colors, self.width_mm, background=self.thumb, **self.options())
        self.pix = QPixmap.fromImage(QImage(image.tobytes(), image.width, image.height,
                                            image.width*3, QImage.Format.Format_RGB888))
        self.fit()

    def fit(self):
        if self.pix:
            self.view.setPixmap(self.pix.scaled(self.view.contentsRect().size(),
                                                Qt.AspectRatioMode.KeepAspectRatio,
                                                Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出展示图", "成品展示.png", "PNG 图片 (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
            if Path(path).exists() and QMessageBox.question(
                    self, "覆盖展示图", f"{path} 已存在，是否覆盖？") != QMessageBox.StandardButton.Yes:
                return
        self.status.setText("正在渲染原尺寸展示图…")
        self.setEnabled(False)
        self.worker = _Export(self)
        self.worker.args = path, self.mask, self.colors, self.width_mm
        self.worker.options = dict(background=self.background, **self.options())
        self.worker.finished.connect(self.exported)
        self.worker.start()

    def exported(self):
        self.setEnabled(True)
        error = self.worker.error
        self.worker.deleteLater()
        self.worker = None
        self.status.setText("导出失败" if error else "展示图已保存")
        if error:
            QMessageBox.warning(self, "无法导出展示图", error)

    def reject(self):
        if self.worker is None:
            super().reject()
