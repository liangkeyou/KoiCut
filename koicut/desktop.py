"""Offline single-document studio. A worker serializes full-resolution processing."""
import json
from pathlib import Path
import cv2
import numpy as np

from PySide6.QtCore import Qt, QThread, Signal, QSize, QSettings
from PySide6.QtGui import QImage, QPixmap, QIcon, QPainter, QColor, QShortcut, QTransform
from PySide6.QtWidgets import (
    QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QPushButton, QComboBox, QCheckBox, QDoubleSpinBox, QSpinBox, QFileDialog,
    QGraphicsScene, QGraphicsView, QMessageBox, QScrollArea, QButtonGroup,
    QTabWidget, QColorDialog, QGridLayout, QInputDialog, QDialog,
)

from .pipeline import prepare
from .hybrid import zone_preview
from .precision import SHEETS, enlarge_rgb, fitted_width, preview, target_size
from .sample import sample
from .storage import export_bundle, load_rgb, paper
from . import __version__


STYLE = """
QWidget {font: 10pt 'Microsoft YaHei UI'; color:#263936; background:#faf9f5}
QLabel#title {font: bold 19pt 'Microsoft YaHei UI'; color:#952e26}
QLabel#header {font-weight:bold;color:#285851;padding-top:6px}
QLabel#muted {color:#596c69;font-size:9pt}
QPushButton,QComboBox,QSpinBox,QDoubleSpinBox {
    background:#ffffff; border:1px solid #d7dcd6;border-radius:5px;padding:7px 10px}
QPushButton:hover {background:#f2ede4;border-color:#afbaa9}
QPushButton:checked {background:#e2eee8;border-color:#2a6859;color:#205246}
QPushButton#action {background:#20564d;color:white;border:none;padding:10px 15px}
QPushButton#export {background:#a1392d;color:white;border:none;padding:10px 18px}
QPushButton:disabled {color:#959e9b}
QGraphicsView {background:#dedfd9;border:none;border-radius:7px}
QScrollArea {border:none}
QTabWidget::pane {border:none}
QTabBar::tab {padding:8px 12px;background:#eaece7;border-bottom:2px solid #eaece7}
QTabBar::tab:selected {color:#20564d;border-bottom:2px solid #20564d;font-weight:bold}
"""
FILTER = "图片 (*.png *.jpg *.jpeg *.tif *.tiff *.webp *.bmp)"


def pixmap(array):
    fmt = QImage.Format.Format_Grayscale8 if array.ndim == 2 else QImage.Format.Format_RGB888
    h, w = array.shape[:2]
    return QPixmap.fromImage(QImage(array.data, w, h, array.strides[0], fmt))


class Canvas(QGraphicsView):
    pinpoint = Signal(float, float)

    def mousePressEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            pos = self.mapToScene(event.position().toPoint())
            if self.sceneRect().contains(pos):
                self.pinpoint.emit(pos.x()/self.sceneRect().width(), pos.y()/self.sceneRect().height())
            return
        super().mousePressEvent(event)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = self.scene().addPixmap(QPixmap())
        self.pixels = None
        self.preview_size = None
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.fitted = True

    def display(self, pixels):
        self.viewport().update()
        self.pixels = pixels
        self.preview_size = None
        h, w = pixels.shape[:2]
        self.setSceneRect(0, 0, w, h)
        if self.fitted:
            self.fit()
        else:
            self.refresh()

    def refresh(self):
        """Area sampling at display density without changing scene coordinates."""
        ratio = self.transform().m11() * self.devicePixelRatioF()
        self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation
                                        if ratio < 1 else Qt.TransformationMode.FastTransformation)
        if self.pixels is None:
            return
        h, w = self.pixels.shape[:2]
        size = max(1, round(w*min(1., ratio))), max(1, round(h*min(1., ratio)))
        if self.preview_size == size:
            return
        self.preview_size = size
        image = (self.pixels if size == (w, h) else
                 cv2.resize(self.pixels, size, interpolation=cv2.INTER_AREA))
        self.item.setPixmap(pixmap(image))
        self.item.setTransform(QTransform.fromScale(w / size[0], h / size[1]))

    def fit(self):
        self.fitted = True
        self.fitInView(self.sceneRect().adjusted(-14,-14,14,14), Qt.AspectRatioMode.KeepAspectRatio)
        self.refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit()

    def wheelEvent(self, event):
        factor = 1.22 if event.angleDelta().y() > 0 else 1 / 1.22
        if 0.005 < self.transform().m11() * factor < 48:
            self.fitted = False
            self.scale(factor, factor)
            self.refresh()


class Task(QThread):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.error = None

    def run(self):
        try:
            self.result = self.function()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def button(layout, text, func, style=""):
    widget = QPushButton(text)
    widget.setObjectName(style)
    widget.clicked.connect(lambda: func())
    layout.addWidget(widget)
    return widget


def label(layout, text, style="muted"):
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setWordWrap(True)
    layout.addWidget(widget)
    return widget


class Studio(QMainWindow):
    ready = Signal()

    def __init__(self):
        super().__init__()
        # Keep the original settings location so upgrades retain user presets.
        self.settings = QSettings("InkCutLocal", "Studio1")
        self.setWindowTitle(f"剪纸线稿初步提取工具——KoiCut  {__version__}")
        self.resize(1280, 840)
        self.setStyleSheet(STYLE)
        self.work = self.job = self.guide = None
        self.native = None
        self.colors = [QColor(self.settings.value("ink", "#9e1a22")),
                       QColor(self.settings.value("paper_color", "#fff9eb"))]
        self.filename = "示例 · 月下折梅"
        self.panel = QWidget()
        self.setCentralWidget(self.panel)
        root = QVBoxLayout(self.panel)
        root.setContentsMargins(20,12,20,12)
        root.setSpacing(12)
        top = QHBoxLayout()
        root.addLayout(top)
        label(top, "KoiCut", "title")
        label(top, f"  {__version__}    /    本地刻纸工作台").setWordWrap(False)
        top.addStretch()
        button(top, "打开原图", lambda: self.open_image(False))
        button(top, "检测 PS 成稿", lambda: self.open_image(True))
        self.save = button(top, "导出至文件夹", self.export, "export")
        body = QHBoxLayout()
        body.setSpacing(18)
        root.addLayout(body, 1)
        stage = QVBoxLayout()
        body.addLayout(stage, 1)
        bar = QHBoxLayout()
        stage.addLayout(bar)
        self.view_buttons = QButtonGroup(self)
        for i, text in enumerate(("原图", "线稿", "阳刻", "纸色", "结构", "对比")):
            b = button(bar, text, lambda i=i: self.view(i))
            b.setCheckable(True)
            self.view_buttons.addButton(b, i)
        bar.addStretch()
        button(bar, "适应画布", lambda: self.canvas.fit())
        self.canvas = Canvas()
        self.point = None
        self.canvas.pinpoint.connect(self.pinpoint)
        stage.addWidget(self.canvas, 1)
        self.options = QGridLayout()
        stage.addLayout(self.options)
        self.choices = QButtonGroup(self)
        tabs = self.tabs = QTabWidget()
        tabs.setFixedWidth(315)
        body.addWidget(tabs)

        def tab(title):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            controls = QWidget()
            scroll.setWidget(controls)
            tabs.addTab(scroll, title)
            return QVBoxLayout(controls)

        side = tab("创作")
        inspect_side = tab("结构")
        output = tab("输出")
        precision = tab("增强")
        tabs.tabBar().setExpanding(True)
        side.setSpacing(11)
        self.name = label(side, self.filename, "header")
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.denoise = QComboBox()
        self.denoise.addItems(["关闭净化", "轻度 · 保留细节", "标准 · 去碎点和针孔", "强力 · 过滤密集纹理"])
        self.denoise.setCurrentIndex(self.settings.value("denoise", 2, int))
        side.addWidget(self.denoise)
        self.create_box = QWidget()
        side.addWidget(self.create_box)
        creation = QVBoxLayout(self.create_box)
        creation.setContentsMargins(0,0,0,0)
        label(creation, "01   线稿与留黑", "header")
        self.polarity = QComboBox()
        for title, key in (("自动判断 · 暗图优先阴刻", "auto"),
                           ("阴阳混刻 · 主体优先", "hybrid"),
                           ("阳刻 · 留黑线", "positive"), ("阴刻 · 刻白线", "negative")):
            self.polarity.addItem(title, key)
        self.polarity.setCurrentIndex(max(0, self.polarity.findData(self.settings.value("polarity", "auto"))))
        creation.addWidget(self.polarity)
        self.technique = label(creation, "")
        self.mix_box = QWidget()
        creation.addWidget(self.mix_box)
        mix = QVBoxLayout(self.mix_box)
        mix.setContentsMargins(0, 0, 0, 0)
        self.background = QSpinBox()
        self.background.setRange(0, 100)
        self.background.setPrefix("背景简化  ")
        self.background.setSuffix(" %")
        self.background.setValue(self.settings.value("background", 55, int))
        mix.addWidget(self.background)
        self.focus_label = label(mix, "自动主体 · Shift + 左键指定中心")
        button(mix, "恢复自动主体", lambda: self.pinpoint(None, None))
        zones = button(mix, "查看分区 · 橙阳刻 / 蓝阴刻", lambda: self.view(8))
        zones.setCheckable(True)
        zones.setEnabled(False)
        self.view_buttons.addButton(zones, 8)
        self.mix_box.setVisible(self.polarity.currentData() == "hybrid")
        self.polarity.currentIndexChanged.connect(
            lambda: self.mix_box.setVisible(self.polarity.currentData() == "hybrid"))
        self.mode = QComboBox()
        for text, key in [("均衡提线", "balanced"), ("精细提线", "fine"),
                          ("简化降噪", "clean"), ("PS 铅笔线稿", "scan")]:
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.settings.value("mode", "balanced"))))
        creation.addWidget(self.mode)
        self.guide_button = button(creation, "附加同尺寸 PS 线稿", self.toggle_guide)
        form = QFormLayout()
        creation.addLayout(form)
        self.detail = QSpinBox()
        self.detail.setRange(0, 100)
        self.detail.setValue(self.settings.value("detail", 50, int))
        form.addRow("细节保留", self.detail)
        self.stroke = QSpinBox()
        self.stroke.setRange(-5, 5)
        self.stroke.setSuffix(" px")
        self.stroke.setToolTip("仅主动调整时收缩或扩张线条；可能断开或粘连，请复核。")
        form.addRow("线条单边增减", self.stroke)
        self.bias = QSpinBox()
        self.bias.setRange(-30, 30)
        self.bias.setValue(self.settings.value("bias", 0, int))
        form.addRow("自定义留黑 ±30", self.bias)
        self.repair = QCheckBox("沿原图笔迹修补断线")
        self.repair.setChecked(self.settings.value("repair", True, bool))
        creation.addWidget(self.repair)
        self.trace_limit = QSpinBox()
        self.trace_limit.setRange(0, 24)
        self.trace_limit.setPrefix("双向追线跨度  ")
        self.trace_limit.setSuffix(" px")
        self.trace_limit.setSpecialValueText("仅原版短断点修补")
        self.trace_limit.setValue(self.settings.value("trace_limit", 10, int))
        self.trace_limit.setEnabled(self.repair.isChecked())
        self.repair.toggled.connect(self.trace_limit.setEnabled)
        creation.addWidget(self.trace_limit)
        button(creation, "重新生成六套方案", self.generate, "action")
        self.trace_button = button(creation, "查看追线位置", lambda: self.view(9))
        self.trace_button.setCheckable(True)
        self.trace_button.setEnabled(False)
        self.view_buttons.addButton(self.trace_button, 9)
        self.trace_next = button(creation, "定位下一处追线", self.next_trace)
        self.trace_next.setEnabled(False)
        self.presets = QComboBox()
        self.presets.addItem("选择个人参数预设", None)
        for name, values in json.loads(self.settings.value("presets", "{}")).items():
            self.presets.addItem(name, values)
        self.presets.activated.connect(self.use_preset)
        creation.addWidget(self.presets)
        button(creation, "保存当前参数为预设", self.save_preset)
        label(creation, "精修请导出透明图层到 PS。按 F11 全屏，滚轮缩放，拖动平移。")
        self.inspect_box = QWidget()
        self.inspect_box.hide()
        side.addWidget(self.inspect_box)
        threshold_box = QVBoxLayout(self.inspect_box)
        label(threshold_box, "成稿二值化 · 低于此灰度保留", "header")
        self.threshold = QSpinBox()
        self.threshold.setRange(1,255)
        self.threshold.setValue(128)
        threshold_box.addWidget(self.threshold)
        button(threshold_box, "生成净化副本", lambda: self.generate(inspect=True), "action")
        label(threshold_box, "默认检测原稿。净化稿独立列出，点击底部切换，确认五官、花纹和细线后再导出。")
        side.addStretch()
        side = inspect_side
        label(side, "02   几何复检", "header")
        sheet_bar = QHBoxLayout()
        side.addLayout(sheet_bar)
        for sheet in SHEETS:
            button(sheet_bar, sheet, lambda s=sheet: self.set_size(s))
        self.sheet_info = label(side, "")
        label(side, "按横竖自动适配，四边至少留 8 mm。也可直接填写整图宽度。")
        dims = QFormLayout()
        side.addLayout(dims)
        self.width_mm = QDoubleSpinBox()
        self.width_mm.setRange(1, 3000)
        self.width_mm.setValue(self.settings.value("width", 280., float))
        self.limit = QDoubleSpinBox()
        self.limit.setDecimals(4)
        self.limit.setRange(0, 100)
        self.limit.setSingleStep(.05)
        self.limit.setValue(self.settings.value("limit", 0., float))
        self.limit.setSpecialValueText("关闭")
        dims.addRow("整图宽 mm", self.width_mm)
        dims.addRow("窄线参考 mm", self.limit)
        label(side, "宽度含留白。参考值由你指定，仅作几何提示，不代表纸张极限。")
        button(side, "更新结构检测", lambda: self.check(self.active, 4))
        self.stats = label(side, "", "header")
        self.locate = button(side, "定位下一片", self.next_island)
        label(side, "红色  ·  主体外的独立纸片\n橙色  ·  主体上偏窄的中心线\n灰色  ·  最大连通部分")
        side.addStretch()
        label(output, "03   纸色模拟", "header")
        self.swatches = [button(output, "", lambda i=i: self.choose_color(i)) for i in range(2)]
        self.refresh_colors()
        label(output, "打印副本", "header")
        self.resolution = QComboBox()
        for text, value in [("只导出原像素 PNG", 0), ("另存 300 DPI TIFF", 300), ("另存 600 DPI TIFF", 600)]:
            self.resolution.addItem(text, value)
        output.addWidget(self.resolution)
        self.export_info = label(output, "")
        label(output, "TIFF 按结构页图宽重采样，不会创造新细节。打印请关闭自动缩放；缩小后复检打印副本。")
        label(output, "导出包含各方案与结构标注。需要 SVG、PDF 或放大刻稿时，请在「增强」页选择。")
        output.addStretch()
        label(precision, "04   几何保真放大", "header")
        self.quality_info = label(precision, "")
        self.vector_output = QCheckBox("导出 SVG 和矢量 PDF")
        precision.addWidget(self.vector_output)
        self.enlarge = QComboBox()
        for text, value in (("不另存放大位图", 0), ("2 倍", 2), ("4 倍", 4), ("8 倍", 8),
                            ("按图宽 · 300 DPI", 300), ("按图宽 · 600 DPI", 600),
                            ("按图宽 · 1200 DPI", 1200), ("自定义像素宽度", -1)):
            self.enlarge.addItem(text, value)
        precision.addWidget(self.enlarge)
        self.custom_px = QSpinBox()
        self.custom_px.setRange(1, 30000)
        self.custom_px.setValue(4096)
        self.custom_px.setSuffix(" px")
        self.custom_px.hide()
        precision.addWidget(self.custom_px)
        self.color_copy = QCheckBox("同尺寸另存保边放大原图")
        precision.addWidget(self.color_copy)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0, .35)
        self.tolerance.setValue(.32)
        self.tolerance.setSingleStep(.01)
        self.tolerance.setPrefix("轮廓偏差上限  ")
        self.tolerance.setSuffix(" px")
        self.tolerance.setSpecialValueText("0 · 完全保留像素台阶")
        precision.addWidget(self.tolerance)
        self.target_info = label(precision, "")
        self.preview_button = button(precision, "画布中心 · 8 倍对照", self.precision_preview)
        label(precision, "先放大并拖动要看的线条到画布中心。预览为抗锯齿显示，放大 PNG / TIFF 是纯黑白。")
        label(precision, "仅增强选定稿，按结构页图宽计算。上方「导出至文件夹」一并保存。")
        label(precision, "可选 · 低清原图重新提线", "header")
        self.retry_large = button(precision, "按所选尺寸放大原图再提线", self.try_large)
        self.undo_large = button(precision, "返回原始像素重新提线", self.restore_native)
        label(precision, "试算会重新分区，可能改变连通性；严格保真请直接导出。上限 4000 万像素，不适用于 PS 成稿或附加线稿。")
        precision.addStretch()
        for control in (self.enlarge.currentIndexChanged, self.custom_px.valueChanged,
                        self.tolerance.valueChanged, self.vector_output.toggled):
            control.connect(self.precision_info)
        QShortcut("F11", self, activated=lambda: self.showNormal() if self.isFullScreen() else self.showFullScreen())
        self.status = label(root, "正在准备本地示例…")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        for spin in (self.limit, self.width_mm):
            spin.valueChanged.connect(self.dirty)
        for widget in (self.detail, self.bias, self.stroke):
            widget.valueChanged.connect(self.dirty)
        self.mode.currentIndexChanged.connect(self.dirty)
        self.polarity.currentIndexChanged.connect(self.dirty)
        self.background.valueChanged.connect(self.dirty)
        self.repair.toggled.connect(self.dirty)
        self.trace_limit.valueChanged.connect(self.dirty)
        self.threshold.valueChanged.connect(self.dirty)
        self.denoise.currentIndexChanged.connect(self.dirty)
        self.generate(sample(), self.filename)

    def pinpoint(self, x, y):
        if not self.work or self.work.lines is None or self.polarity.currentData() != "hybrid":
            return
        if x is not None and self.last_view == 5:
            self.status.setText("请先切换到原图或单幅视图，再按 Shift + 左键指定主体。")
            return
        self.point = None if x is None else (x, y)
        self.generate()

    def dirty(self):
        if self.work:
            self.preview_button.setEnabled(False)
            self.save.setEnabled(False)
            self.status.setText("参数已改动：图宽和窄线请更新结构检测；提线、偏移或灰度请在创作页应用。")

    def set_size(self, sheet):
        self.width_mm.setValue(fitted_width(self.work.rgb.shape[:2], sheet))
        self.check(self.active, 4)

    def use_preset(self, index):
        params = self.presets.itemData(index)
        if params:
            self.mode.setCurrentIndex(self.mode.findData(params["mode"]))
            self.polarity.setCurrentIndex(self.polarity.findData(params.get("polarity", "auto")))
            self.background.setValue(params.get("background", 55))
            self.detail.setValue(params["detail"])
            self.bias.setValue(params["bias"])
            self.stroke.setValue(params.get("stroke", 0))
            self.denoise.setCurrentIndex(params.get("denoise", 2))
            self.repair.setChecked(params["repair"])
            self.trace_limit.setValue(params.get("trace_limit", 10))

    def save_preset(self):
        name, ok = QInputDialog.getText(self, "个人预设", "名称（同名更新）")
        if ok and name.strip():
            name = name.strip()
            values = dict(mode=self.mode.currentData(), detail=self.detail.value(), stroke=self.stroke.value(),
                          denoise=self.denoise.currentIndex(), polarity=self.polarity.currentData(),
                          background=self.background.value(),
                          bias=self.bias.value(), repair=self.repair.isChecked(),
                          trace_limit=self.trace_limit.value())
            saved = json.loads(self.settings.value("presets", "{}"))
            saved[name] = values
            self.settings.setValue("presets", json.dumps(saved))
            self.presets.clear()
            self.presets.addItem("选择个人参数预设", None)
            for text, params in saved.items():
                self.presets.addItem(text, params)
            self.presets.setCurrentText(name)

    def choose_color(self, i):
        color = QColorDialog.getColor(self.colors[i], self, "选择预览颜色")
        if color.isValid():
            self.colors[i] = color
            self.settings.setValue(("ink", "paper_color")[i], color.name())
            self.refresh_colors()
            self.view(3)

    def refresh_colors(self):
        for title, b, c in zip(("留纸", "衬底"), self.swatches, self.colors):
            b.setText(f"{title}    {c.name()}")
            fg = "black" if c.lightness() > 140 else "white"
            b.setStyleSheet(f"background-color:{c.name()};color:{fg}")

    def run(self, message, fn, done):
        self.panel.setEnabled(False)
        self.status.setText(message)
        self.job = Task(fn)
        self.callback = done
        self.job.finished.connect(self.finish)
        self.job.start()

    def finish(self):
        task, self.job = self.job, None
        self.panel.setEnabled(True)
        if task.error:
            self.status.setText("处理失败：" + task.error)
            QMessageBox.warning(self, "KoiCut", task.error)
        else:
            self.callback(task.result)
        task.deleteLater()
        self.ready.emit()

    def closeEvent(self, event):
        if self.job:
            self.status.setText("处理尚未结束，请稍后关闭。")
            event.ignore()
        else:
            event.accept()

    def open_image(self, inspect):
        path, _ = QFileDialog.getOpenFileName(self, "选择本地图片", "", FILTER)
        if path:
            self.generate(path, Path(path).name, inspect)

    def toggle_guide(self):
        if self.guide is None:
            path, _ = QFileDialog.getOpenFileName(self, "选择已对齐的 PS 线稿", "", FILTER)
            if not path:
                return
            self.generate(new_guide=path)
        else:
            self.generate(new_guide=False)

    def generate(self, source=None, name=None, inspect=False, new_guide=None, trial=None):
        replacing = source is not None
        if not replacing:
            source = self.work.rgb
            name = self.filename
        guide = None if replacing else self.guide
        if new_guide is not None:
            guide = new_guide or None
        params = ("inspect" if inspect else self.mode.currentData(), self.detail.value(),
                  self.bias.value(), self.repair.isChecked())
        threshold = self.threshold.value()
        stroke = self.stroke.value()
        denoise = self.denoise.currentIndex()
        polarity = self.polarity.currentData()
        background = self.background.value()
        trace_limit = self.trace_limit.value()
        point = None if replacing else self.point
        dims = self.width_mm.value(), self.limit.value()
        active = "原稿" if inspect else "均衡"
        if not replacing:
            active = self.active
            if inspect:
                active = "净化稿" if denoise else "原稿"
            if not inspect and self.work.params.get("bias") != params[2]:
                active = "自定义"

        def process():
            rgb = load_rgb(source) if isinstance(source, str) else source
            if trial:
                rgb = np.asarray(enlarge_rgb(rgb, trial))
            ref = load_rgb(guide) if isinstance(guide, str) else guide
            work = prepare(rgb, *params, guide=ref, preset="studio", threshold=threshold,
                           stroke=stroke, denoise=denoise, polarity=polarity,
                           background=background, point=point, trace_limit=trace_limit)
            check = work.check(active, *dims)
            stats = {}
            for key, mask in work.masks.items():
                if key == active:
                    count = check[1]["components"]
                else:
                    count = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)[0] - 1
                stats[key] = dict(components=count, ink_fraction=float(mask.mean()))
            work.params["comparisons"] = check[1]["comparisons"] = stats
            return work, ref, check

        def apply(result):
            if replacing:
                self.native = (source, self.filename) if trial else None
                if trial:
                    self.enlarge.setCurrentIndex(0)
            self.work, self.guide, check = result
            self.point = point
            self.focus_label.setText("自动主体 · Shift + 左键指定中心" if point is None else
                                     f"主体中心：横 {point[0]:.0%} · 纵 {point[1]:.0%}")
            self.filename = name
            h, w = self.work.rgb.shape[:2]
            self.name.setText(f"{name}\n{w} × {h} px")
            self.create_box.setVisible(not inspect)
            self.inspect_box.setVisible(inspect)
            if replacing:
                self.tabs.setCurrentIndex(1 if inspect else 0)
            self.mode.setEnabled(self.guide is None)
            self.guide_button.setText("移除 PS 线稿" if self.guide is not None else "附加同尺寸 PS 线稿")
            self.view_buttons.button(1).setEnabled(not inspect)
            self.trace_index = 0
            count = self.work.params.get("restored_pixels", 0)
            self.trace_button.setText(f"查看追线 · 红色 {count} px")
            self.trace_button.setEnabled(bool(count))
            self.trace_next.setEnabled(bool(count))
            negative = self.work.params.get("negative", False)
            mixed = self.work.zones is not None
            self.view_buttons.button(8).setEnabled(mixed)
            self.view_buttons.button(2).setText("成稿" if inspect else "混刻" if mixed else "阴刻" if negative else "阳刻")
            self.technique.setText(f"当前：混刻 · 阴刻区 {self.work.params['dark_fraction']:.0%}，分区图越亮越优先保留细节。" if mixed else
                                   "当前：阴刻 · 白线刻去，PS 白色图层叠黑底" if negative else
                                   "当前：阳刻 · 黑线保留，PS 黑色图层叠白底")
            self.view_buttons.button(5).setEnabled(not inspect)
            for b in self.choices.buttons():
                self.choices.removeButton(b)
                self.options.removeWidget(b)
                b.deleteLater()
            for i, (key, mask) in enumerate(self.work.masks.items()):
                stats = self.work.params["comparisons"][key]
                b = QPushButton(f"  {key}   {stats['ink_fraction']:.1%}  ·  {stats['components']} 块")
                b.setToolTip("黑色面积比例 · 四连通块总数（目标 1 块）")
                b.clicked.connect(lambda checked=False, k=key: self.check(k, 2))
                self.options.addWidget(b, i // 3, i % 3)
                b.setCheckable(True)
                self.choices.addButton(b)
                b.setProperty("key", key)
                b.setIcon(QIcon(pixmap(paper(mask)).scaled(64, 44, Qt.AspectRatioMode.KeepAspectRatio,
                                                           Qt.TransformationMode.SmoothTransformation)))
                b.setIconSize(QSize(64, 44))
            if replacing:
                self.canvas.fitted = True
            self.accept_check(active, 4 if inspect and replacing else 2, check)

        self.run("本机处理中 · 提线、分区与结构分析…", process, apply)

    def check(self, key, view):
        dims = self.width_mm.value(), self.limit.value()
        self.run("正在复检结构…", lambda: self.work.check(key, *dims),
                 lambda result: self.accept_check(key, view, result))

    def accept_check(self, key, view, result):
        self.active = key
        self.overlay, data = result
        self.report = data
        self.trace_index = 0
        risk = data.get("trace_between_pieces", 0)
        self.trace_next.setText(f"优先复核跨片白线 · {risk} 处" if risk else "定位下一处追线")
        self.island_index = 0
        self.locate.setEnabled(bool(data["island_points"]))
        for b in self.choices.buttons():
            b.setChecked(b.property("key") == key)
        scale = data["mm_per_pixel"]
        shape = self.work.rgb.shape[:2]
        sheet = next((s for s in SHEETS if fitted_width(shape, s) == data["width_mm"]), "自定义")
        self.sheet_info.setText(f"当前幅面 · {sheet}　整图 {data['width_mm']:g} × {scale*shape[0]:.2f} mm")
        text = f"独立纸片  {data['islands']}    ·    共 {data['components']} 块"
        if not data["components"]:
            text = "空白稿 · 未检测到保留区域"
        if data["reference_mm"]:
            text += ("\n参考宽度不足或等于一个像素" if data["reference_mm"] <= scale
                     else f"\n偏窄中心线  {data['narrow_pixels']} px")
        self.stats.setText(f"{text}\n{scale:.4f} mm / px")
        self.export_info.setText(f"整图 {data['width_mm']:g} × {scale*self.work.rgb.shape[0]:.2f} mm\n"
                                 f"源像素等效 {25.4/scale:.1f} DPI")
        self.view(view)
        self.preview_button.setEnabled(True)
        self.precision_info()
        self.save.setEnabled(True)
        self.settings.setValue("denoise", data["denoise"])
        connectivity = (f"主体外还有 {data['islands']} 片，请在结构页复核" if data["islands"] else
                        "像素连通，仍需核对线宽" if data["components"] else "无留黑区域")
        self.status.setText(f"{key}    /    黑色保留，白色刻去    /    {connectivity}")
        for setting, value in (("width", data["width_mm"]), ("limit", data["reference_mm"])):
            self.settings.setValue(setting, value)
        if self.work.lines is not None:
            for setting in ("detail", "bias", "mode", "repair", "polarity", "trace_limit"):
                self.settings.setValue(setting, data[setting])
            if self.polarity.currentData() != data["polarity"] or self.trace_limit.value() != data["trace_limit"]:
                self.dirty()
            if data["polarity"] == "hybrid":
                self.settings.setValue("background", data["background"])
                if self.background.value() != data["background"] or self.point != data["point"]:
                    self.dirty()
            if (self.detail.value(), self.bias.value(), self.mode.currentData(),
                self.repair.isChecked(), self.stroke.value()) != (
                    data["detail"], data["bias"], data["mode"], data["repair"], data["stroke"]):
                self.dirty()
        elif self.threshold.value() != data["threshold"]:
            self.dirty()
        if self.denoise.currentIndex() != data["denoise"]:
            self.dirty()

    def next_trace(self):
        points = self.report["trace_points"]
        x, y, area, risk = points[self.trace_index]
        self.view(9)
        self.canvas.fitted = False
        self.canvas.resetTransform()
        self.canvas.scale(6, 6)
        self.canvas.refresh()
        self.canvas.centerOn(x+.5, y+.5)
        tip = "白线两侧留纸不连通" if risk else "追线位置"
        self.status.setText(f"{tip} {self.trace_index+1}/{len(points)}（最多 300 处） · "
                            f"({x}, {y}) · {area} px · 切换原图与线稿复核")
        self.trace_index = (self.trace_index+1) % len(points)

    def next_island(self):
        points = self.report["island_points"]
        x, y, area = points[self.island_index]
        self.view(4)
        self.canvas.fitted = False
        self.canvas.resetTransform()
        zoom = min(12, max(1, 150 / area**0.5))
        self.canvas.scale(zoom, zoom)
        self.canvas.refresh()
        self.canvas.centerOn(x + .5, y + .5)
        self.status.setText(f"按面积定位 {self.island_index + 1}/{len(points)}（最多 500 片）"
                            f"   /   起点 ({x}, {y})   /   面积 {area} px²")
        self.island_index = (self.island_index + 1) % len(points)

    def view(self, index):
        self.view_buttons.button(index).setChecked(True)
        if index == 5 or getattr(self, "last_view", None) == 5:
            self.canvas.fitted = True
        self.last_view = index
        if index == 5:
            self.compare()
            return
        if index == 0:
            pixels = self.work.rgb
        elif index == 1:
            if self.work.cuts is not None:
                pixels = np.full(self.work.lines.shape, 150, np.uint8)
                pixels[self.work.lines] = 0
                pixels[self.work.cuts] = 255
            else:
                pixels = paper(~self.work.lines if self.work.params["negative"] else self.work.lines)
        elif index == 8:
            pixels = zone_preview(self.work.rgb, self.work.zones)
        elif index == 9:
            pixels = cv2.cvtColor(cv2.cvtColor(self.work.rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            pixels[self.work.restored] = (255, 35, 25)
        elif index == 4:
            pixels = self.overlay
        else:
            pixels = paper(self.work.masks[self.active], index == 3, self.paper_colors())
        self.canvas.display(pixels)

    def paper_colors(self):
        return [c.getRgb()[:3] for c in self.colors]

    def compare(self):
        """Bound the contact sheet size independently of the original resolution."""
        h, w = self.work.lines.shape
        scale = min(1200 / max(h, w), max(1, 400 / max(h, w)))
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        margin = 12
        header = 54
        sheet = QPixmap(3 * (w + margin), 2 * (h + header + margin))
        sheet.fill(Qt.GlobalColor.white)
        painter = QPainter(sheet)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        font = self.font()
        font.setPixelSize(30)
        painter.setFont(font)
        try:
            for i, (title, mask) in enumerate(self.work.masks.items()):
                x, y = (i % 3) * (w + margin), (i // 3) * (h + margin + header)
                painter.drawText(x + 10, y + 38, f"{title}    {mask.mean():.1%}")
                thumb = cv2.resize(paper(mask), (w, h), interpolation=cv2.INTER_AREA)
                painter.drawPixmap(x, y + header, pixmap(thumb))
        finally:
            painter.end()
        image = sheet.toImage().convertToFormat(QImage.Format.Format_RGB888)
        rgb = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
        self.canvas.display(rgb[:, :image.width()*3].reshape(image.height(), image.width(), 3).copy())

    def try_large(self):
        opt = self.precision_options()
        try:
            size = target_size(self.work.rgb.shape, self.report["width_mm"], opt["mode"], opt["custom"])
            if size[0]*size[1] > 40_000_000:
                raise ValueError("试算上限 4000 万像素，请降低倍率。放大刻稿仍可按更高分辨率导出。")
            if size[0] <= self.work.rgb.shape[1]:
                raise ValueError("请先选择大于当前原图的放大尺寸。")
        except ValueError as exc:
            QMessageBox.warning(self, "原图试算", str(exc))
            return
        self.generate(self.work.rgb, self.filename+" · 放大试算", trial=size)

    def restore_native(self):
        self.generate(*self.native)

    def precision_options(self):
        return dict(mode=self.enlarge.currentData(), custom=self.custom_px.value(),
                    vectors=self.vector_output.isChecked(), tolerance=self.tolerance.value(),
                    color=self.color_copy.isChecked() and self.work.lines is not None)

    def precision_info(self):
        if not self.work:
            return
        opt = self.precision_options()
        self.custom_px.setVisible(opt["mode"] == -1)
        self.color_copy.setEnabled(bool(opt["mode"]) and self.work.lines is not None)
        self.retry_large.setEnabled(bool(opt["mode"]) and self.native is None
                                    and self.guide is None and self.work.lines is not None)
        self.undo_large.setEnabled(self.native is not None)
        h, w = self.work.rgb.shape[:2]
        mm = self.report["width_mm"]
        dpi = w*25.4/mm
        self.quality_info.setText(f"原图 {w} × {h} px · {dpi:.1f} DPI\n"
                                  f"图宽 {mm:g} mm · 600 DPI 需宽 {round(mm*600/25.4)} px")
        try:
            size = target_size((h,w), mm, opt["mode"], opt["custom"])
            target = (f"选定稿 {size[0]} × {size[1]} px\n{size[0]*25.4/mm:.1f} DPI · PNG + TIFF"
                      if opt["mode"] else "仅矢量" if opt["vectors"] else "未启用增强导出")
            self.target_info.setText(f"{target}\n曲线偏差上限 {opt['tolerance']*mm/w:.4f} mm")
        except ValueError as exc:
            self.target_info.setText(str(exc))

    def precision_preview(self):
        mask = self.work.masks[self.active]
        rgb = self.work.rgb if self.work.lines is not None else None
        pos = self.canvas.mapToScene(self.canvas.viewport().rect().center())
        centre = (pos.x(), pos.y()) if self.last_view != 5 else (mask.shape[1]/2, mask.shape[0]/2)
        tolerance = self.tolerance.value()

        def show(result):
            pixels, stats = result
            dialog = QDialog(self)
            dialog.setWindowTitle("KoiCut · 几何复核")
            layout = QVBoxLayout(dialog)
            label(layout, "左：原像素台阶　　　　　　　　右：矢量轮廓（8× 局部）", "header")
            image = QLabel()
            image.setPixmap(pixmap(pixels))
            layout.addWidget(image)
            label(layout, f"留纸 {stats['pieces']} 块 · 孔 {stats['holes']} 个 · 曲线 {stats['curves']} 段\n"
                          f"最大偏差 {stats['max_deviation_px']:.3f} 源像素 · 原尺寸回测 0 像素差异")
            if stats.get("fallback_pixels"):
                label(layout, "平滑回测不一致，已回退为像素轮廓。")
            dialog.exec()

        self.run("正在拟合轮廓并复检…", lambda: preview(mask, rgb, tolerance, centre), show)

    def export(self):
        opt = self.precision_options()
        if opt["mode"] or opt["vectors"]:
            try:
                target_size(self.work.rgb.shape, self.report["width_mm"], opt["mode"], opt["custom"])
            except ValueError as exc:
                QMessageBox.warning(self, "请调整增强尺寸", str(exc))
                return
        else:
            opt = None
        directory = QFileDialog.getExistingDirectory(self, "选择输出位置（将新建独立文件夹）",
                                                      self.settings.value("out_dir", ""))
        if directory:
            self.settings.setValue("out_dir", directory)
            dpi = self.resolution.currentData()
            record = dict(self.report, colors=self.paper_colors(), print_dpi=dpi)
            self.run("正在导出并复核增强稿…" if opt else "正在导出原分辨率 PNG…",
                     lambda: export_bundle(directory, self.work.lines, self.work.masks,
                                           self.active, self.overlay, record, dpi_copy=dpi,
                                           cuts=self.work.cuts, zones=self.work.zones,
                                           restored=self.work.restored, precision=opt,
                                           rgb=self.work.rgb if self.work.lines is not None else None),
                     self.exported)

    def exported(self, path):
        self.status.setText(f"已导出至：{path}")
        warning = path / "注意_打印稿连通性变化.txt"
        if warning.exists():
            QMessageBox.warning(self, "打印副本需复核", warning.read_text(encoding="utf-8"))
        if (path / "增强回退说明.txt").exists():
            QMessageBox.information(self, "增强回退", (path / "增强回退说明.txt").read_text(encoding="utf-8"))
