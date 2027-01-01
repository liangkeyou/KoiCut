"""Offline single-document studio. A worker serializes full-resolution processing."""
import json
from math import floor
from pathlib import Path
from tempfile import mkdtemp
import cv2
import numpy as np
from PIL import Image

from PySide6.QtCore import Qt, QThread, Signal, QSize, QSettings, QEvent, QSignalBlocker, QRectF
from PySide6.QtGui import QImage, QPixmap, QIcon, QPainter, QColor, QShortcut, QTransform, QPen
from PySide6.QtWidgets import (
    QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QPushButton, QComboBox, QCheckBox, QDoubleSpinBox, QSpinBox, QFileDialog,
    QGraphicsScene, QGraphicsView, QMessageBox, QScrollArea, QButtonGroup,
    QTabWidget, QColorDialog, QGridLayout, QInputDialog, QDialog,
    QApplication, QProgressBar, QLineEdit, QAbstractSpinBox,
)

from .converters import ART_MODES, DEFAULT_CONVERTER, PHOTO_CATEGORIES, TECHNIQUES, get_converter
from .pipeline import prepare
from .lighting import complex_lighting
from .render import paper, zone_preview
from .precision import SHEETS, enlarge_rgb, fitted_width, preview, target_size
from .sample import sample
from .storage import export_bundle, load_rgb
from . import __version__, regions
from .compare import CompareDialog, TechniqueDialog
from .trials import trial_inputs, prepare_trial, compare_techniques, scaled_regions, TrialReview
from .progress import Cancelled, checkpoint, reporting
from .revisions import History, source_name


STYLE = """
QWidget {font: 10pt 'Microsoft YaHei UI'; color:#263936; background:#faf9f5}
QLabel#title {font: bold 19pt 'Microsoft YaHei UI'; color:#952e26}
QLabel#header {font-weight:bold;color:#285851;padding-top:6px}
QLabel#muted {color:#596c69;font-size:9pt}
QLabel#lightHint {color:#764212;background:#fff1d9;border-left:3px solid #bb701d;
                  border-radius:4px;padding:6px 10px}
QPushButton,QComboBox,QSpinBox,QDoubleSpinBox {
    background:#ffffff; border:1px solid #d7dcd6;border-radius:5px;padding:7px 10px}
QPushButton:hover {background:#f2ede4;border-color:#afbaa9}
QPushButton:checked {background:#e2eee8;border-color:#2a6859;color:#205246}
QPushButton#source {padding:7px 4px}
QPushButton#source:checked {background:#20564d;border-color:#20564d;color:white;font-weight:bold}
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
_CURRENT_FOCUS = object()
_SCAN_LABEL = "PS 铅笔线稿"
_FACE_HINT = "未定位到脸部，请按住 Shift 点击脸部中心。"
_LIGHT_HINT = "这张图光影复杂，转成双色剪纸后可能丢失明暗层次，效果可能不理想。"
_SCENES = {"portrait": "人像", "people": "人物", "nature": "自然", "architecture": "建筑", "sky": "天空"}


def pixmap(array):
    fmt = QImage.Format.Format_Grayscale8 if array.ndim == 2 else QImage.Format.Format_RGB888
    h, w = array.shape[:2]
    return QPixmap.fromImage(QImage(array.data, w, h, array.strides[0], fmt))


class Canvas(QGraphicsView):
    pinpoint = Signal(float, float)
    selected = Signal(object)

    def enable_selection(self, enabled):
        self.selecting = enabled
        self.anchor = self.box = None
        self.setDragMode(self.DragMode.NoDrag if enabled else self.DragMode.ScrollHandDrag)
        if enabled:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        self.viewport().update()

    def _pixel(self, event):
        pos = self.mapToScene(event.position().toPoint())
        h, w = self.pixels.shape[:2]
        return (min(max(floor(pos.x()), 0), w-1),
                min(max(floor(pos.y()), 0), h-1))

    def _stretch_box(self, event):
        a, b = self.anchor
        x, y = self._pixel(event)
        self.box = min(a, x), min(b, y), max(a, x)+1, max(b, y)+1
        self.viewport().update()

    def mousePressEvent(self, event):
        if self.selecting and event.button() == Qt.MouseButton.LeftButton:
            if self.sceneRect().contains(self.mapToScene(event.position().toPoint())):
                self.anchor = self._pixel(event)
                self._stretch_box(event)
            return
        if (event.button() == Qt.MouseButton.LeftButton and
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            pos = self.mapToScene(event.position().toPoint())
            if self.sceneRect().contains(pos):
                self.pinpoint.emit(pos.x()/self.sceneRect().width(), pos.y()/self.sceneRect().height())
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.anchor is not None:
            self._stretch_box(event)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.anchor is not None and event.button() == Qt.MouseButton.LeftButton:
            self._stretch_box(event)
            self.anchor = None
            self.selected.emit(self.box)
            return
        super().mouseReleaseEvent(event)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = self.scene().addPixmap(QPixmap())
        self.pixels = None
        self.target = None
        self.selecting = False
        self.anchor = self.box = None
        self.preview_size = None
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.fitted = True

    def display(self, pixels):
        self.target = None
        self.viewport().update()
        self.pixels = pixels
        self.preview_size = None
        h, w = pixels.shape[:2]
        self.setSceneRect(0, 0, w, h)
        if self.fitted:
            self.fit()
        else:
            self.refresh()

    def mark(self, x, y, *other):
        self.target = (x, y, *other)
        self.viewport().update()

    def drawForeground(self, painter, rect):
        if self.box is not None:
            # Only a viewport overlay. Never add selection marks to the source or masks.
            x, y, right, bottom = self.box
            painter.save()
            for color, width in (("#142b27", 4), ("#61ffcf", 2)):
                pen = QPen(QColor(color), width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawRect(QRectF(x, y, right-x, bottom-y))
            painter.restore()
        if self.target is None:
            return
        x, y, *other = self.target
        pos = self.mapFromScene(x+.5, y+.5)
        radius = 13
        if other:
            end = self.mapFromScene(other[0]+.5, other[1]+.5)
            radius = max(radius, (end-pos).manhattanLength()//2 + 10)
            pos = (pos+end)/2
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for color, width in (("#201f29", 5), ("#ffe248", 2)):
            painter.setPen(QPen(QColor(color), width))
            painter.drawEllipse(pos, radius, radius)
        painter.restore()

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
    stage = Signal(int, str)

    def __init__(self, function):
        super().__init__()
        self.function = function
        self.error = None
        self.cancel_requested = False

    def run(self):
        self.cancelled = False
        try:
            with reporting(self.update):
                checkpoint()
                self.result = self.function()
        except Cancelled:
            self.cancelled = True
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__

    def update(self, percent, message):
        if self.cancel_requested:
            raise Cancelled()
        if percent is not None:
            self.stage.emit(percent, message)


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
        self.converter = DEFAULT_CONVERTER
        self._source_modes = {}
        self._source_points = {}
        self.trial_review = None
        self.native = None
        self.history = History()
        self.peek = None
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
        button(top, "几何与连接", self.geometry_tools).setToolTip("测量、难度统计与候选连接路径")
        button(top, "成品展示", self.showcase)
        button(top, "打开原图", lambda: self.open_image(False)).setToolTip("Ctrl+O · 大图可用 Ctrl+Shift+O 先看快速预览")
        button(top, "检测 PS 成稿", lambda: self.open_image(True))
        self.save = button(top, "导出至文件夹", self.export, "export")
        body = QHBoxLayout()
        body.setSpacing(18)
        root.addLayout(body, 1)
        stage = QVBoxLayout()
        stage.setSpacing(10)
        body.addLayout(stage, 1)
        bar = QHBoxLayout()
        bar.setSpacing(6)
        stage.addLayout(bar)
        self.view_buttons = QButtonGroup(self)
        for i, text in enumerate(("原图", "线稿", "阳刻", "纸色", "结构", "六稿总览")):
            b = button(bar, text, lambda i=i: self.view(i))
            b.setCheckable(True)
            self.view_buttons.addButton(b, i)
        bar.addStretch()
        button(bar, "同步对照", self.registered, "action").setToolTip("左右、滑动、半透明叠加 · Ctrl+D")
        button(bar, "1:1", self.actual_pixels).setToolTip("一个源像素对应一个屏幕物理像素 · Ctrl+1")
        button(bar, "适应画布", lambda: self.canvas.fit())
        self.light_hint = label(stage, _LIGHT_HINT + "可用「同步对照」检查亮部和暗部。", "lightHint")
        self.light_hint.hide()
        self.canvas = Canvas()
        self.canvas.pinpoint.connect(self.pinpoint)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        stage.addWidget(self.canvas, 1)
        self.options = QGridLayout()
        self.options.setSpacing(10)
        stage.addLayout(self.options)
        self.choices = QButtonGroup(self)
        tabs = self.tabs = QTabWidget()
        tabs.setFixedWidth(315)
        body.addWidget(tabs)

        def tab(title, footer=None):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            controls = QWidget()
            scroll.setWidget(controls)
            if footer is None:
                tabs.addTab(scroll, title)
            else:
                page = QWidget()
                layout = QVBoxLayout(page)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.addWidget(scroll, 1)
                layout.addWidget(footer)
                tabs.addTab(page, title)
            return QVBoxLayout(controls)

        self.creation_actions = QWidget()
        side = tab("创作", self.creation_actions)
        inspect_side = tab("结构")
        output = tab("输出")
        precision = tab("增强")
        history = tab("历史")
        tabs.tabBar().setStyleSheet("QTabBar::tab {padding:8px 8px;}")
        tabs.tabBar().setExpanding(True)
        side.setSpacing(11)
        self.name = label(side, self.filename, "header")
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        source_bar = QHBoxLayout()
        source_bar.setSpacing(5)
        side.addLayout(source_bar)
        label(source_bar, "来源", "header").setWordWrap(False)
        self.source_group = QButtonGroup(self)
        self.source_buttons = {}
        sources = QVBoxLayout()
        source_bar.addLayout(sources, 1)
        for group in ((DEFAULT_CONVERTER, "auto", "mixed"),
                      ("portrait", "people"), ("nature", "architecture")):
            row = QHBoxLayout()
            row.setSpacing(5)
            sources.addLayout(row)
            for key in group:
                title = PHOTO_CATEGORIES.get(key, "插画")
                choice = button(row, title, lambda k=key: self.set_converter(k), "source")
                row.setStretch(row.count()-1, len(title)+2)
                choice.setCheckable(True)
                self.source_group.addButton(choice)
                self.source_buttons[key] = choice
                choice.setChecked(key == self.converter)
        self.source_buttons["auto"].setToolTip("原尺寸生成时识别照片内容，自动采用推荐的单项或混合算法。")
        self.source_buttons["mixed"].setToolTip("同一张照片中的人物、自然和建筑分别处理，再合成六套刻稿。")
        self.source_buttons["portrait"].setToolTip(
            "适合单人近照，淡化主角两侧的其他人脸。照片仅在本机处理。")
        self.source_buttons["people"].setToolTip(
            "适合全身照、双人照和合影。分别调整每张脸，保留动作与服装轮廓。")
        self.source_buttons["nature"].setToolTip(
            "适合山水、林地、海岸等实景。保留长轮廓，简化树叶、碎石和水纹。")
        self.source_buttons["architecture"].setToolTip(
            "适合古建筑、楼群、街巷和室内。优先保留建筑直线、屋檐和门窗轮廓。")
        self.art_mode = QComboBox()
        self.art_mode.setAccessibleName("插画处理方式")
        for key, title in ART_MODES.items():
            self.art_mode.addItem("插画 · " + title if key not in ("mixed", "legacy", "beta1") else title, key)
        saved = self.settings.value("art_mode", "mixed")
        self.art_mode.setCurrentIndex(max(0, self.art_mode.findData(saved)))
        self.art_mode.setToolTip(
            "智能分区同时处理人物和环境。选择 beta.1 可按上一版重新生成。\n"
            "纸片连接需开启修补、追线跨度大于零、标准或强力净化、线宽增减为 0。\n"
            "扫描、外接线稿使用原版流程。")
        side.addWidget(self.art_mode)
        self.scene_info = label(side, "")
        self.init_region_tools(side)
        button(side, "先预览大图再打开…", self.preview_file).setToolTip("Ctrl+Shift+O · 缩略试算后决定是否原尺寸生成")
        self.denoise = QComboBox()
        self.denoise.addItems(["关闭净化", "轻度 · 保留细节", "标准 · 去碎点和针孔", "强力 · 过滤密集纹理"])
        self.denoise.setCurrentIndex(self.settings.value("denoise", 2, int))
        self.denoise.setToolTip("强力降噪会清理密集碎点，也可能损失瞳孔高光和短笔迹。")
        side.addWidget(self.denoise)
        self.create_box = QWidget()
        side.addWidget(self.create_box)
        creation = QVBoxLayout(self.create_box)
        creation.setContentsMargins(0,0,0,0)
        label(creation, "01   线稿与留黑", "header")
        self.polarity = QComboBox()
        for title, key in (("自动判断 · 明暗与密纹", "auto"),
                           ("阴阳混刻 · 主体优先", "hybrid"),
                           ("阳刻 · 留黑线", "positive"), ("阴刻 · 刻白线", "negative")):
            self.polarity.addItem(title, key)
        self.polarity.setCurrentIndex(max(0, self.polarity.findData(self.settings.value("polarity", "auto"))))
        creation.addWidget(self.polarity)
        self.compare_modes = button(creation, "并排试算 · 阳刻 / 阴刻 / 混刻", self.try_techniques)
        self.compare_modes.setToolTip("试算三种刻法，同步放大、切稿，选定后按原尺寸生成。")
        self.review_button = button(creation, "对照试算与原尺寸", self.review_trial)
        self.review_button.hide()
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
        self.reset_focus = button(mix, "恢复自动主体", lambda: self.pinpoint(None, None))
        zones = button(mix, "查看分区 · 橙阳刻 / 蓝阴刻", lambda: self.view(8))
        zones.setCheckable(True)
        zones.setEnabled(False)
        self.view_buttons.addButton(zones, 8)
        self.polarity.currentIndexChanged.connect(self.update_mix_box)
        self.mode = QComboBox()
        for text, key in [("均衡提线", "balanced"), ("精细提线", "fine"),
                          ("简化降噪", "clean"), (_SCAN_LABEL, "scan")]:
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.settings.value("mode", "balanced"))))
        creation.addWidget(self.mode)
        self.guide_button = button(creation, "附加同尺寸 PS 线稿", self.toggle_guide)
        self.art_mode.currentIndexChanged.connect(self.update_mix_box)
        self.mode.currentIndexChanged.connect(self.update_mix_box)
        self.update_mix_box()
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
        self.smart = QComboBox()
        self.smart.addItems(["关闭", "轻度", "标准", "强"])
        self.smart.setCurrentIndex(self.settings.value("smart_width", 0, int))
        self.smart.setToolTip("优先加宽清晰、连续、稀疏的轮廓，保护细密纹样和间隙。不改附加 PS 线稿。")
        form.addRow("智能线宽", self.smart)
        self.detail.setToolTip("调高会提取更多浅笔迹，同时可能保留背景纹理。")
        self.background.setToolTip("数值越高，主体外的低对比纹理越少。Shift + 左键指定中心。")
        self.bias = QSpinBox()
        self.bias.setRange(-30, 30)
        self.bias.setValue(self.settings.value("bias", 0, int))
        self.bias.setToolTip("仅影响「自定义」方案。正值倾向留更多黑色，负值倾向留更多白色。")
        form.addRow("自定义留黑 ±30", self.bias)
        self.repair = QCheckBox("沿原图笔迹修补断线")
        self.repair.setChecked(self.settings.value("repair", True, bool))
        self.repair.setToolTip("查看追线可复核具体位置。全白的间断处不自动搭桥。")
        creation.addWidget(self.repair)
        self.trace_limit = QSpinBox()
        self.trace_limit.setRange(0, 24)
        self.trace_limit.setPrefix("双向追线跨度  ")
        self.trace_limit.setSuffix(" px")
        self.trace_limit.setSpecialValueText("仅原版短断点修补")
        self.trace_limit.setToolTip("按源图像素限制追线距离。仅沿已有灰度或色差证据补线，导出后请复核。")
        self.trace_limit.setValue(self.settings.value("trace_limit", 10, int))
        self.trace_limit.setEnabled(self.repair.isChecked())
        self.repair.toggled.connect(self.trace_limit.setEnabled)
        creation.addWidget(self.trace_limit)
        actions = QHBoxLayout(self.creation_actions)
        actions.setContentsMargins(9, 2, 9, 0)
        button(actions, "快速预览", self.quick_preview).setToolTip("最长边 1200 px，仅供选参，不替换当前成稿")
        self.generate_button = button(actions, "原尺寸生成", self.generate, "action")
        self.generate_button.setToolTip("重新生成六套方案 · Ctrl+R")
        self.memory = label(creation, "")
        self.weight_button = button(creation, "查看智能线宽", lambda: self.view(10))
        self.weight_button.setCheckable(True)
        self.view_buttons.addButton(self.weight_button, 10)
        self.trace_button = button(creation, "查看追线位置", lambda: self.view(9))
        self.trace_button.setCheckable(True)
        self.trace_button.setEnabled(False)
        self.view_buttons.addButton(self.trace_button, 9)
        self.trace_next = button(creation, "定位下一处追线", self.next_trace)
        self.trace_next.setEnabled(False)
        self.deferred_next = button(creation, "复核已跳过的白线", self.next_deferred)
        self.deferred_next.setToolTip("在任一方案中可能切断或抹掉整片留纸的白线，已整段跳过。蓝色仅作提示。")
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
        self.limit.setToolTip("手动输入要检查的宽度，单位毫米。只在主体上标出偏窄中心线。")
        dims.addRow("整图宽 mm", self.width_mm)
        dims.addRow("窄线参考 mm", self.limit)
        label(side, "宽度含留白。参考值由你指定，仅作几何提示，不代表纸张极限。")
        button(side, "更新结构检测", lambda: self.check(self.active, 4))
        self.stats = label(side, "", "header")
        self.locate = button(side, "定位下一片", self.next_island)
        self.breaks = button(side, "检查疑似断口", self.next_break)
        self.breaks.setToolTip("分区轮流定位不同留纸块间的角点接触与相向端头。也可能是有意留白。")
        self.break_jump = QSpinBox()
        self.break_jump.setPrefix("跳至第 ")
        self.break_jump.setSuffix(" 处")
        self.break_jump.setKeyboardTracking(False)
        self.break_jump.valueChanged.connect(self.jump_break)
        side.addWidget(self.break_jump)
        label(side, "红色  ·  主体外的独立纸片\n橙色  ·  主体上偏窄的中心线\n灰色  ·  最大连通部分")
        button(side, "线宽测量 / 连接建议 / 难度", self.geometry_tools, "action")
        side.addStretch()
        label(output, "03   纸色模拟", "header")
        self.swatches = [button(output, "", lambda i=i: self.choose_color(i)) for i in range(2)]
        self.refresh_colors()
        button(output, "纸纹投影与成品展示", self.showcase, "action")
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
        self.curves = QCheckBox("长曲线拟合 · 保护尖角")
        self.curves.setToolTip("约束轮廓误差并重新检查连通与孔洞；偏差为零时保留源像素台阶。")
        precision.addWidget(self.curves)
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
        self.tolerance.setToolTip("单位为源图像素；数值越小，越贴近像素边界。不会改变原尺寸图层。")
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
        label(history, "05   本图历史", "header")
        label(history, "重新生成前自动保存当前选定稿。最多保留 12 份，优先保留星标。切换原图、附加线稿或关闭窗口后清空。")
        button(history, "☆ 收藏当前选定稿", self.favorite, "action")
        self.recent = QComboBox()
        self.recent.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.recent.setMinimumContentsLength(15)
        history.addWidget(self.recent)
        self.revision_info = label(history, "")
        self.recent.currentIndexChanged.connect(self.history_info)
        button(history, "与当前方案同步对照", self.compare_history)
        button(history, "恢复参数并重新生成", self.restore_history)
        button(history, "永久另存历史稿与参数…", self.save_revision)
        button(history, "切换星标", self.toggle_star)
        button(history, "删除所选历史", self.remove_history)
        label(history, "快捷键", "header")
        label(history, "Ctrl+O 打开  ·  Ctrl+E 导出\nCtrl+Shift+O 大图预览\nCtrl+R 原尺寸生成  ·  Ctrl+D 同步对照\nCtrl+0 适应  ·  Ctrl+1 原始像素\n空格按住看原图  ·  ← → 切换\nN 下一片  ·  Tab 收起面板  ·  F11 全屏")
        history.addStretch()
        for control in (self.enlarge.currentIndexChanged, self.custom_px.valueChanged,
                        self.tolerance.valueChanged, self.vector_output.toggled):
            control.connect(self.precision_info)
        QShortcut("F11", self, activated=lambda: self.showNormal() if self.isFullScreen() else self.showFullScreen())
        for key, action in (("Ctrl+O", lambda: self.open_image(False)),
                            ("Ctrl+Shift+O", self.preview_file),
                            ("Ctrl+E", self.save.click), ("Ctrl+R", self.regenerate),
                            ("Ctrl+D", self.registered), ("Ctrl+0", self.canvas.fit),
                            ("Ctrl+1", self.actual_pixels), ("N", self.locate.click)):
            QShortcut(key, self.panel, activated=action).setAutoRepeat(False)
        QApplication.instance().installEventFilter(self)
        self.statusBar().setStyleSheet("QStatusBar {border:0}")
        self.progress = QProgressBar()
        self.progress.setFormat("%p%")
        self.cancel = QPushButton("取消处理")
        self.cancel.clicked.connect(self.interrupt)
        self.statusBar().addWidget(self.progress, 1)
        self.statusBar().addPermanentWidget(self.cancel)
        self.statusBar().hide()
        self.status = label(root, "正在准备本地示例…")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        for spin in (self.limit, self.width_mm):
            spin.valueChanged.connect(self.dirty)
        for widget in (self.detail, self.bias, self.stroke):
            widget.valueChanged.connect(self.dirty)
        self.mode.currentIndexChanged.connect(self.dirty)
        self.art_mode.currentIndexChanged.connect(self.dirty)
        self.polarity.currentIndexChanged.connect(self.dirty)
        self.background.valueChanged.connect(self.dirty)
        self.repair.toggled.connect(self.dirty)
        self.trace_limit.valueChanged.connect(self.dirty)
        self.threshold.valueChanged.connect(self.dirty)
        self.denoise.currentIndexChanged.connect(self.dirty)
        self.smart.currentIndexChanged.connect(self.dirty)
        self.generate(sample(), self.filename)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Type.WindowDeactivate and obj is self and self.peek is not None:
            self.end_peek()
        if (kind not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) or self.job or
                self.work is None or not isinstance(obj, QWidget) or obj.window() is not self):
            return False
        key = event.key()
        if kind == QEvent.Type.KeyRelease:
            if key == Qt.Key.Key_Space and self.peek is not None:
                if not event.isAutoRepeat():
                    self.end_peek()
                return True
            return False
        if event.modifiers() or isinstance(obj, (QLineEdit, QAbstractSpinBox)):
            return False
        if key == Qt.Key.Key_Escape and self.canvas.selecting:
            self.region_select.setChecked(False)
            return True
        if key == Qt.Key.Key_Tab:
            self.tabs.setVisible(self.tabs.isHidden())
            self.canvas.setFocus()
            return True
        if key == Qt.Key.Key_Space and self.last_view not in (0, 5):
            if self.peek is None:
                self.peek = self.canvas.pixels, self.canvas.target
                self.canvas.display(self.work.rgb)
            return True
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not isinstance(obj, QComboBox):
            keys = list(self.work.masks)
            i = keys.index(self.active) + (1 if key == Qt.Key.Key_Right else -1)
            self.check(keys[i % len(keys)], 2)
            return True
        return False

    def end_peek(self):
        if self.peek is not None:
            pixels, target = self.peek
            self.canvas.display(pixels)
            if target is not None:
                self.canvas.mark(*target)
            self.peek = None

    def actual_pixels(self):
        c = self.canvas
        pos = c.mapToScene(c.viewport().rect().center())
        c.fitted = False
        scale = 1/c.devicePixelRatioF()
        c.setTransform(QTransform.fromScale(scale, scale))
        c.refresh()
        c.centerOn(pos)

    def regenerate(self):
        self.generate(inspect=self.work.lines is None)

    def registered(self, reference=None):
        dialog = CompareDialog(self, self.work.rgb, self.work.masks, self.active, reference=reference)
        if not self.canvas.fitted and self.last_view != 5:
            dialog.view.centre = self.canvas.mapToScene(self.canvas.viewport().rect().center())
            dialog.view.zoom(self.canvas.transform().m11())
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.check(dialog.choice.currentText(), 2)
        dialog.deleteLater()

    def geometry_tools(self):
        from .geometry_ui import GeometryDialog
        self.tool_dialog(GeometryDialog, self.work.rgb, self.work.masks[self.active])

    def showcase(self):
        from .showcase import Showcase
        self.tool_dialog(Showcase, self.work.masks[self.active], self.paper_colors())

    def tool_dialog(self, dialog_type, *args):
        if not self.save.isEnabled():
            self.status.setText("请先应用参数或更新结构检测，再打开工具。")
            return
        dialog = dialog_type(self, *args, self.report["width_mm"])
        dialog.exec()
        dialog.deleteLater()

    def refresh_history(self):
        self.recent.clear()
        self.recent.addItems([entry.title() for entry in self.history.entries])
        self.history_info()

    def selected_revision(self):
        index = self.recent.currentIndex()
        if 0 <= index < len(self.history.entries):
            return self.history.entries[index]

    def history_info(self):
        entry = self.selected_revision()
        self.revision_info.setText(entry.summary() if entry else "暂无历史。")

    def favorite(self):
        if not self.save.isEnabled():
            self.status.setText("请先应用参数，再收藏当前选定稿。")
            return
        if not self.history.save(self.work, self.active, True):
            self.status.setText("星标已满，请先取消星标或删除历史。")
        else:
            self.status.setText("已收藏当前生成结果 · 仅本图会话有效")
        self.refresh_history()

    def toggle_star(self):
        entry = self.selected_revision()
        if entry:
            entry.favorite = not entry.favorite
            self.recent.setItemText(self.recent.currentIndex(), entry.title())

    def remove_history(self):
        entry = self.selected_revision()
        if entry:
            self.history.entries.remove(entry)
            self.refresh_history()

    def compare_history(self):
        entry = self.selected_revision()
        if entry:
            self.registered((entry.image(), entry.title()))

    def save_revision(self):
        entry = self.selected_revision()
        if not entry:
            return
        folder = QFileDialog.getExistingDirectory(self, "另存历史稿（新建收藏目录）")
        if not folder:
            return
        width = self.report["width_mm"]
        dpi = entry.shape[1]*25.4/width

        def save():
            target = Path(mkdtemp(prefix="KoiCut_收藏_", dir=folder))
            Image.fromarray(entry.image()).convert("1").save(
                target/f"{entry.key}.png", dpi=(dpi, dpi))
            data = dict(entry.params, selected=entry.key, width_mm=width,
                        resolution_px=list(entry.shape[::-1]))
            (target/"参数.json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
            return target

        self.run("正在保存历史稿…", save, self.exported, cancellable=False)

    def restore_history(self):
        entry = self.selected_revision()
        if not entry:
            return
        params = entry.params
        inspect = params["mode"] == "inspect"
        if inspect:
            self.threshold.setValue(params["threshold"])
            self.denoise.setCurrentIndex(params["denoise"])
        elif not self.set_parameters(params):
            return
        self.generate(inspect=inspect, selected=entry.key, focus=params.get("point"),
                      edits=params.get("regions", []))

    def preview_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择要快速预览的原图", "", FILTER)
        if path:
            self.quick_preview(path)

    def quick_preview(self, path=None):
        guide = None if path else self.guide
        edits = [] if path else self.edits()
        options = self.parameters(guide=guide)
        options["point"] = None if path else self.point
        selected = "均衡" if path else ("自定义" if options["bias"] != self.work.params["bias"] else self.active)

        def process():
            rgb, (w, h), scaled = trial_inputs(path or self.work.rgb, guide, options)
            entries = scaled_regions(edits, (h, w), rgb.shape)
            warn = options["mode"] != "scan" and complex_lighting(rgb)
            return prepare_trial(rgb, scaled, entries), w, h, warn

        def show(result):
            work, w, h, warn = result
            self.status.setText("快速预览结束 · 原尺寸结果未替换")
            dialog = CompareDialog(self, work.rgb, work.masks, selected, preview=True)
            if warn:
                hint = QLabel(_LIGHT_HINT)
                hint.setObjectName("lightHint")
                hint.setWordWrap(True)
                dialog.layout().insertWidget(1, hint)
            dialog.setWindowTitle(f"KoiCut · {source_name(work.params)} · {TECHNIQUES[work.params['technique']]}试算 "
                                  f"{work.rgb.shape[1]} × {work.rgb.shape[0]} px"
                                  f"  /  原图 {w} × {h} · 原尺寸内存粗估 {w*h*48/2**20:.0f}–{w*h*135/2**20:.0f} MiB")
            if dialog.exec() == QDialog.DialogCode.Accepted:
                key = dialog.choice.currentText()
                self.generate(path, Path(path).name if path else None, selected=key,
                              preview=work.masks[key])
            dialog.deleteLater()

        self.run("生成快速预览…", process, show)

    def try_techniques(self):
        guide = self.guide
        edits = self.edits()
        options = dict(self.parameters(guide=guide), point=self.point)
        key = "自定义" if options["bias"] != self.work.params["bias"] else self.active

        def process():
            rgb, _, scaled = trial_inputs(self.work.rgb, guide, options)
            entries = scaled_regions(edits, self.work.rgb.shape, rgb.shape)
            return rgb, compare_techniques(rgb, scaled, entries)

        def show(result):
            rgb, trials = result
            dialog = TechniqueDialog(self, rgb, trials, key)
            dialog.setWindowTitle(f"KoiCut · {source_name(options)} · 三种刻法试算")
            self.status.setText("三种刻法试算完成 · 原尺寸结果未替换")
            if dialog.exec() == QDialog.DialogCode.Accepted:
                mode = dialog.technique
                selected = dialog.choice.currentText()
                self.polarity.setCurrentIndex(self.polarity.findData(mode))
                self.generate(selected=selected, preview=trials[mode][selected])
            dialog.deleteLater()

        self.run("试算三种刻法…", process, show)

    def review_trial(self):
        review = self.trial_review
        if review is None:
            return
        mask = self.work.masks[review.key]
        dialog = CompareDialog(self, self.work.rgb, {review.key: mask}, review.key,
                               reference=(review.reference(mask.shape), "试算稿"),
                               review=review)
        dialog.exec()
        dialog.deleteLater()

    @property
    def point(self):
        # A portrait face and a mixed illustration may use unrelated centres.
        return self._source_points.get(self.converter)

    def init_region_tools(self, side):
        self.region_box = QWidget()
        side.addWidget(self.region_box)
        layout = QVBoxLayout(self.region_box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.region_select = QPushButton("框选重算")
        self.region_select.setCheckable(True)
        self.region_select.toggled.connect(self.toggle_selection)
        row.addWidget(self.region_select, 1)
        self.region_undo = button(row, "撤销上次", lambda: self.generate(edits=self.edits()[:-1]))
        self.region_clear = button(row, "清空", lambda: self.generate(edits=[]))
        self.region_clear.setToolTip("移除所有局部重算，按当前整图参数重新生成。")
        self.region_panel = QWidget()
        layout.addWidget(self.region_panel)
        controls = QVBoxLayout(self.region_panel)
        controls.setContentsMargins(0, 0, 0, 0)
        self.region_info = label(controls, "")
        options = QHBoxLayout()
        controls.addLayout(options)
        self.region_source = QComboBox()
        for key in ("portrait", "people", "nature", "architecture"):
            self.region_source.addItem(PHOTO_CATEGORIES[key], key)
        options.addWidget(self.region_source, 1)
        self.region_detail = QSpinBox()
        self.region_detail.setRange(0, 100)
        self.region_detail.setPrefix("细节  ")
        options.addWidget(self.region_detail)
        self.region_apply = button(controls, "只重算框内 · 六稿同步", self.apply_region, "action")
        self.canvas.selected.connect(self.region_selected)
        self.region_panel.hide()

    def edits(self):
        if self.work and self.converter in PHOTO_CATEGORIES:
            return self.work.params.get("regions", [])
        return []

    def toggle_selection(self, enabled):
        if enabled:
            if self.last_view == 5:
                self.view(2)
            self.region_detail.setValue(self.detail.value())
            self.region_info.setText("在图上拖框，按 Esc 退出。按住空格看原图。")
            self.canvas.setFocus()
        self.region_select.setText("退出框选" if enabled else "框选重算")
        self.region_panel.setVisible(enabled)
        self.region_apply.setEnabled(False)
        self.canvas.enable_selection(enabled)

    def region_selected(self, box):
        x, y, right, bottom = box
        self.region_info.setText(f"左上 ({x}, {y})  ·  {right-x} × {bottom-y} px")
        self.region_apply.setEnabled(True)

    def apply_region(self):
        box = self.canvas.box
        if self.save.isEnabled() and box and self.canvas.anchor is None and self.last_view != 5:
            self.generate(edit=(box, self.region_source.currentData(), self.region_detail.value()))

    def update_scene_info(self, active, info):
        photo = self.converter in PHOTO_CATEGORIES
        editing = active and photo
        self.region_box.setVisible(editing)
        if not editing:
            self.region_select.setChecked(False)
        entries = self.edits()
        self.region_undo.setVisible(bool(entries))
        self.region_clear.setVisible(bool(entries))
        summary = []
        if active and info.get("recommended"):
            suggested = PHOTO_CATEGORIES[info["recommended"]]
            applied = PHOTO_CATEGORIES[info["applied"]]
            summary.append(f"推荐并采用 {applied}" if suggested == applied else
                           f"推荐 {suggested}  ·  已用 {applied}")
            shares = info.get("shares", {})
            parts = [f"{name}\u00a0{shares[k]:.0%}" for k, name in _SCENES.items() if shares.get(k, 0) >= .005]
            if parts:
                summary.append("分区估计  " + "   ".join(parts[:3]))
                if len(parts) > 3:
                    summary.append("   ".join(parts[3:]))
        elif not active and self.converter == "auto":
            summary.append("生成时会识别照片内容，并采用推荐算法。")
        elif not active and self.converter == "mixed":
            summary.append("分区处理人物、自然和建筑，合成一张刻稿。")
        if entries:
            last = entries[-1]
            summary.append(f"局部 {len(entries)} 次  ·  上次 {PHOTO_CATEGORIES[last['converter']]}  ·  细节 {last['detail']}")
        self.scene_info.setToolTip("\n".join(
            f"{i}　{PHOTO_CATEGORIES[e['converter']]} · 细节 {e['detail']} · {e['box']}"
            for i, e in enumerate(entries, 1)))
        self.scene_info.setVisible(bool(summary) and self.work is not None and self.work.lines is not None)
        self.scene_info.setText("\n".join(summary))

    def set_converter(self, key):
        try:
            get_converter(key)
            if key not in self.source_buttons:
                raise ValueError("此来源尚未开放。")
            if key in PHOTO_CATEGORIES and self.guide is not None:
                raise ValueError("照片不支持外部线稿。请先移除已附加的 PS 线稿。")
        except ValueError as exc:
            self.source_buttons.get(self.converter, self.source_buttons[DEFAULT_CONVERTER]).setChecked(True)
            self.status.setText(str(exc))
            return False
        self.source_buttons[key].setChecked(True)
        if key == self.converter:
            return True
        old_mode = self.mode.currentData()
        self._source_modes[self.converter] = old_mode
        self.converter = key
        photo = key in PHOTO_CATEGORIES
        self.generate_button.setText("识别并生成" if key == "auto" else "原尺寸生成")
        # Keep the user's scan mode for illustration, but never submit it as a photo.
        with QSignalBlocker(self.mode):
            scan = self.mode.findData("scan")
            if photo and scan >= 0:
                self.mode.removeItem(scan)
            elif not photo and scan < 0:
                self.mode.addItem(_SCAN_LABEL, "scan")
            target = self._source_modes.get(key, old_mode)
            if photo and target == "scan":
                target = "balanced"
            self.mode.setCurrentIndex(max(0, self.mode.findData(target)))
        self.guide_button.setDisabled(photo)
        self.guide_button.setText(f"{PHOTO_CATEGORIES[key]}不支持 PS 线稿" if photo else "附加同尺寸 PS 线稿")
        caption = "人像" if key == "portrait" else PHOTO_CATEGORIES.get(key, "明暗与密纹")
        self.polarity.setItemText(self.polarity.findData("auto"),
                                  "自动判断刻法" if key == "auto" else "自动判断 · " + caption)
        self.trace_limit.setSpecialValueText("关闭照片追线" if photo else "仅原版短断点修补")
        self.background.setToolTip(
            {"auto": "根据照片自动选用推荐算法。调高可简化背景纹理。",
             "mixed": "调高可减少复杂背景中的纹理，调低能保留更多环境细节。",
             "portrait": "写实人像 · 减少主体外背景与衣料纹理。设为 0 可保留环境。",
             "nature": "自然风景 · 数值越大，树叶、碎石与水纹越简洁。降低数值可保留更多纹理。",
             "architecture": "建筑与城市 · 调高可减少墙面和路面的碎纹。窗格或瓦片太淡时可调低。",
             "people": "全身与多人 · 减少人群周围的背景。手脚或道具缺失时请降低数值，设为 0 可保留环境。"}
            .get(key, "数值越高，主体外的低对比纹理越少。Shift + 左键指定中心。"))
        self.update_mix_box()
        if self.work and self.work.lines is not None:
            self.dirty()
            self.status.setText(f"已切换至{self.source_buttons[key].text()}，请先试算或按 Ctrl+R 重新生成。")
        return True

    def update_mix_box(self):
        photo = self.converter in PHOTO_CATEGORIES
        mode = self.polarity.currentData()
        active = bool(self.work and self.work.params.get("converter") == self.converter)
        zones = active and self.work.zones is not None and self.work.params["polarity"] == mode
        illustration = self.converter == DEFAULT_CONVERTER
        guided = self.mode.currentData() == "scan" or self.guide is not None
        self.art_mode.setVisible(illustration and (not self.work or self.work.lines is not None))
        self.art_mode.setEnabled(not guided)
        spatial = illustration and not guided and self.art_mode.currentData() in (
            "mixed", "figure", "background", "beta1")
        self.mix_box.setVisible(photo or mode == "hybrid" or zones or spatial)
        self.background.setVisible(not (spatial and self.art_mode.currentData() == "figure"
                                        and not (zones or mode == "hybrid")))
        self.view_buttons.button(8).setVisible(zones)
        self.view_buttons.button(8).setEnabled(zones)
        self.review_button.setVisible(active and self.trial_review is not None)
        self.technique.setVisible(active)
        self.reset_focus.setText("恢复自动定位" if photo else "恢复自动主体")
        info = self.work.params.get("converter_info", {}) if active else {}
        self.update_scene_info(active, info)
        if illustration and self.work and self.work.lines is not None:
            art = self.art_mode.currentData()
            message = ""
            if guided:
                message = "扫描稿和附加线稿保留原始笔迹。"
            elif active and art == self.work.params.get("art_mode") and info.get("art_note"):
                message = info["art_note"]
            elif art == "structure":
                message = "仅修复纸片连接，沿用原版提线和填色。"
            elif active and art == self.work.params.get("art_mode") and "art_faces" in info:
                count = info["art_faces"]
                message = (f"检测到 {count} 处候选脸部，已加强附近笔触。" if count else
                           "未定位到脸部，可用 Shift + 左键指定重点。")
            self.scene_info.setText(message)
            self.scene_info.setVisible(bool(message))
        if self.converter in ("auto", "mixed"):
            hint = "Shift + 左键指定重点。也可框选局部单独重算。"
            if info.get("faces"):
                hint = f"检测到 {info['faces']} 张脸。Shift + 左键指定重点。"
            if self.point is not None:
                hint = f"已指定横 {self.point[0]:.0%}、纵 {self.point[1]:.0%} 处。Shift + 左键改选。"
        elif self.converter in ("nature", "architecture"):
            self.reset_focus.setText("恢复全景处理")
            examples = "屋檐、门窗或栏杆" if self.converter == "architecture" else "山峰、树枝或水岸"
            hint = f"Shift + 左键加强一处细节，如{examples}。"
            if self.point is not None:
                hint = f"已加强横 {self.point[0]:.0%}、纵 {self.point[1]:.0%} 处。Shift + 左键改选。"
        elif self.converter == "people":
            count = info.get("faces")
            hint = "全身与合影" if count is None else (
                f"已定位 {count} 张脸" if count else "未定位到清晰人脸，按轮廓和明暗处理")
            hint += " · Shift + 左键加强局部细节，保留其他人。"
            if self.point is not None:
                hint += f" 已加强横 {self.point[0]:.0%}、纵 {self.point[1]:.0%} 附近。"
        elif photo:
            focus = info.get("focus")
            if focus == "picked":
                hint = "已选择离点击位置最近的脸部。Shift + 左键可改选。"
            elif self.point is not None:
                x, y = self.point
                hint = f"手动中心 · 横 {x:.0%}，纵 {y:.0%}。Shift + 左键可重新指定。"
            elif focus == "fallback":
                hint = _FACE_HINT
            else:
                caption = "已自动定位脸部" if focus == "auto" else "自动定位脸部"
                hint = caption + " · Shift + 左键可指定脸部中心。"
        elif spatial:
            hint = ("Shift + 左键指定需要保留细节的位置。" if self.point is None else
                    f"已指定重点 · 横 {self.point[0]:.0%}、纵 {self.point[1]:.0%}")
            self.reset_focus.setText("恢复自动分区")
        else:
            hint = ("自动主体 · Shift + 左键指定中心" if self.point is None else
                    f"主体中心：横 {self.point[0]:.0%} · 纵 {self.point[1]:.0%}")
        if (photo and active and self.work.params.get("background") and info.get("segmented") is False
                and info.get("applied", self.converter) in ("portrait", "people")):
            hint += " 背景分区不确定，已保留环境。"
        self.focus_label.setText(hint)

    def pinpoint(self, x, y):
        if not self.work or self.work.lines is None or self.mix_box.isHidden():
            return
        if x is not None and self.last_view == 5:
            self.status.setText("请先切换到原图或单幅视图，再按 Shift + 左键指定主体。")
            return
        self.generate(focus=None if x is None else (x, y))

    def dirty(self):
        if self.work:
            self.region_box.setEnabled(False)
            self.region_select.setChecked(False)
            self.preview_button.setEnabled(False)
            self.save.setEnabled(False)
            self.status.setText("参数已改动：图宽和窄线请更新结构检测；提线、偏移或灰度请在创作页应用。")

    def set_size(self, sheet):
        self.width_mm.setValue(fitted_width(self.work.rgb.shape[:2], sheet))
        self.check(self.active, 4)

    def use_preset(self, index):
        params = self.presets.itemData(index)
        self.set_parameters(params)

    def set_parameters(self, params):
        if not params:
            return False
        if not self.set_converter(params.get("converter", DEFAULT_CONVERTER)):
            return False
        self.mode.setCurrentIndex(max(0, self.mode.findData(params["mode"])))
        if self.converter == DEFAULT_CONVERTER:
            art = self.art_mode.findData(params.get("art_mode", "legacy"))
            self.art_mode.setCurrentIndex(art if art >= 0 else self.art_mode.findData("legacy"))
        self.polarity.setCurrentIndex(self.polarity.findData(params.get("polarity", "auto")))
        self.background.setValue(params.get("background", 55))
        self.detail.setValue(params["detail"])
        self.bias.setValue(params["bias"])
        self.stroke.setValue(params.get("stroke", 0))
        self.denoise.setCurrentIndex(params.get("denoise", 2))
        self.repair.setChecked(params["repair"])
        self.trace_limit.setValue(params.get("trace_limit", 10))
        self.smart.setCurrentIndex(params.get("smart_width", 0))
        return True

    def parameters(self, *, inspect=False, guide=None):
        """Snapshot controls on the GUI thread. Image-specific inputs stay out of presets."""
        if inspect:
            return dict(mode="inspect", threshold=self.threshold.value(), denoise=self.denoise.currentIndex())
        return dict(converter=self.converter, mode=self.mode.currentData(),
                    art_mode=self.art_mode.currentData() if self.converter == DEFAULT_CONVERTER else "legacy",
                    detail=self.detail.value(), stroke=self.stroke.value(),
                    denoise=self.denoise.currentIndex(), polarity=self.polarity.currentData(),
                    background=self.background.value(),
                    smart_width=self.smart.currentIndex() if guide is None else 0,
                    bias=self.bias.value(), repair=self.repair.isChecked(), trace_limit=self.trace_limit.value())

    def save_preset(self):
        name, ok = QInputDialog.getText(self, "个人预设", "名称（同名更新）")
        if ok and name.strip():
            name = name.strip()
            values = self.parameters()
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

    def run(self, message, fn, done, cancellable=True):
        if self.job:
            return
        self.end_peek()
        self.panel.setEnabled(False)
        self.status.setText(message)
        self.statusBar().show()
        self.cancel.setEnabled(cancellable and self.work is not None)
        self.progress.setRange(0, 0)
        self.job = Task(fn)
        self.job.stage.connect(self.update_stage)
        self.callback = done
        self.job.finished.connect(self.finish)
        self.job.start()

    def update_stage(self, percent, message):
        if self.job and not self.job.cancel_requested:
            self.progress.setRange(0, 100)
            self.progress.setValue(percent)
            self.status.setText(message)

    def interrupt(self):
        if self.job:
            self.job.cancel_requested = True
            self.cancel.setEnabled(False)
            self.status.setText("正在取消，将在当前运算结束后停止…")

    def finish(self):
        task, self.job = self.job, None
        self.panel.setEnabled(True)
        self.statusBar().hide()
        callback, self.callback = self.callback, None
        if task.cancelled or (task.cancel_requested and callback != self.exported):
            self.status.setText("已取消，保留上一份结果。")
            for b in self.choices.buttons():
                b.setChecked(b.property("key") == self.active)
        elif task.error:
            self.status.setText("处理失败：" + task.error)
            QMessageBox.warning(self, "KoiCut", task.error)
        else:
            callback(task.result)
        task.deleteLater()
        if not self.job:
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
        if self.converter in PHOTO_CATEGORIES:
            self.status.setText("照片不支持外部线稿。请先切换至插画。")
            return
        if self.guide is None:
            path, _ = QFileDialog.getOpenFileName(self, "选择已对齐的 PS 线稿", "", FILTER)
            if not path:
                return
            self.generate(new_guide=path)
        else:
            self.generate(new_guide=False)

    def generate(self, source=None, name=None, inspect=False, new_guide=None, trial=None,
                 selected=None, focus=_CURRENT_FOCUS, preview=None, edits=None, edit=None):
        replacing = source is not None
        current = self.work
        if edits is None:
            edits = [] if replacing or inspect else self.edits()
        if not replacing:
            source = self.work.rgb
            name = self.filename
        guide = None if replacing else self.guide
        if new_guide is not None:
            guide = new_guide or None
        if not inspect and self.converter in PHOTO_CATEGORIES and guide is not None:
            self.status.setText("照片不支持外部线稿。请先切换至插画。")
            return
        options = self.parameters(inspect=inspect, guide=guide)
        point = (None if replacing else self.point) if focus is _CURRENT_FOCUS else focus
        if not inspect:
            options.update(preset="studio", point=point)
        dims = self.width_mm.value(), self.limit.value()
        active = "原稿" if inspect else "均衡"
        if not replacing:
            active = self.active
            if inspect:
                active = "净化稿" if options["denoise"] else "原稿"
            elif self.work.params.get("bias") != options["bias"]:
                active = "自定义"
        if selected is not None:
            active = selected

        def process():
            checkpoint(4, "读取图像")
            rgb = load_rgb(source) if isinstance(source, str) else source
            warn = not inspect and options["mode"] != "scan" and complex_lighting(rgb)
            if trial:
                checkpoint(12, "分条放大原图")
                rgb = np.asarray(enlarge_rgb(rgb, trial))
            ref = load_rgb(guide) if isinstance(guide, str) else guide
            if edit is not None:
                work = regions.reprocess(current, *edit)
            else:
                work = prepare(rgb, guide=ref, **options)
                if edits:
                    checkpoint(None, "重放局部调整")
                    work = regions.replay(work, edits)
            checkpoint(74, "检查留纸连接和线宽")
            check = work.check(active, *dims)
            stats = {}
            for i, (key, mask) in enumerate(work.masks.items()):
                checkpoint(81+i*3, "复核连通性 · " + key)
                if key == active:
                    count = check[1]["components"]
                else:
                    count = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)[0] - 1
                stats[key] = dict(components=count, ink_fraction=float(mask.mean()))
            work.params["comparisons"] = check[1]["comparisons"] = stats
            review = None
            if preview is not None:
                checkpoint(98, "对照试算与原尺寸填色")
                review = TrialReview.compare(active, preview, work.masks[active])
            return work, ref, check, review, warn

        def apply(result):
            if replacing or new_guide is not None:
                self.history.entries.clear()
            else:
                self.history.save(self.work, self.active)
            self.refresh_history()
            if replacing:
                if trial is None and not (self.native and source is self.native[0]):
                    self._source_points.clear()
                self.native = (source, self.filename) if trial else None
                if trial:
                    self.enlarge.setCurrentIndex(0)
            self.work, self.guide, check, self.trial_review, warn = result
            self.light_hint.setVisible(warn)
            if edit is None:
                self.region_select.setChecked(False)
            if not inspect:
                self._source_points[self.converter] = point
            self.update_mix_box()
            self.filename = name
            h, w = self.work.rgb.shape[:2]
            self.name.setText(f"{name}\n{w} × {h} px")
            self.create_box.setVisible(not inspect)
            self.creation_actions.setVisible(not inspect)
            self.inspect_box.setVisible(inspect)
            if replacing:
                self.tabs.setCurrentIndex(1 if inspect else 0)
            self.mode.setEnabled(self.guide is None)
            self.smart.setEnabled(self.guide is None)
            self.weight_button.setVisible(bool(self.work.params.get("emphasized_pixels")))
            self.weight_button.setText(f"查看智能线宽 · {self.work.params.get('emphasized_pixels',0)} px")
            low, high = (h*w*factor/1024**2 for factor in (48, 135))
            self.memory.setText(f"原尺寸处理内存粗估 {low:.0f}–{high:.0f} MiB · 复杂图可能更高")
            if self.converter == DEFAULT_CONVERTER:
                self.guide_button.setText("移除 PS 线稿" if self.guide is not None else "附加同尺寸 PS 线稿")
            self.view_buttons.button(1).setEnabled(not inspect)
            self.trace_index = 0
            count = self.work.params.get("restored_pixels", 0)
            skipped = self.work.params.get("deferred_strokes", 0)
            self.trace_button.setText(f"查看追线 · 红色 {count} px")
            self.trace_button.setEnabled(bool(count or skipped))
            self.trace_next.setEnabled(bool(count))
            self.deferred_next.setVisible(bool(skipped))
            self.deferred_next.setText(f"定位跳过的白线 · 蓝色 {skipped} 处")
            negative = self.work.params.get("negative", False)
            mixed = self.work.zones is not None
            self.view_buttons.button(2).setText("成稿" if inspect else "混刻" if mixed else "阴刻" if negative else "阳刻")
            self.technique.setText(f"混刻 · 阴刻区 {self.work.params['dark_fraction']:.0%}，分区图越亮越优先保留细节。" if mixed else
                                   "当前：阴刻 · 白线刻去，PS 白色图层叠黑底" if negative else
                                   "当前：阳刻 · 黑线保留，PS 黑色图层叠白底")
            self.view_buttons.button(5).setEnabled(not inspect)
            for b in self.choices.buttons():
                self.choices.removeButton(b)
                self.options.removeWidget(b)
                b.deleteLater()
            for i, (key, mask) in enumerate(self.work.masks.items()):
                stats = self.work.params["comparisons"][key]
                b = QPushButton(f"  {key}\n  {stats['ink_fraction']:.1%} · {stats['components']} 块")
                b.setToolTip("黑色面积比例 · 四连通块总数（目标 1 块）")
                b.clicked.connect(lambda checked=False, k=key: self.check(k, 2))
                self.options.addWidget(b, i // 3, i % 3)
                b.setCheckable(True)
                self.choices.addButton(b)
                b.setProperty("key", key)
                ratio = min(64/w, 44/h)
                thumb = cv2.resize(paper(mask), (max(1, round(w*ratio)), max(1, round(h*ratio))),
                                   interpolation=cv2.INTER_AREA)
                b.setIcon(QIcon(pixmap(thumb)))
                b.setIconSize(QSize(64, 44))
            if replacing:
                self.canvas.fitted = True
            self.accept_check(active, 4 if inspect and replacing else 2, check)
            if edit is not None:
                self.status.setText(f"框内已按{PHOTO_CATEGORIES[edit[1]]}重算 · Esc 收起选框    /    "
                                    + self.status.text())
            if self.trial_review is not None:
                changes = self.trial_review.total
                self.review_button.setText(f"复核试算 · {active} · {changes} 处大块差异")
                if changes:
                    self.status.setText(f"原尺寸与试算有 {changes} 处大块填色差异 · 在创作页复核"
                                        f"面积最大的 {len(self.trial_review.changes)} 处。")
                    if self.work.params.get("converter_info", {}).get("focus") == "fallback":
                        self.status.setText(_FACE_HINT + " " + self.status.text())

        message = "正在重算框内区域…" if edit is not None else "本机处理中 · 提线、分区与结构分析…"
        self.run(message, process, apply)

    def check(self, key, view):
        dims = self.width_mm.value(), self.limit.value()
        def assess():
            checkpoint(12, "复检独立纸片与偏窄中心线")
            result = self.work.check(key, *dims)
            checkpoint(98, "刷新结构图")
            return result
        self.run("正在复检结构…", assess, lambda result: self.accept_check(key, view, result))

    def accept_check(self, key, view, result):
        self.active = key
        self.overlay, data = result
        self.report = data
        self.trace_index = 0
        self.deferred_index = 0
        risk = data.get("trace_between_pieces", 0)
        self.trace_next.setText(f"优先复核跨片白线 · {risk} 处" if risk else "定位下一处追线")
        self.island_index = 0
        self.break_index = 0
        self.locate.setEnabled(bool(data["island_points"]))
        ends = len(data["open_ends"])
        total = data["open_ends_total"]
        self.breaks.setEnabled(bool(ends))
        self.breaks.setText(f"下一处疑似断口 · {total} 处" if ends else "未标出疑似断口")
        self.break_jump.blockSignals(True)
        self.break_jump.setRange(1, max(1, ends))
        self.break_jump.setValue(1)
        self.break_jump.setVisible(ends > 1)
        self.break_jump.blockSignals(False)
        for b in self.choices.buttons():
            b.setChecked(b.property("key") == key)
        scale = data["mm_per_pixel"]
        shape = self.work.rgb.shape[:2]
        sheet = next((s for s in SHEETS if fitted_width(shape, s) == data["width_mm"]), "自定义")
        self.sheet_info.setText(f"当前幅面 · {sheet}　整图 {data['width_mm']:g} × {scale*shape[0]:.2f} mm")
        text = f"独立纸片  {data['islands']}    ·    共 {data['components']} 块"
        joined = data.get("converter_info", {}).get("joins_px", {}).get(key, 0)
        if joined:
            text += f"\n纸片连接新增 {joined} px"
            large = data["converter_info"].get("large_joins_px", {}).get(key, 0)
            if large:
                text += f"  ·  其中大块 {large} px"
        if data["open_ends_truncated"]:
            text += f"\n断口候选过多，分区抽样 {ends} / {total} 处"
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
        self.region_box.setEnabled(True)
        self.settings.setValue("denoise", data["denoise"])
        connectivity = (f"主体外还有 {data['islands']} 片，请在结构页复核" if data["islands"] else
                        "像素连通，仍需核对线宽" if data["components"] else "无留黑区域")
        skipped = data.get("deferred_strokes", 0)
        note = f" · 标出 {ends} 处疑似断口" if ends else ""
        if skipped:
            note += f" · 跳过 {skipped} 处可能断纸的白线"
        if data.get("converter_info", {}).get("focus") == "fallback":
            note += " · " + _FACE_HINT
        self.status.setText(f"{key}    /    黑色保留，白色刻去    /    {connectivity}{note}")
        for setting, value in (("width", data["width_mm"]), ("limit", data["reference_mm"])):
            self.settings.setValue(setting, value)
        if self.work.lines is not None:
            if self.guide is None:
                self.settings.setValue("smart_width", data["smart_width"])
                if self.smart.currentIndex() != data["smart_width"]:
                    self.dirty()
            if data["converter"] == DEFAULT_CONVERTER:
                self.settings.setValue("mode", data["mode"])
                self.settings.setValue("art_mode", data["art_mode"])
                if self.art_mode.currentData() != data["art_mode"]:
                    self.dirty()
            for setting in ("detail", "bias", "repair", "polarity", "trace_limit"):
                self.settings.setValue(setting, data[setting])
            if (self.converter != data["converter"] or self.polarity.currentData() != data["polarity"]
                    or self.trace_limit.value() != data["trace_limit"]):
                self.dirty()
            if "background" in data:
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

    def focus_trace(self, x, y):
        self.view(9)
        self.canvas.fitted = False
        self.canvas.resetTransform()
        self.canvas.scale(6, 6)
        self.canvas.refresh()
        self.canvas.centerOn(x+.5, y+.5)
        self.canvas.mark(x, y)

    def next_deferred(self):
        points = self.report["deferred_points"]
        x, y, area = points[self.deferred_index]
        self.focus_trace(x, y)
        self.status.setText(f"已跳过白线 {self.deferred_index+1}/{len(points)}（最多 300 处） · "
                            f"({x}, {y}) · {area} px · 至少一稿可能断纸或丢片")
        self.deferred_index = (self.deferred_index+1) % len(points)

    def next_trace(self):
        points = self.report["trace_points"]
        x, y, area, risk = points[self.trace_index]
        self.focus_trace(x, y)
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
        self.canvas.mark(x, y)
        self.status.setText(f"按面积定位 {self.island_index + 1}/{len(points)}（最多 500 片）"
                            f"   /   起点 ({x}, {y})   /   面积 {area} px²")
        self.island_index = (self.island_index + 1) % len(points)

    def jump_break(self, index):
        self.break_index = index-1
        self.next_break()

    def next_break(self):
        points = self.report["open_ends"]
        x, y, xx, yy = points[self.break_index]
        self.view(4)
        self.canvas.fitted = False
        self.canvas.setTransform(QTransform.fromScale(8, 8))
        self.canvas.refresh()
        self.canvas.centerOn((x+xx+1)/2, (y+yy+1)/2)
        self.canvas.mark(x, y, xx, yy)
        gap = max(abs(x-xx), abs(y-yy))-1
        reason = (f"相向线端相隔 {gap} px · 约 {gap*self.report['mm_per_pixel']:.3f} mm"
                  if gap else "仅角点接触，留纸不相连")
        self.break_jump.blockSignals(True)
        self.break_jump.setValue(self.break_index+1)
        self.break_jump.blockSignals(False)
        self.status.setText(f"疑似断口 {self.break_index+1}/{len(points)} · "
                            f"{reason} · 按住空格核对是否为有意留白")
        self.break_index = (self.break_index+1) % len(points)

    def view(self, index):
        self.peek = None
        self.view_buttons.button(index).setChecked(True)
        if index == 5 or getattr(self, "last_view", None) == 5:
            self.canvas.fitted = True
        self.last_view = index
        if index == 5:
            self.region_select.setChecked(False)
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
            if self.work.deferred is not None:
                pixels[self.work.deferred] = (0, 110, 255)
            self.status.setText("红色：已追踪的笔迹 · 蓝色：为保护留纸跳过的白线 · 按住空格看原图")
        elif index == 10:
            pixels = cv2.cvtColor(paper(self.work.masks[self.active]), cv2.COLOR_GRAY2RGB)
            pixels[self.work.emphasis] = (0, 161, 151)
            self.status.setText("青色标记智能加宽的笔画位置，可按住空格对照原图。")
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
        edits = scaled_regions(self.edits(), self.work.rgb.shape, size[::-1])
        self.generate(self.work.rgb, self.filename+" · 放大试算", trial=size, focus=self.point, edits=edits)

    def restore_native(self):
        edits = scaled_regions(self.edits(), self.work.rgb.shape, self.native[0].shape)
        self.generate(*self.native, focus=self.point, edits=edits)

    def precision_options(self):
        return dict(mode=self.enlarge.currentData(), custom=self.custom_px.value(),
                    vectors=self.vector_output.isChecked(), tolerance=self.tolerance.value(),
                    smooth=self.curves.isChecked(),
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
        smooth = self.curves.isChecked()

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
            if stats.get("smooth"):
                label(layout, f"全稿矢量节点 {stats['baseline_nodes']} → {stats['nodes']} · "
                              f"长曲线 {stats['long_curves']} 段")
            if stats.get("fallback_pixels"):
                label(layout, "平滑回测不一致，已回退为像素轮廓。")
            dialog.exec()
            dialog.deleteLater()

        self.run("正在拟合轮廓并复检…", lambda: preview(mask, rgb, tolerance, centre, smooth=smooth), show)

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
                                           emphasis=self.work.emphasis,
                                           deferred=self.work.deferred,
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
