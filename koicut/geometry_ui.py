"""Independent geometry inspector. All coordinates refer to the source raster."""
import math

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, QThreadPool, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from .geometry import Geometry, local_width
from .precision import SHEETS, fitted_width


class _Result(QObject):
    ready = Signal(object)


def _run(job, result):
    try:
        value = job()
    except Exception as error:
        value = error
    result.ready.emit(value)


class _Canvas(QWidget):
    clicked = Signal(int, int)

    def __init__(self, rgb, mask, scale):
        super().__init__()
        self.setMinimumSize(320, 300)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.h, self.w = mask.shape
        self.scale = scale
        self.rgb = np.ascontiguousarray(rgb, np.uint8)
        self.gray = np.full(mask.shape, 252, np.uint8)
        self.gray[mask] = 40
        self.original = QImage(self.rgb.data, self.w, self.h, self.rgb.strides[0],
                               QImage.Format.Format_RGB888)
        self.paper = QImage(self.gray.data, self.w, self.h, self.w, QImage.Format.Format_Grayscale8)
        self.source = False
        self.zoom = 1.
        self.origin = QPointF()
        self.drag = None
        self.points = []
        self.route = self.hotspot = self.island_point = None
        self.show_route = True
        self.mode = "适合窗口"

    def fit(self):
        self.mode = "适合窗口"
        self.zoom = min((self.width()-56)/self.w, (self.height()-56)/self.h)
        self.center(self.w/2, self.h/2)

    def center(self, x, y):
        self.origin = QPointF(self.width()/2+12, self.height()/2+12)-QPointF(x, y)*self.zoom
        self.update()

    def resizeEvent(self, event):
        if self.mode == "适合窗口":
            self.fit()

    def set_zoom(self, zoom, mode, anchor=None):
        if anchor is None:
            anchor = QPointF(self.rect().center())
        self.origin = anchor - (anchor-self.origin)*(zoom/self.zoom)
        self.zoom, self.mode = zoom, mode
        self.update()

    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else .8
        self.set_zoom(min(256., max(.0001, self.zoom*factor)), "自由缩放", event.position())

    def mousePressEvent(self, event):
        self.drag = event.position(), self.origin

    def mouseMoveEvent(self, event):
        if self.drag:
            pos, origin = self.drag
            self.origin = origin + event.position()-pos
            self.update()

    def mouseReleaseEvent(self, event):
        if not self.drag:
            return
        pos, _ = self.drag
        self.drag = None
        if (event.position()-pos).manhattanLength() < 4:
            p = (event.position()-self.origin)/self.zoom
            if 0 <= p.x() < self.w and 0 <= p.y() < self.h:
                self.clicked.emit(int(p.x()), int(p.y()))

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#d8dddc"))
        z, o = self.zoom, self.origin
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, z < 1)
        p.drawImage(QRectF(o.x(), o.y(), self.w*z, self.h*z),
                    self.original if self.source else self.paper)

        def point(x, y):
            return o + QPointF(x+.5, y+.5)*z

        if self.island_point and self.show_route and not self.route:
            p.setPen(QPen(QColor("#ef4124"), 2))
            p.drawEllipse(point(*self.island_point), 9, 9)
        if self.route and self.show_route:
            path = QPolygonF([point(x, y) for x, y in self.route.points])
            p.setPen(QPen(QColor("#ef4124"), max(2., z)))
            p.drawPolyline(path)
            p.setPen(QPen(QColor("#ef4124"), 2))
            for end in (path.first(), path.last()):
                p.drawEllipse(end, 6, 6)
        if self.hotspot:
            x, y, side = self.hotspot
            p.setPen(QPen(QColor("#e48600"), 2))
            p.drawRect(QRectF(o.x()+x*z, o.y()+y*z, side*z, side*z))
        p.setPen(QPen(QColor("#009cbb"), 2))
        if len(self.points) == 2:
            p.drawLine(point(*self.points[0]), point(*self.points[1]))
        for xy in self.points:
            p.drawEllipse(point(*xy), 5, 5)

        # Rulers use logical Qt pixels, including on scaled Windows displays.
        px = z/self.scale
        unit = 10**math.floor(math.log10(64/px))
        tick = next(i*unit for i in (1, 2, 5, 10) if i*unit*px >= 64)
        p.setPen(QColor("#254140"))
        for vertical, start, size in ((False, o.x(), self.width()), (True, o.y(), self.height())):
            p.save()
            if vertical:
                p.translate(0, self.height())
                p.rotate(-90)
            p.fillRect(0, 0, size, 23, QColor("#f2f6f5"))
            spacing = tick*px/5
            for i in range(math.ceil(-start/spacing), math.ceil((size-start)/spacing)):
                at = round(start+i*spacing)
                if vertical:
                    at = size-at
                p.drawLine(at, 16 if i % 5 == 0 else 20, at, 23)
                if i % 5 == 0 and (at if not vertical else size-at) >= 28:
                    p.drawText(at+2, 14, f"{i*tick/5:g}")
            p.restore()
        p.fillRect(0, 0, 25, 23, QColor("#f2f6f5"))
        p.drawText(1, 15, "mm")
        p.fillRect(25, self.height()-26, 180, 26, QColor("#f2f6f5"))
        p.drawText(31, self.height()-8, f"{self.mode} · {z:.3g} 屏幕单位/px")
        p.end()


def _button(layout, title, callback):
    button = QPushButton(title)
    button.setAutoDefault(False)
    button.clicked.connect(callback)
    layout.addWidget(button)
    return button


def _text(layout, text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    layout.addWidget(label)
    return label


class GeometryDialog(QDialog):
    def __init__(self, parent, rgb, mask, width_mm):
        super().__init__(parent)
        self.setWindowTitle("KoiCut · 几何与连接")
        self.resize(1100, 720)
        self.settings = QSettings("InkCutLocal", "Studio1")
        self.model = None
        self.routes = []
        self.width_mm = width_mm
        scale = width_mm / mask.shape[1]
        self.canvas = _Canvas(rgb, mask, scale)
        self.canvas.clicked.connect(self._measure)
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        bar.addWidget(QLabel(f"整图 {width_mm:g} × {mask.shape[0]*scale:.2f} mm"))
        bar.addStretch()
        original = QCheckBox("对照原图")
        original.toggled.connect(self._original)
        bar.addWidget(original)
        _button(bar, "适合窗口", self.canvas.fit)
        _button(bar, "校准屏幕", self._calibrate)
        _button(bar, "实际尺寸", self._actual)
        _button(bar, "关闭", self.reject)
        body = QHBoxLayout()
        layout.addLayout(body, 1)
        body.addWidget(self.canvas, 1)
        tabs = QTabWidget()
        tabs.setFixedWidth(364)
        body.addWidget(tabs)

        def page(name):
            widget = QWidget()
            tabs.addTab(widget, name)
            return QVBoxLayout(widget)

        link = page("连接建议")
        self.notice = _text(link, "正在分析留纸区域…")
        self.island = QComboBox()
        self.island.currentIndexChanged.connect(self._selected)
        link.addWidget(self.island)
        _button(link, "定位选中孤片", self._locate)
        self.search = _button(link, "查找到主体的候选路径", self._search)
        self.search.setEnabled(False)
        self.options = QComboBox()
        self.options.currentIndexChanged.connect(self._preview)
        link.addWidget(self.options)
        self.impact = _text(link, "可在下方切换至「点选孤片」，直接点图选择。")
        show = QCheckBox("预览当前建议（朱红）")
        show.setChecked(True)
        show.toggled.connect(self._show)
        link.addWidget(show)
        _button(link, "放大查看路径", self._focus)
        self.export = _button(link, "导出当前 PS 透明建议层…", self._export)
        self.export.setEnabled(False)
        _text(link, "优先沿原图深色笔迹，兼顾短距离。预览线加粗以便查看；导出仅含空白处的 1 px 引导线。不会自动搭桥或修改蒙版。")
        link.addStretch()
        stats = page("复杂度")
        self.summary = _text(stats, "正在计算几何统计…")
        self.hot = _button(stats, "定位最密集区域", self._hot)
        self.hot.setEnabled(False)
        _text(stats, "路径数含外轮廓与内孔；长度按四方向估计，不含画布外沿。线宽取距离峰值分位数，小转角取简化轮廓的夹角。仅供几何比较。")
        stats.addStretch()
        sheet = page("幅面对比")
        self.sheets = _text(sheet, "正在换算…")
        _text(sheet, "每边留 8 mm，按整图方向等比适配。幅面对比不改变当前尺寸和测量比例。")
        sheet.addStretch()
        row = QHBoxLayout()
        layout.addLayout(row)
        self.mode = QComboBox()
        self.mode.addItems(["点测线宽 / 间隙", "两点距离", "点选孤片"])
        self.mode.currentIndexChanged.connect(self._reset)
        row.addWidget(self.mode)
        self.readout = QLabel("单击点测 · 拖动平移 · 滚轮缩放")
        row.addWidget(self.readout, 1)
        _button(row, "清除标记", self._reset)
        QTimer.singleShot(0, self.canvas.fit)
        self._submit(lambda: Geometry(mask, width_mm))

    def _submit(self, job):
        # A global pool allows closing the dialog during analysis. The queued
        # receiver is disconnected by Qt when the dialog is destroyed.
        result = _Result()
        self.pending = result
        result.ready.connect(self._done, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(lambda: _run(job, result))

    @Slot(object)
    def _done(self, value):
        self.island.setEnabled(True)
        if isinstance(value, Exception):
            self.notice.setText(f"计算未完成：{value}")
            self.search.setEnabled(bool(self.model))
            if not self.model:
                self.summary.setText(str(value))
            return
        if isinstance(value, Geometry):
            self.model = g = value
            self.notice.setText(f"孤片 {g.islands} 个 · 最大留纸块为主体\n列表按面积显示前 500 个，可另行点选。"
                                if g.islands else "没有孤片，无需查找连接。")
            for ident in g.largest:
                self._add(int(ident))
            self.search.setEnabled(bool(g.islands))
            widths = " / ".join(f"{v:.3g}" for v in g.widths) if g.widths is not None else "无样本"
            angles = g.turns if g.turns is not None else "轮廓过多，已跳过"
            self.summary.setText(
                f"留纸比　{g.ratio:.2%}\n孤片　{g.islands}　　孔洞　{g.holes}\n"
                f"轮廓路径　{g.paths}\n内部边界总长　约 {g.length:.1f} mm\n\n"
                f"线宽 P10 / 中位 / P90（mm）\n{widths}\n小转角（＜60°）　{angles}\n"
                f"宽度与角度采样步长　{g.step} px\n\n"
                f"最密集网格（边长 {g.hotspot[2]*g.scale:.2f} mm）\n"
                f"边界密度　{g.density:.3g} mm/mm²")
            self.hot.setEnabled(g.length > 0)
            lines = []
            for name in SHEETS:
                width = fitted_width(g.binary.shape, name)
                ratio = width/self.width_mm
                median = f"{g.widths[1]*ratio:.3g} mm" if g.widths is not None else "无样本"
                lines.append(f"{name}　{width:g} × {width*self.canvas.h/self.canvas.w:.2f} mm\n"
                             f"当前的 {ratio:.1%} · 中位线宽 {median}")
            self.sheets.setText("\n\n".join(lines))
        else:
            self.search.setEnabled(True)
            self.routes = value
            for i, route in enumerate(value, 1):
                self.options.addItem(f"方案 {i}　{route.length_mm:.2f} mm · 暗度 {route.ink:.0%}")
            if not value:
                self.impact.setText("未找到候选。")

    def _add(self, ident):
        area = self.model.areas[ident]*self.model.scale**2
        self.island.addItem(f"孤片 #{ident}　{area:.3g} mm²", ident)

    def _selected(self):
        self._clear()
        ident = self.island.currentData()
        if ident is None:
            return
        labels = self.model.labels.ravel()
        for offset in range(0, labels.size, 1_000_000):
            hits = labels[offset:offset+1_000_000] == ident
            if hits.any():
                y, x = divmod(offset+int(hits.argmax()), self.canvas.w)
                self.canvas.island_point = (x, y)
                break

    def _locate(self):
        c = self.canvas
        if c.island_point:
            x, y = c.island_point
            radius = max(15, math.sqrt(self.model.areas[self.island.currentData()]))
            self._zoom_box(x-radius, y-radius, radius*2, radius*2)

    def _clear(self):
        self.routes = []
        self.options.clear()
        self.canvas.route = None
        self.canvas.update()
        self.export.setEnabled(False)
        self.impact.setText("选择孤片后查找，可切换多个方案比较。")

    def _search(self):
        self._clear()
        self.search.setEnabled(False)
        self.island.setEnabled(False)
        self.impact.setText("正在沿原图笔迹搜索…")
        g, rgb, ident = self.model, self.canvas.rgb, self.island.currentData()
        self._submit(lambda: g.routes(rgb, ident))

    def _preview(self, index):
        if index < 0:
            return
        self.canvas.route = r = self.routes[index]
        self.canvas.update()
        self.impact.setText(f"路径长 {r.length_mm:.3g} mm · 空白占用 {r.area_mm2:.3g} mm²\n"
                            f"原图平均暗度 {r.ink:.0%} · 另经过 {r.other_pieces} 个孤片")
        self.export.setEnabled(True)

    def _focus(self):
        if self.canvas.route:
            points = self.canvas.route.points
            self._zoom_box(*points.min(0), *np.ptp(points, axis=0))

    def _hot(self):
        x, y, side = self.model.hotspot
        self.canvas.hotspot = self.model.hotspot
        self._zoom_box(x, y, side, side)

    def _zoom_box(self, x, y, w, h):
        c = self.canvas
        c.zoom = float(min(40., .72*c.width()/max(1, w), .72*c.height()/max(1, h)))
        c.mode = "局部放大"
        c.center(x+w/2, y+h/2)

    def _show(self, checked):
        self.canvas.show_route = checked
        self.canvas.update()

    def _original(self, checked):
        self.canvas.source = checked
        self.canvas.update()

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出当前建议层", "连接建议.png", "PNG (*.png)")
        if not path:
            return
        try:
            dpi = 25.4/self.model.scale
            self.model.layer(self.canvas.route).save(path, format="PNG", dpi=(dpi, dpi))
            self.readout.setText("已导出原像素透明 PNG，可在 PS 中作为独立图层对齐。")
        except (OSError, ValueError, OverflowError) as error:
            QMessageBox.warning(self, "导出未完成", str(error))

    def _reset(self):
        self.canvas.points = []
        self.canvas.hotspot = None
        self.canvas.update()
        self.readout.setText(["点击留纸或空白处 · 取穿过该点的短截面", "依次点击两点", "点击主体以外的留纸块"][self.mode.currentIndex()])

    def _measure(self, x, y):
        c = self.canvas
        mode = self.mode.currentIndex()
        if mode == 1:
            c.points = c.points+[(x, y)] if len(c.points) == 1 else [(x, y)]
            d = math.dist(c.points[0], (x, y))
            text = f"两点距离 {d*c.scale:.3f} mm（{d:.2f} px）" if len(c.points) == 2 else "已选起点，请点终点"
        elif mode == 2:
            if not self.model or not self.island.isEnabled():
                return
            ident = int(self.model.labels[y, x])
            if ident in (0, self.model.main):
                self.readout.setText("这里是主体或空白，请点孤片。")
                return
            if self.island.findData(ident) < 0:
                self._add(ident)
            self.island.setCurrentIndex(self.island.findData(ident))
            c.points = [(x, y)]
            text = f"已选孤片 #{ident}，请在「连接建议」中查找。"
        else:
            if not self.model:
                return
            c.points = [(x, y)]
            width = local_width(self.model.binary, x, y)
            kind = "留纸线宽" if self.model.binary[y, x] else "空白间隙"
            text = f"{kind} ≈ {width*c.scale:.3f} mm（{width:.2f} px）" if width else "未找到两侧都有留纸的截面"
        self.readout.setText(text)
        c.update()

    def _key(self):
        screen = self.screen()
        return f"geometry/{screen.name()}-{screen.devicePixelRatio()}"

    def _calibrate(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("校准当前屏幕")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("用实体尺测量下方蓝条的宽度，输入毫米数："))
        line = QWidget(dialog)
        line.setFixedSize(240, 6)
        line.setStyleSheet("background-color: #008ca9;")
        layout.addWidget(line)
        measured = QDoubleSpinBox()
        measured.setRange(5, 300)
        measured.setSuffix(" mm")
        measured.setValue(240/self.settings.value(self._key(), 96/25.4, float))
        layout.addWidget(measured)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            self.settings.setValue(self._key(), 240/measured.value())
            self._actual()

    def _actual(self):
        if not self.settings.contains(self._key()):
            self._calibrate()
            return
        self.canvas.set_zoom(self.canvas.scale*self.settings.value(self._key(), type=float), "实际尺寸")
