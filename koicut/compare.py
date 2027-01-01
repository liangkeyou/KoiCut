"""Two registered sources, one zoom and pan transform. Display never edits either."""
import cv2
import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF, Signal, QEvent
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .converters import TECHNIQUES
from .render import paper


class RegisteredView(QWidget):
    moved = Signal(int)
    zoomed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 260)
        self.setMouseTracking(True)
        self.mode = 0
        self.amount = 50
        self.drag = None
        self.sources = ()
        self.fit_mode = True
        self.scale = 1.
        self.peek = False

    def set_sources(self, left, right, *extra):
        if any(left.shape[:2] != a.shape[:2] for a in (right, *extra)):
            raise ValueError("对照图像的尺寸必须一致。")
        self.h, self.w = left.shape[:2]
        self.sources = left, right, *extra
        self.cache = {}
        if self.fit_mode:
            self.fit()
        self.update()

    def set_mode(self, index):
        self.mode = index
        if self.fit_mode:
            self.fit()
        self.update()

    def pane_width(self):
        return self.width()/max(2, len(self.sources)) if self.mode == 0 else self.width()

    def fit(self):
        if not self.sources:
            return
        self.fit_mode = True
        self.centre = QPointF(self.w/2, self.h/2)
        self.scale = max(.0001, min((self.pane_width()-18)/self.w, (self.height()-18)/self.h))
        self.zoomed.emit(self.scale*self.devicePixelRatioF())
        self.update()

    def resizeEvent(self, event):
        if self.fit_mode:
            self.fit()
        super().resizeEvent(event)

    def offset(self, pos):
        pw = self.pane_width()
        return QPointF(pos.x() % pw-pw/2, pos.y()-self.height()/2)

    def zoom(self, new, pos=None):
        self.fit_mode = False
        if pos is not None:
            self.centre += self.offset(pos)*(1/self.scale-1/new)
        self.scale = new
        self.constrain()
        self.zoomed.emit(new*self.devicePixelRatioF())

    def constrain(self):
        self.centre.setX(min(self.w, max(0., self.centre.x())))
        self.centre.setY(min(self.h, max(0., self.centre.y())))
        self.update()

    def wheelEvent(self, event):
        factor = 1.21 if event.angleDelta().y() > 0 else 1/1.21
        self.zoom(min(48., max(.0001, self.scale * factor)), event.position())
        event.accept()

    def on_handle(self, pos):
        return self.mode == 1 and abs(pos.x()-self.width()*self.amount/100) <= 12

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag = event.position(), self.centre, self.on_handle(event.position())

    def mouseMoveEvent(self, event):
        pos = event.position()
        if not self.drag:
            self.setCursor(Qt.CursorShape.SplitHCursor if self.on_handle(pos)
                           else Qt.CursorShape.OpenHandCursor)
            return
        start, centre, slider = self.drag
        if slider:
            self.moved.emit(round(100*pos.x()/self.width()))
        else:
            self.fit_mode = False
            self.centre = centre - (pos-start)/self.scale
            self.constrain()

    def mouseReleaseEvent(self, event):
        self.drag = None

    def _image(self, index):
        src = self.sources[index]
        # Keep at most one reduced display copy per side. At high zoom the
        # painter clips the original view; never allocate a zoom-sized bitmap.
        ratio = min(1., self.scale*self.devicePixelRatioF())
        size = max(1, round(self.w*ratio)), max(1, round(self.h*ratio))
        if index not in self.cache or self.cache[index][0] != size:
            a = (np.ascontiguousarray(src) if size == (self.w, self.h)
                 else cv2.resize(src, size, interpolation=cv2.INTER_AREA))
            fmt = QImage.Format.Format_Grayscale8 if a.ndim == 2 else QImage.Format.Format_RGB888
            self.cache[index] = size, a, QImage(a.data, *size, a.strides[0], fmt)
        return self.cache[index][2]

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), QColor("#dedfd9"))
            if not self.sources:
                return
            pw, h = self.pane_width(), self.height()
            split = self.width()*self.amount/100 if self.mode else pw
            for i in range(len(self.sources)):
                p.save()
                if self.mode == 0:
                    p.translate(i*pw, 0)
                    p.setClipRect(QRectF(0, 0, pw, h))
                elif self.mode == 1:
                    p.setClipRect(QRectF(split, 0, pw-split, h) if i else QRectF(0, 0, split, h))
                elif i:
                    p.setOpacity(self.amount/100)
                dst = QRectF(pw/2-self.centre.x()*self.scale, h/2-self.centre.y()*self.scale,
                             self.w*self.scale, self.h*self.scale)
                p.drawImage(dst, self._image(0 if self.peek else i))
                p.restore()
            if self.mode != 2:
                p.setPen(QPen(QColor("#20564d"), 2))
                for i in range(1, len(self.sources)):
                    p.drawLine(QPointF(i*split, 0), QPointF(i*split, h))
                if self.mode == 1:
                    grip = QRectF(split-12, h/2-17, 24, 34)
                    p.fillRect(grip, QColor("#20564d"))
                    p.setPen(Qt.GlobalColor.white)
                    p.drawText(grip, Qt.AlignmentFlag.AlignCenter, "↔")
        finally:
            p.end()


class TechniqueDialog(QDialog):
    """Compare one design under all three techniques on the same grid."""
    def __init__(self, parent, rgb, trials, selected):
        super().__init__(parent)
        self.resize(1160, 760)
        self.setWindowTitle("KoiCut · 三种刻法试算")
        self.trials = trials
        self.technique = None
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        top.addWidget(QLabel("同步切稿"))
        self.choice = QComboBox()
        self.choice.addItems(list(trials["positive"]))
        self.choice.setCurrentText(selected)
        top.addWidget(self.choice)
        top.addWidget(QLabel("滚轮缩放 · 拖动平移 · 选择刻法后按原尺寸重新生成"), 1)
        source = QPushButton("按住看原图")
        top.addWidget(source)
        fit = QPushButton("适应")
        top.addWidget(fit)
        close = QPushButton("返回")
        close.clicked.connect(self.reject)
        top.addWidget(close)
        self.view = RegisteredView()
        layout.addWidget(self.view, 1)
        source.pressed.connect(lambda: self.view.set_sources(rgb, rgb, rgb))
        source.released.connect(self.refresh)
        fit.clicked.connect(self.view.fit)
        self.choice.currentTextChanged.connect(self.refresh)
        row = QHBoxLayout()
        layout.addLayout(row)
        for mode, title in TECHNIQUES.items():
            b = QPushButton("选用" + title)
            b.clicked.connect(lambda checked=False, m=mode: self.select(m))
            row.addWidget(b, 1)
        self.refresh()

    def refresh(self):
        key = self.choice.currentText()
        self.view.set_sources(*(paper(self.trials[m][key]) for m in TECHNIQUES))

    def select(self, mode):
        self.technique = mode
        self.accept()


class CompareDialog(QDialog):
    def __init__(self, parent, rgb, masks, selected, *, reference=None, preview=False, review=None):
        super().__init__(parent)
        self.setWindowTitle("KoiCut · 快速预览（非成稿）" if preview else "KoiCut · 同步对照")
        self.resize(1160, 760)
        self.masks = masks
        left, self.left_name = reference if reference is not None else (rgb, "原图")
        self.left = left
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.mode = QComboBox()
        self.mode.addItems(["左右同步", "滑动对照", "半透明叠加"])
        row.addWidget(self.mode)
        row.addWidget(QLabel("左 / 底图：" + self.left_name))
        row.addWidget(QLabel("右 / 上层："))
        self.choice = QComboBox()
        self.choice.addItems(list(masks))
        self.choice.setCurrentText(selected)
        row.addWidget(self.choice)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(50)
        self.slider.setEnabled(False)
        row.addWidget(self.slider, 1)
        self.percent = QLabel()
        row.addWidget(self.percent)
        self.view = RegisteredView()
        layout.addWidget(self.view, 1)
        self.view.zoomed.connect(lambda z: self.percent.setText(f"{z:.1%}"))
        self.view.moved.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.amount)
        self.mode.currentIndexChanged.connect(self.change)
        self.choice.currentTextChanged.connect(self.update_view)
        self.update_view()
        for title, fn in (("1:1", self.original_size), ("适应", self.view.fit)):
            b = QPushButton(title)
            b.clicked.connect(fn)
            row.addWidget(b)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        help_text = ("缩略试算可能改变填色。生成后可复核大块差异。" if preview else
                     "滚轮同步缩放 · 拖动画布平移 · 滑动模式可拖中线 · 按住空格看底图")
        bottom.addWidget(QLabel(help_text), 1)
        close = QPushButton("返回调参" if preview else "关闭")
        close.clicked.connect(self.reject)
        bottom.addWidget(close)
        apply = QPushButton("按原尺寸生成所选方案" if preview else "选用右侧方案")
        apply.setObjectName("action")
        apply.clicked.connect(self.accept)
        bottom.addWidget(apply)
        if review is not None:
            self.setWindowTitle(f"KoiCut · {review.key}试算与原尺寸复核 · 共 {review.total} 处，"
                                f"可定位 {len(review.changes)} 处")
            self.changes = review.changes
            self.change_index = 0
            self.locate = QPushButton("定位差异")
            self.locate.setEnabled(bool(self.changes))
            if not self.changes:
                self.locate.setText("未发现大块填色变化")
            self.locate.clicked.connect(self.next_change)
            bottom.insertWidget(1, self.locate)
            apply.hide()
        QShortcut("Ctrl+0", self, activated=self.view.fit)
        QShortcut("Ctrl+1", self, activated=self.original_size)
        for widget in self.findChildren(QWidget):
            widget.installEventFilter(self)

    def next_change(self):
        area, direction, x, y, w, h = self.changes[self.change_index]
        self.view.centre = QPointF(x, y)
        self.view.zoom(min(12., self.view.pane_width()/(2*w), self.view.height()/(2*h)))
        self.locate.setText(f"{self.change_index+1}/{len(self.changes)} · {direction} · 下一处")
        self.change_index = (self.change_index+1) % len(self.changes)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.view.peek = event.type() == QEvent.Type.KeyPress
                self.view.update()
            return True
        return False

    def original_size(self):
        self.view.zoom(1/self.view.devicePixelRatioF())

    def changeEvent(self, event):
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self.view.peek = False
            self.view.update()
        super().changeEvent(event)

    def update_view(self):
        self.view.set_sources(self.left, paper(self.masks[self.choice.currentText()]))

    def change(self, index):
        self.slider.setEnabled(index > 0)
        self.slider.setToolTip("上层不透明度" if index == 2 else "分割线位置")
        self.view.set_mode(index)

    def amount(self, value):
        self.view.amount = value
        self.view.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.view.peek = True
            self.view.update()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.view.peek = False
            self.view.update()
        else:
            super().keyReleaseEvent(event)
