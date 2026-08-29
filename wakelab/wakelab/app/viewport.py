from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from wakelab import geometry

PAPER = QColor(247, 247, 249)
INK = QColor(51, 51, 51)
GHOST = QColor(51, 51, 51, 110)
DISC = QColor(176, 58, 46)


# same grid as the browser
SNAP = 0.25


def _snap(v: float, hi: float) -> float:
    # Outside the domain the recirculation probe reads the wrong row
    return min(hi, max(0.0, round(v / SNAP) * SNAP))


def _outline(body) -> np.ndarray:
    c = geometry.contour(body)
    if c is None:
        if body.kind == "square":
            c = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
        else:
            th = 2.0 * np.pi * np.arange(64) / 64
            c = np.stack([0.5 * np.cos(th), 0.5 * np.sin(th)], axis=1)
    a = np.radians(-body.angle_deg)  # nose up is positive, screen y is down
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (c * body.d) @ rot.T + np.array([body.x, body.y])


class Viewport(QWidget):
    moved = Signal(int, float, float)  # body index, new x, new y

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 220)
        self.setMouseTracking(True)
        self._pixmap: QPixmap | None = None
        self._spec = None
        self._drag: int | None = None
        self._ghost: tuple[float, float] | None = None
        self._note = "nothing has been solved yet"

    def set_spec(self, spec):
        self._spec = spec
        self.update()

    def set_image(self, img: np.ndarray):
        h, w, _ = img.shape
        # QImage does not copy the array and it changes every frame
        self._pixmap = QPixmap.fromImage(
            QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())
        self.update()

    def set_note(self, text: str):
        self._note = text
        self.update()

    def _rect(self) -> QRectF:
        if self._spec is None:
            return QRectF(self.rect())
        d = self._spec.domain
        aspect = d.lx / d.ly
        w, h = self.width(), self.height()
        if w / h > aspect:
            fw = h * aspect
            return QRectF((w - fw) / 2, 0, fw, h)
        fh = w / aspect
        return QRectF(0, (h - fh) / 2, w, fh)

    def to_screen(self, x: float, y: float) -> QPointF:
        r, d = self._rect(), self._spec.domain
        return QPointF(r.left() + x / d.lx * r.width(),
                       r.bottom() - y / d.ly * r.height())

    def to_world(self, px: float, py: float) -> tuple[float, float]:
        r, d = self._rect(), self._spec.domain
        return ((px - r.left()) / r.width() * d.lx,
                (r.bottom() - py) / r.height() * d.ly)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), PAPER)
        rect = self._rect()
        if self._pixmap is not None:
            p.drawPixmap(rect.toRect(), self._pixmap)
        else:
            p.setPen(INK)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._note)
            return
        if self._spec is not None:
            for disc in self._spec.disks or ():
                self._draw_disc(p, disc)
        if self._drag is not None and self._ghost is not None:
            self._draw_ghost(p)

    def _draw_disc(self, p: QPainter, disc):
        a = np.radians(disc.angle_deg)
        nx, ny = -np.sin(a), np.cos(a)
        half = 0.5 * disc.span
        a0 = self.to_screen(disc.x - half * nx, disc.y - half * ny)
        a1 = self.to_screen(disc.x + half * nx, disc.y + half * ny)
        pen = QPen(DISC, 2.0, Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawLine(a0, a1)
        tip = self.to_screen(disc.x + 0.5 * half * np.cos(a), disc.y + 0.5 * half * np.sin(a))
        centre = self.to_screen(disc.x, disc.y)
        p.setPen(QPen(DISC, 2.0))
        p.drawLine(centre, tip)

    def _draw_ghost(self, p: QPainter):
        body = self._spec.bodies[self._drag]
        moved = type(body)(**{**body.__dict__, "x": self._ghost[0], "y": self._ghost[1]})
        poly = QPolygonF([self.to_screen(x, y) for x, y in _outline(moved)])
        p.setPen(QPen(GHOST, 1.5, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(poly)

    def _hit(self, x: float, y: float) -> int | None:
        best, best_d = None, None
        for k, b in enumerate(self._spec.bodies if self._spec else []):
            r = np.hypot(x - b.x, y - b.y)
            if r <= max(0.75 * b.d, 0.4) and (best_d is None or r < best_d):
                best, best_d = k, r
        return best

    def mousePressEvent(self, e):
        if self._spec is None or e.button() != Qt.MouseButton.LeftButton:
            return
        x, y = self.to_world(e.position().x(), e.position().y())
        self._drag = self._hit(x, y)
        if self._drag is not None:
            self._ghost = (x, y)
            self.update()

    def mouseMoveEvent(self, e):
        if self._spec is None:
            return
        if self._drag is None:
            x, y = self.to_world(e.position().x(), e.position().y())
            over = self._hit(x, y) is not None
            self.setCursor(Qt.CursorShape.OpenHandCursor if over else Qt.CursorShape.ArrowCursor)
            return
        self._ghost = self.to_world(e.position().x(), e.position().y())
        self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is None or e.button() != Qt.MouseButton.LeftButton:
            return
        k, self._drag = self._drag, None
        x, y = self._ghost or (0.0, 0.0)
        self._ghost = None
        self.update()
        d = self._spec.domain
        self.moved.emit(k, _snap(x, d.lx), _snap(y, d.ly))
