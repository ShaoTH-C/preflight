from __future__ import annotations

from dataclasses import dataclass, field as dc_field

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QSizePolicy, QSlider, QVBoxLayout, QWidget)

from contract.contracts import (SCHEMA_VERSION, Body, CaseSpec, Disk, Domain,
                                Flow, Numerics, Time)

RE_MIN, RE_MAX = 10, 3000
CT_M_MAX = 0.95
DEFAULT_LX, DEFAULT_LY = 30.0, 20.0
UPSTREAM_FRACTION = 0.3
ADD_GAP = 4.0

KINDS = [("circle", "circle"), ("square", "square"), ("naca", "section"),
         ("ellipse", "ellipse"), ("rect", "rect")]
FIELD_NAMES = [("vorticity", "vorticity"), ("speed", "speed |u|"),
               ("pressure", "pressure")]
VIEWS = [("side", "side (vertical slice)"), ("top", "top (horizontal slice)")]


def _nice_re(x: float) -> int:
    if x < 100:
        return int(round(x / 5) * 5)
    if x < 500:
        return int(round(x / 10) * 10)
    return int(round(x / 50) * 50)


@dataclass
class BodyItem:
    kind: str = "circle"
    naca: str = "0012"
    d: float = 1.0
    x: float = DEFAULT_LX * UPSTREAM_FRACTION
    y: float = DEFAULT_LY / 2
    angle_deg: float = 0.0
    aspect: float = 1.0

    def to_body(self) -> Body:
        # a circle drops its angle, or the hash changes for the same flow
        return Body(kind=self.kind, x=self.x, y=self.y, d=self.d,
                    angle_deg=0.0 if self.kind == "circle" else self.angle_deg,
                    naca=self.naca if self.kind == "naca" else None,
                    aspect=self.aspect)


@dataclass
class DiskItem:
    ct_m: float = 0.6
    span: float = 1.0
    x: float = DEFAULT_LX * UPSTREAM_FRACTION + 3
    y: float = DEFAULT_LY / 2
    angle_deg: float = 0.0

    def to_disk(self) -> Disk:
        return Disk.from_momentum_ct(self.ct_m, x=self.x, y=self.y,
                                     span=self.span, angle_deg=self.angle_deg)


@dataclass
class Settings:
    re: int = 100
    cells_per_d: int = 12
    lx: float = DEFAULT_LX
    ly: float = DEFAULT_LY
    t_stats: float = 40.0
    field: str = "vorticity"
    view: str = "side"
    bodies: list[BodyItem] = dc_field(default_factory=lambda: [BodyItem()])
    disks: list[DiskItem] = dc_field(default_factory=list)

    def cells(self) -> tuple[int, int]:
        return round(self.lx * self.cells_per_d), round(self.ly * self.cells_per_d)

    def name(self) -> str:
        parts = ["+".join(b.kind for b in self.bodies)]
        if len(self.disks) == 1:
            parts.append("disc")
        elif self.disks:
            parts.append(f"{len(self.disks)}disc")
        if self.view == "top":
            parts.append("top")
        parts.append(f"re{self.re}")
        return "-".join(p for p in parts if p)

    def spec(self) -> CaseSpec:
        nx, ny = self.cells()
        bodies = [b.to_body() for b in self.bodies]
        return CaseSpec(
            name=self.name(),
            kind="external",
            view=self.view,
            domain=Domain(lx=self.lx, ly=self.ly, nx=nx, ny=ny),
            flow=Flow(re=float(self.re), u_inf=1.0, inlet="uniform", walls="slip"),
            # runs until steady or until Stop
            time=Time(t_end=1e6, t_stats_start=self.t_stats, dt=None, cfl_target=0.5),
            body=bodies[0] if bodies else None,
            extra=bodies[1:] or None,
            disks=[d.to_disk() for d in self.disks] or None,
            numerics=Numerics(),
            version=SCHEMA_VERSION,
        )


def _row(grid: QGridLayout, label: str, widget: QWidget, readout: QLabel | None = None):
    r = grid.rowCount()
    lab = QLabel(label)
    lab.setProperty("role", "knob")
    grid.addWidget(lab, r, 0)
    grid.addWidget(widget, r, 1)
    if readout is not None:
        readout.setMinimumWidth(84)
        readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(readout, r, 2)


class Knob(QWidget):
    changed = Signal(float)
    released = Signal()

    def __init__(self, lo: float, hi: float, step: float, value: float, fmt=None):
        super().__init__()
        self.lo, self.step = lo, step
        self.fmt = fmt or (lambda v: f"{v:g}")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, int(round((hi - lo) / step)))
        self.slider.setValue(self._ticks(value))
        self.readout = QLabel(self.fmt(value))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        self.slider.valueChanged.connect(self._emit)
        self.slider.sliderReleased.connect(self.released)
        self.slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _ticks(self, v: float) -> int:
        return int(round((v - self.lo) / self.step))

    def value(self) -> float:
        return self.lo + self.slider.value() * self.step

    def _emit(self):
        v = self.value()
        self.readout.setText(self.fmt(v))
        self.changed.emit(v)
        # sliderReleased never fires for the wheel or the arrow keys
        if not self.slider.isSliderDown():
            self.released.emit()

    def set_value(self, v: float):
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(self._ticks(v))
        self.slider.blockSignals(blocked)
        self.readout.setText(self.fmt(self.value()))


def _group(host: QVBoxLayout, title: str) -> QGridLayout:
    head = QLabel(title)
    head.setProperty("role", "group")
    host.addWidget(head)
    frame = QFrame()
    grid = QGridLayout(frame)
    grid.setContentsMargins(0, 0, 0, 6)
    grid.setColumnStretch(1, 1)
    host.addWidget(frame)
    return grid


class Controls(QWidget):
    rebuild = Signal()
    redraw = Signal()
    command = Signal(str)  # "toggle" | "reset"

    def __init__(self, settings: Settings):
        super().__init__()
        self.s = settings
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(10, 10, 10, 10)
        self._lay.setSpacing(4)

        run = _group(self._lay, "Run")
        buttons = QWidget()
        row = QHBoxLayout(buttons)
        row.setContentsMargins(0, 0, 0, 0)
        self.toggle_btn = QPushButton("Start")
        reset_btn = QPushButton("Reset")
        row.addWidget(self.toggle_btn)
        row.addWidget(reset_btn)
        run.addWidget(buttons, 0, 0, 1, 3)
        self.toggle_btn.clicked.connect(lambda: self.command.emit("toggle"))
        reset_btn.clicked.connect(lambda: self.command.emit("reset"))

        flow = _group(self._lay, "Flow")
        self.re = Knob(0, 1, 1, 0)  # placeholder, _log_re builds the real one
        self.re = self._log_re(flow)
        self.view = QComboBox()
        for value, label in VIEWS:
            self.view.addItem(label, value)
        self.view.setCurrentIndex([v for v, _ in VIEWS].index(self.s.view))
        _row(flow, "slice plane", self.view)
        self.view.currentIndexChanged.connect(self._view_changed)

        self.body_host = QVBoxLayout()
        self.body_host.setContentsMargins(0, 0, 0, 0)
        bodies = _group(self._lay, "Bodies")
        holder = QWidget()
        holder.setLayout(self.body_host)
        bodies.addWidget(holder, 0, 0, 1, 3)
        add_body = QPushButton("add body")
        bodies.addWidget(add_body, 1, 0, 1, 3)
        add_body.clicked.connect(self._add_body)

        self.disk_host = QVBoxLayout()
        self.disk_host.setContentsMargins(0, 0, 0, 0)
        discs = _group(self._lay, "Propellers")
        dholder = QWidget()
        dholder.setLayout(self.disk_host)
        discs.addWidget(dholder, 0, 0, 1, 3)
        add_disc = QPushButton("add disc")
        discs.addWidget(add_disc, 1, 0, 1, 3)
        add_disc.clicked.connect(self._add_disk)

        grid = _group(self._lay, "Grid")
        self.cells = self._knob(grid, "cells per diameter", 4, 32, 2, self.s.cells_per_d,
                                lambda v: f"{v:g}/d", self._cells_changed)
        self.lx = self._knob(grid, "domain length", 8, 60, 2, self.s.lx,
                             lambda v: f"{v:g} d", self._lx_changed)
        self.ly = self._knob(grid, "domain height", 4, 40, 2, self.s.ly,
                             lambda v: f"{v:g} d", self._ly_changed)
        self.cost = QLabel()
        self.cost.setProperty("role", "hint")
        self.cost.setWordWrap(True)
        grid.addWidget(self.cost, grid.rowCount(), 0, 1, 3)

        out = _group(self._lay, "Output")
        self.t_stats = self._knob(out, "discard transient until", 0, 200, 2, self.s.t_stats,
                                  lambda v: f"t = {v:g}", self._tstats_changed)
        self.field = QComboBox()
        for value, label in FIELD_NAMES:
            self.field.addItem(label, value)
        self.field.setCurrentIndex([v for v, _ in FIELD_NAMES].index(self.s.field))
        _row(out, "field", self.field)
        self.field.currentIndexChanged.connect(self._field_changed)

        self._lay.addStretch(1)
        self.refresh_lists()
        self._paint_cost()

    def _knob(self, grid: QGridLayout, label: str, lo, hi, step, value, fmt,
              on_change) -> Knob:
        k = Knob(lo, hi, step, value, fmt)
        _row(grid, label, k, k.readout)
        k.changed.connect(on_change)
        k.released.connect(self.rebuild.emit)
        return k

    def _log_re(self, grid: QGridLayout) -> Knob:
        import math

        k = Knob(math.log10(RE_MIN) * 200, math.log10(RE_MAX) * 200, 1,
                 math.log10(self.s.re) * 200, fmt=lambda v: str(_nice_re(10 ** (v / 200))))
        _row(grid, "Reynolds number", k, k.readout)

        def changed(v):
            self.s.re = max(RE_MIN, min(RE_MAX, _nice_re(10 ** (v / 200))))
            k.readout.setText(str(self.s.re))

        k.changed.connect(changed)
        k.released.connect(self.rebuild.emit)
        return k

    def _view_changed(self):
        self.s.view = self.view.currentData()
        self.rebuild.emit()

    def _field_changed(self):
        self.s.field = self.field.currentData()
        self.redraw.emit()

    def _cells_changed(self, v):
        self.s.cells_per_d = int(v)
        self._paint_cost()

    def _lx_changed(self, v):
        self.s.lx = float(v)
        self._paint_cost()

    def _ly_changed(self, v):
        self.s.ly = float(v)
        self._paint_cost()

    def _tstats_changed(self, v):
        self.s.t_stats = float(v)

    def _paint_cost(self):
        nx, ny = self.s.cells()
        self.cost.setText(f"{nx} x {ny} cells, {nx * ny / 1000:.0f}k")

    def _add_body(self):
        b = BodyItem(x=round(self.s.lx * UPSTREAM_FRACTION), y=self.s.ly / 2)
        if self.s.bodies:
            b.x = min(self.s.lx - 1, self.s.bodies[-1].x + ADD_GAP)
        self.s.bodies.append(b)
        self.refresh_lists()
        self.rebuild.emit()

    def _add_disk(self):
        d = DiskItem(x=round(self.s.lx * UPSTREAM_FRACTION) + 3, y=self.s.ly / 2)
        if self.s.disks:
            d.x = min(self.s.lx - 1, self.s.disks[-1].x + ADD_GAP)
        self.s.disks.append(d)
        self.refresh_lists()
        self.rebuild.emit()

    def set_running(self, on: bool):
        self.toggle_btn.setText("Stop" if on else "Start")

    def body_moved(self, index: int, x: float, y: float):
        if 0 <= index < len(self.s.bodies):
            self.s.bodies[index].x = x
            self.s.bodies[index].y = y
            self.refresh_lists()
            self.rebuild.emit()

    def refresh_lists(self):
        _clear(self.body_host)
        for k, b in enumerate(self.s.bodies):
            self.body_host.addWidget(self._body_card(k, b))
        _clear(self.disk_host)
        for k, d in enumerate(self.s.disks):
            self.disk_host.addWidget(self._disk_card(k, d))

    def _card(self, title: str, on_remove, removable: bool) -> tuple[QWidget, QGridLayout]:
        box = QFrame()
        box.setProperty("role", "card")
        lay = QGridLayout(box)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setColumnStretch(1, 1)
        head = QLabel(title)
        head.setProperty("role", "card-title")
        lay.addWidget(head, 0, 0, 1, 2)
        if removable:
            rm = QPushButton("remove")
            rm.setProperty("role", "small")
            rm.clicked.connect(on_remove)
            lay.addWidget(rm, 0, 2)
        return box, lay

    def _body_card(self, k: int, b: BodyItem) -> QWidget:
        box, lay = self._card(f"body {k + 1}", lambda: self._remove_body(k),
                              len(self.s.bodies) > 1 or bool(self.s.disks))

        kind = QComboBox()
        for value, label in KINDS:
            kind.addItem(label, value)
        kind.setCurrentIndex(max(0, [v for v, _ in KINDS].index(b.kind)))
        _row(lay, "shape", kind)
        kind.currentIndexChanged.connect(lambda: self._set_kind(k, kind.currentData()))

        if b.kind == "naca":
            code = QLineEdit(b.naca)
            code.setPlaceholderText("0012")
            _row(lay, "section", code)
            code.editingFinished.connect(lambda: self._set_naca(k, code.text().strip()))

        self._item_knob(lay, "chord" if b.kind == "naca" else "size", 0.1, 4, 0.05, b.d,
                        lambda v: setattr(b, "d", float(v)))
        self._item_knob(lay, "x", 0, self.s.lx, 0.1, min(b.x, self.s.lx),
                        lambda v: setattr(b, "x", float(v)))
        self._item_knob(lay, "y", 0, self.s.ly, 0.1, min(b.y, self.s.ly),
                        lambda v: setattr(b, "y", float(v)))
        if b.kind != "circle":
            self._item_knob(lay, "angle", -45, 45, 1, b.angle_deg,
                            lambda v: setattr(b, "angle_deg", float(v)),
                            fmt=lambda v: f"{v:g}°")
        if b.kind in ("ellipse", "rect"):
            self._item_knob(lay, "width over chord", 0.05, 2, 0.05, b.aspect,
                            lambda v: setattr(b, "aspect", float(v)))
        return box

    def _disk_card(self, k: int, d: DiskItem) -> QWidget:
        box, lay = self._card(f"disc {k + 1}", lambda: self._remove_disk(k),
                              len(self.s.disks) > 1 or bool(self.s.bodies))
        self._item_knob(lay, "thrust, momentum-theory ct", 0, CT_M_MAX, 0.05, d.ct_m,
                        lambda v: setattr(d, "ct_m", float(v)))
        self._item_knob(lay, "span", 0.2, 3, 0.1, d.span,
                        lambda v: setattr(d, "span", float(v)))
        self._item_knob(lay, "x", 0, self.s.lx, 0.1, min(d.x, self.s.lx),
                        lambda v: setattr(d, "x", float(v)))
        self._item_knob(lay, "y", 0, self.s.ly, 0.1, min(d.y, self.s.ly),
                        lambda v: setattr(d, "y", float(v)))
        self._item_knob(lay, "thrust direction", -90, 90, 5, d.angle_deg,
                        lambda v: setattr(d, "angle_deg", float(v)), fmt=lambda v: f"{v:g}°")
        return box

    def _item_knob(self, lay, label, lo, hi, step, value, apply, fmt=None):
        k = Knob(lo, hi, step, value, fmt)
        _row(lay, label, k, k.readout)
        k.changed.connect(apply)
        k.released.connect(self.rebuild.emit)
        return k

    def _set_kind(self, k: int, kind: str):
        self.s.bodies[k].kind = kind
        self.refresh_lists()
        self.rebuild.emit()

    def _set_naca(self, k: int, code: str):
        if code and code != self.s.bodies[k].naca:
            self.s.bodies[k].naca = code
            self.rebuild.emit()

    def _remove_body(self, k: int):
        del self.s.bodies[k]
        self.refresh_lists()
        self.rebuild.emit()

    def _remove_disk(self, k: int):
        del self.s.disks[k]
        self.refresh_lists()
        self.rebuild.emit()


def _clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.deleteLater()
