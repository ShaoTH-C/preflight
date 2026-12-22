from __future__ import annotations

import json
from html import escape

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QLabel, QPlainTextEdit, QSizePolicy, QVBoxLayout,
                               QWidget)

INK = QColor(51, 51, 51)
FAINT = QColor(150, 150, 158)
PAPER = QColor(247, 247, 249)
CD_COLOUR = QColor(26, 71, 148)
CL_COLOUR = QColor(176, 58, 46)
WINDOW = QColor(26, 71, 148, 28)

STATUS_COLOUR = {
    "OK": QColor(24, 122, 72),
    "MARGINAL": QColor(176, 122, 26),
    "UNVALIDATED": QColor(120, 84, 168),
    "INVALID": QColor(176, 40, 32),
}


def _num(v, places=4, dash="-"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return dash
    return f"{v:.{places}f}"


class Trace(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(130)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._t = np.zeros(0)
        self._cd = np.zeros(0)
        self._cl = np.zeros(0)
        self._window_start = None

    def set_series(self, t, cd, cl, window_start):
        self._t = np.asarray(t, dtype=float)
        self._cd = np.asarray(cd, dtype=float)
        self._cl = np.asarray(cl, dtype=float)
        self._window_start = window_start
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), PAPER)
        if self._t.size < 2:
            p.setPen(FAINT)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "no history yet")
            return

        pad = 6
        w, h = self.width() - 2 * pad, self.height() - 2 * pad
        t0, t1 = float(self._t[0]), float(self._t[-1])
        span = max(t1 - t0, 1e-9)
        both = np.concatenate([self._cd, self._cl])
        lo, hi = float(np.nanmin(both)), float(np.nanmax(both))
        if not np.isfinite(lo) or not np.isfinite(hi):
            return
        if hi - lo < 1e-9:
            lo, hi = lo - 0.5, hi + 0.5
        margin = 0.08 * (hi - lo)
        lo, hi = lo - margin, hi + margin

        def pt(t, v):
            return QPointF(pad + (t - t0) / span * w,
                           pad + (hi - v) / (hi - lo) * h)

        if self._window_start is not None and self._window_start < t1:
            x0 = pad + (max(self._window_start, t0) - t0) / span * w
            p.fillRect(int(x0), pad, int(pad + w - x0), h, WINDOW)

        if lo < 0 < hi:
            p.setPen(QPen(FAINT, 1, Qt.PenStyle.DashLine))
            y = pt(t0, 0.0).y()
            p.drawLine(QPointF(pad, y), QPointF(pad + w, y))

        for values, colour in ((self._cd, CD_COLOUR), (self._cl, CL_COLOUR)):
            poly = QPolygonF([pt(t, v) for t, v in zip(self._t, values) if np.isfinite(v)])
            p.setPen(QPen(colour, 1.4))
            p.drawPolyline(poly)


class Panel(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(4)

        self.state = self._block(lay, "Solver state")
        self.results = self._block(lay, "Coefficients")

        lay.addWidget(_heading("Validity"))
        self.verdict = QLabel("nothing has been solved yet")
        self.verdict.setProperty("role", "verdict")
        lay.addWidget(self.verdict)
        self.checks = QLabel()
        self.checks.setWordWrap(True)
        self.checks.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.checks)

        lay.addWidget(_heading("Force history"))
        self.trace = Trace()
        lay.addWidget(self.trace)
        self.trace_caption = QLabel()
        self.trace_caption.setProperty("role", "hint")
        lay.addWidget(self.trace_caption)

        lay.addWidget(_heading("Raw output"))
        self.raw = QPlainTextEdit()
        self.raw.setReadOnly(True)
        self.raw.setFont(QFont("Consolas", 9))
        self.raw.setMinimumHeight(120)
        lay.addWidget(self.raw, 1)

        self.last_result = None

    def _block(self, lay, title) -> QLabel:
        lay.addWidget(_heading(title))
        body = QLabel("-")
        body.setTextFormat(Qt.TextFormat.RichText)
        body.setWordWrap(True)
        lay.addWidget(body)
        return body

    def update_state(self, frame):
        self.state.setText(_table([
            ("t", f"{frame.t:.2f}"),
            ("steps", f"{frame.steps} at dt = {frame.dt:.4g}"),
            ("rate", f"{frame.rate:.0f} steps/s" if frame.rate else "-"),
            ("max CFL", _num(frame.max_cfl, 3)),
            ("max |div u|", f"{frame.max_div:.2e}"),
        ]))

    def update_result(self, result, spec, trace):
        self.last_result = result
        sc = result.scalars
        rows = [
            ("cd", f"{_num(sc.cd_mean)} ± {_num(sc.cd_rms)}"),
            ("cl", f"{_num(sc.cl_mean)} ± {_num(sc.cl_rms)}"),
            ("Strouhal", _num(sc.st, 4)),
        ]
        if sc.recirc_len is not None:
            rows.append(("recirculation", f"{_num(sc.recirc_len, 3)} d"))
        if sc.per_body:
            for k, b in enumerate(sc.per_body):
                rows.append((f"body {k + 1} cd",
                             f"{_num(b.cd_mean)} over {b.ref} h_ref {b.h_ref:.3g} d"))
        self.results.setText(_table(rows))

        v = result.validity
        colour = STATUS_COLOUR.get(v.verdict, INK).name()
        self.verdict.setText(
            f'<b style="color:{colour}">{v.verdict}</b> - the worst of '
            f'{len(v.checks)} checks')
        self.checks.setText(_checks_html(v.checks))

        if trace is not None:
            t, cd, cl = trace
            self.trace.set_series(t, cd, cl, spec.time.t_stats_start)
            n = int(np.sum(np.asarray(t) >= spec.time.t_stats_start)) if t else 0
            self.trace_caption.setText(
                f"cd in blue, cl in red. {n} of {len(t)} samples are in the shaded "
                f"averaging window, which opens at t = {spec.time.t_stats_start:g}.")

        self.raw.setPlainText(json.dumps(result.to_dict(), indent=2))

    def note(self, text: str):
        self.verdict.setText(text)


def _heading(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setProperty("role", "heading")
    return lab


def _table(rows) -> str:
    cells = "".join(
        f'<tr><td style="padding-right:14px;color:#666">{k}</td>'
        f'<td><b>{v}</b></td></tr>' for k, v in rows)
    return f"<table>{cells}</table>"


def _checks_html(checks) -> str:
    out = []
    for c in checks:
        colour = STATUS_COLOUR.get(c.status, INK).name()
        measured = "" if c.measured is None else f" measured {c.measured:.4g},"
        ref = f' <span style="color:#999">{escape(c.ref)}</span>' if c.ref else ""
        out.append(
            f'<div style="margin-bottom:5px">'
            f'<b style="color:{colour}">{c.status}</b> '
            f'<b>{c.id}</b> -{measured} against {escape(c.threshold)}<br>'
            f'<span style="color:#555">{escape(c.note)}</span>{ref}</div>')
    return "".join(out)
