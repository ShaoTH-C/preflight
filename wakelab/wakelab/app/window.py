from __future__ import annotations

import csv
import json
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QScrollArea, QSplitter, QVBoxLayout,
                               QWidget)

from wakelab.app.controls import Controls, Settings
from wakelab.app.panel import Panel
from wakelab.app.viewport import Viewport
from wakelab.app.worker import Worker

STYLE = """
QWidget { background: #f7f7f9; color: #333; font-size: 12px; }
QLabel[role="group"] { font-weight: 600; margin-top: 8px; }
QLabel[role="heading"] { font-weight: 600; margin-top: 8px; }
QLabel[role="knob"] { color: #555; }
QLabel[role="hint"] { color: #777; }
QLabel[role="verdict"] { margin-bottom: 4px; }
QFrame[role="card"] { border: 1px solid #dcdce2; border-radius: 4px; }
QLabel[role="card-title"] { font-weight: 600; }
QPushButton { padding: 4px 10px; border: 1px solid #c9c9d2; border-radius: 3px; }
QPushButton:hover { background: #eeeef2; }
QPlainTextEdit { border: 1px solid #dcdce2; background: #fff; }
"""


class MainWindow(QMainWindow):
    load_case = Signal(object)
    set_running = Signal(bool)
    set_field = Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("wakelab")
        self.resize(1500, 900)
        self.settings = Settings()
        self.running = False

        self.controls = Controls(self.settings)
        self.viewport = Viewport()
        self.panel = Panel()

        self.legend = QLabel("")
        self.legend.setProperty("role", "hint")
        self.status = QLabel("idle")
        self.status.setProperty("role", "hint")

        middle = QWidget()
        mid = QVBoxLayout(middle)
        mid.setContentsMargins(10, 10, 10, 10)
        mid.addWidget(self.viewport, 1)
        mid.addWidget(self.legend)
        mid.addWidget(self.status)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(_Column(self.controls))
        splitter.addWidget(middle)
        splitter.addWidget(_Column(self.panel))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([360, 640, 500])
        self.setCentralWidget(splitter)
        self.setStyleSheet(STYLE)

        self._menu()
        self._thread = QThread(self)
        self.worker = Worker()
        self.worker.moveToThread(self._thread)
        self.worker.frame.connect(self.on_frame)
        self.worker.failed.connect(self.on_failed)
        self.load_case.connect(self.worker.load)
        self.set_running.connect(self.worker.set_running)
        self.set_field.connect(self.worker.set_field)
        self._thread.start()

        self.controls.rebuild.connect(self.rebuild)
        self.controls.redraw.connect(self.redraw)
        self.controls.command.connect(self.on_command)
        self.viewport.moved.connect(self.controls.body_moved)

        self.rebuild()

    def _menu(self):
        f = self.menuBar().addMenu("&File")
        f.addAction("Save result as .json", self.save_json)
        f.addAction("Save force history as .csv", self.save_csv)
        f.addSeparator()
        f.addAction("Quit", self.close)

    def save_json(self):
        result = self.panel.last_result
        if result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save result", "wakelab.json",
                                              "JSON (*.json)")
        if path:
            Path(path).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    def save_csv(self):
        result = self.panel.last_result
        if result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save force history", "wakelab.csv",
                                              "CSV (*.csv)")
        if not path:
            return
        s = result.series
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "cd", "cl", "div_max"])
            for row in zip(s.t, s.cd, s.cl, s.div_max):
                w.writerow(row)

    def rebuild(self):
        # Stop first, the worker may still be writing the old arrays
        was = self.running
        self._set_running(False)
        spec = self.settings.spec()
        self.viewport.set_spec(spec)
        self.load_case.emit(spec)
        if was:
            self._set_running(True)

    def redraw(self):
        self.set_field.emit(self.settings.field)
        if self.panel.last_result is not None:
            self.rebuild_window_only()

    def rebuild_window_only(self):
        self.rebuild()

    def on_command(self, cmd: str):
        if cmd == "toggle":
            self._set_running(not self.running)
        elif cmd == "reset":
            self.rebuild()

    def _set_running(self, on: bool):
        self.running = on
        self.controls.set_running(on)
        self.set_running.emit(on)

    def on_frame(self, frame):
        self.viewport.set_image(frame.image)
        self.panel.update_state(frame)
        unit = {"vorticity": "1/t", "speed": "u", "pressure": "p"}[frame.field]
        sign = "±" if frame.field != "speed" else "0 to "
        self.legend.setText(f"{frame.field}, {sign}{frame.span:.3g} {unit}")
        if frame.done and self.running:
            self._set_running(False)
        self.status.setText(
            "converged and stopped" if frame.done else
            ("running" if self.running else "paused"))
        if frame.result is not None:
            self.panel.update_result(frame.result, self.settings.spec(), frame.trace)

    def on_failed(self, why: str):
        self._set_running(False)
        self.status.setText("refused")
        self.panel.note(f"the solver refused this case: {why}")
        QMessageBox.warning(self, "wakelab", why)

    def closeEvent(self, event):
        self.set_running.emit(False)
        self._thread.quit()
        self._thread.wait(2000)
        super().closeEvent(event)


class _Column(QScrollArea):
    # setWidgetResizable alone clips long rich text at the right edge

    def __init__(self, inner: QWidget):
        super().__init__()
        self.setWidget(inner)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.widget().setFixedWidth(self.viewport().width())
