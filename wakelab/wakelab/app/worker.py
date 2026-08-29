# Only this thread touches solver arrays

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from contract.contracts import CaseSpec, Result
from wakelab.app import fields
from wakelab.cases import Run

# By time, a fixed step count blocks Stop for 25 s at 1920x1280
BATCH_MS = 120
MIN_BATCH, MAX_BATCH = 1, 256

# Seconds between full Results
ASSESS_EVERY = 0.5


@dataclass
class Frame:
    image: np.ndarray  # (ny, nx, 3) uint8, row 0 at the top
    span: float
    field: str
    t: float
    steps: int
    dt: float
    max_cfl: float
    max_div: float
    rate: float  # steps per second
    done: bool
    result: Result | None = None
    trace: tuple[list, list, list] | None = None  # (t, cd, cl)


class Worker(QObject):
    frame = Signal(object)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.run: Run | None = None
        self.spec: CaseSpec | None = None
        self._running = False
        self._field = "vorticity"
        self._range = fields.Range()
        self._last_assess = 0.0
        self._rate = 0.0
        self._batch = 8

    @Slot(object)
    def load(self, spec: CaseSpec):
        self._running = False
        try:
            self.run = Run(spec, sample_every=1)
        except Exception as exc:
            self.run = None
            self.failed.emit(str(exc))
            return
        self.spec = spec
        self._range.reset()
        self._last_assess = 0.0
        self._rate = 0.0
        self.emit_frame(force_result=True)

    @Slot(str)
    def set_field(self, name: str):
        self._field = name
        self._range.reset()
        if self.run is not None and not self._running:
            self.emit_frame(force_result=False)

    @Slot(bool)
    def set_running(self, on: bool):
        self._running = on and self.run is not None and not self.run.done
        if self._running:
            self.tick()

    @Slot()
    def tick(self):
        if not self._running or self.run is None:
            return
        t0 = time.perf_counter()
        taken = self._batch
        more = self.run.advance(taken)
        elapsed = time.perf_counter() - t0
        if elapsed > 0:
            rate = taken / elapsed
            self._rate = rate if self._rate == 0.0 else 0.8 * self._rate + 0.2 * rate
            want = max(MIN_BATCH, min(MAX_BATCH, round(self._rate * BATCH_MS / 1000)))
            self._batch = want
        if not more:
            self._running = False
        self.emit_frame(force_result=not more)
        if self._running:
            # queued, so a stop can land between batches
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self.tick)

    def emit_frame(self, *, force_result: bool):
        run = self.run
        if run is None:
            return
        s = run.solver
        img, span = fields.image(s, self._field, self._range)
        now = time.perf_counter()
        want = force_result or (now - self._last_assess) >= ASSESS_EVERY
        result = None
        trace = None
        if want:
            self._last_assess = now
            result = run.result()
            trace = (list(run.ts), list(run.cds), list(run.cls))
        self.frame.emit(Frame(
            image=img, span=span, field=self._field,
            t=s.t, steps=s.step_count, dt=s.dt,
            max_cfl=s.max_cfl, max_div=s.max_div,
            rate=self._rate, done=run.done,
            result=result, trace=trace,
        ))
