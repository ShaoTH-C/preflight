from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6", reason="the desktop app is an optional extra")

# before the first QApplication
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QTextDocument  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from wakelab.app.controls import BodyItem, Controls, DiskItem, Settings  # noqa: E402
from wakelab.app.panel import _checks_html  # noqa: E402
from wakelab.app.viewport import _snap  # noqa: E402
from wakelab.app.window import MainWindow  # noqa: E402
from wakelab.cases import Run  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qt_app):
    w = MainWindow()
    yield w
    w.close()


def remove_buttons(card):
    return [w for w in card.findChildren(QPushButton) if w.text() == "remove"]


def test_a_body_cannot_be_dropped_outside_the_domain():
    assert _snap(26.0, 20.0) == 20.0
    assert _snap(-3.0, 30.0) == 0.0
    assert _snap(9.31, 30.0) == 9.25, "and it quantises the way the browser does"


def test_the_last_body_cannot_be_removed(qt_app):
    s = Settings()
    c = Controls(s)
    assert remove_buttons(c._body_card(0, s.bodies[0])) == []

    s.disks.append(DiskItem())
    assert len(remove_buttons(c._body_card(0, s.bodies[0]))) == 1, "a disc holds the case up"

    s.disks.clear()
    s.bodies.append(BodyItem())
    assert len(remove_buttons(c._body_card(0, s.bodies[0]))) == 1


def test_switching_the_displayed_field_keeps_the_run(window):
    loads = []
    window.load_case.connect(loads.append)
    window.controls.field.setCurrentIndex(2)
    assert window.settings.field == "pressure"
    assert loads == [], "the field is a repaint, not a new case"


def test_the_averaging_window_slider_reaches_the_solver(window):
    loads = []
    window.load_case.connect(loads.append)
    before = window.settings.t_stats
    slider = window.controls.t_stats.slider
    slider.setValue(slider.value() + 3)
    assert window.settings.t_stats != before
    assert loads, "the window lives in the spec, so moving it is a rebuild"
    assert loads[-1].time.t_stats_start == window.settings.t_stats


def test_a_wheel_notch_commits_like_a_drag(window):
    loads = []
    window.load_case.connect(loads.append)
    slider = window.controls.cells.slider
    slider.triggerAction(slider.SliderAction.SliderSingleStepAdd)
    assert loads, "the sidebar must not describe a case nobody is solving"


def test_a_captured_result_stops_growing():
    r = Run(Settings().spec(), sample_every=1)
    r.advance(40)
    early = r.result()
    n = len(early.series.t)
    r.advance(40)
    assert len(early.series.t) == n
    assert len(r.result().series.t) > n, "the run itself still advanced"


def test_a_threshold_with_a_less_than_sign_is_still_readable(qt_app):
    r = Run(Settings().spec(), sample_every=1)
    r.advance(2)
    checks = r.result().validity.checks
    doc = QTextDocument()
    doc.setHtml(_checks_html(checks))
    shown = doc.toPlainText()
    assert [c.id for c in checks if c.threshold not in shown] == []
