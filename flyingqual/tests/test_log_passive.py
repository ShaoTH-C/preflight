from __future__ import annotations

import numpy as np
import pytest

from flyingqual.log.contract import Unavailable
from flyingqual.log.passive import (
    _accel_scale,
    _block_average,
    _wilson,
    detect_turn_entries,
    fit_roll_mode,
    saturation_stats,
    tracking_error,
    trim_vs_airspeed,
    turn_coordination,
)
from flyingqual.log.read import from_columns
from flyingqual.log.resample import resample, stick_units
from flyingqual.log.synth import planted_longitudinal, synth_log


@pytest.fixture(scope="module")
def flown():
    return synth_log(planted_longitudinal(), duration_s=90.0, seed=1)


@pytest.mark.parametrize("values,expected", [
    (np.linspace(1100.0, 1900.0, 500), "pwm_us"),
    (np.linspace(1480.0, 1520.0, 500), "pwm_us"),
    (np.linspace(-0.8, 0.8, 500), "normalised"),
    (np.linspace(-1.4, 1.4, 500), "normalised"),
    (np.linspace(-1800.0, 4500.0, 500), "centideg"),
    (np.linspace(200.0, 4500.0, 500), "centideg"),
])
def test_units_are_detected_from_the_data(values, expected):
    got = stick_units(values)
    assert got is not None and got[0] == expected


@pytest.mark.parametrize("values", [
    np.full(500, 1500.0),               # stuck servo
    np.zeros(500),
    np.linspace(5.0, 95.0, 500),        # percent
    np.linspace(-30.0, 30.0, 500),      # degrees
    np.r_[0.0, np.linspace(1100.0, 1900.0, 499)],
    np.array([1500.0]),
    np.array([]),
])
def test_a_channel_whose_units_cannot_be_established_is_refused(values):
    assert stick_units(values) is None


def test_nans_do_not_defeat_unit_detection():
    values = np.r_[np.linspace(1100.0, 1900.0, 499), np.nan]
    assert stick_units(values)[0] == "pwm_us"


def _wilson_reference(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


@pytest.mark.parametrize("k,n", [(0, 10), (10, 10), (1, 1), (0, 1), (3, 100), (50, 100),
                                 (1, 900)])
def test_wilson_matches_the_closed_form(k, n):
    assert _wilson(k, n) == pytest.approx(
        tuple(np.clip(_wilson_reference(k, n), 0.0, 1.0)), abs=1e-12)


def test_wilson_has_width_at_zero_successes():
    lo, hi = _wilson(0, 900)
    assert lo == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < hi < 0.01


def test_wilson_declines_with_no_samples():
    assert all(np.isnan(x) for x in _wilson(0, 0))


def test_block_averaging_collapses_correlated_samples():
    t = np.arange(0.0, 20.0, 0.1)
    out = _block_average(t, {"x": np.ones_like(t) * 3.0, "y": t}, 2.0)
    assert len(out["x"]) == 10
    assert np.allclose(out["x"], 3.0)
    assert out["y"][0] < out["y"][-1]


def test_block_averaging_refuses_when_there_are_too_few_blocks():
    t = np.arange(0.0, 3.0, 0.1)
    assert _block_average(t, {"x": t}, 2.0) is None
    assert _block_average(np.array([0.0]), {"x": np.array([1.0])}, 2.0) is None


def test_trim_curve_refuses_when_the_speed_never_varied(flown):
    out = trim_vs_airspeed(flown)
    assert isinstance(out, Unavailable)
    assert "airspeed" in out.reason
    assert out.what_would_fix_it


def test_tracking_error_refuses_without_an_autopilot_demand(flown):
    out = tracking_error(flown)
    assert isinstance(out, Unavailable)
    assert "demand" in out.reason or "commanded" in out.reason


def test_turn_coordination_refuses_without_lateral_acceleration(flown):
    out = turn_coordination(flown)
    assert isinstance(out, Unavailable)
    assert "AccY" in out.reason or "lateral" in out.reason


@pytest.mark.parametrize("accz,expect", [
    (np.full(500, -9.80665), (9.80665, "m/s2")),
    (np.full(500, -10.8), (9.80665, "m/s2")),         # 25 deg bank
    (np.full(500, -19.6), (9.80665, "m/s2")),         # 2 g pull
    (np.full(500, -1.0), (1.0, "g")),
    (np.full(500, -2.0), (1.0, "g")),
])
def test_the_accelerometer_scale_is_read_off_gravity(accz, expect):
    log = _log_with_accel(accz)
    assert _accel_scale(log) == expect


@pytest.mark.parametrize("accz", [
    np.full(500, 3.0),          # between the two bands
    np.full(500, 0.05),
    np.full(500, 400.0),
])
def test_an_accelerometer_scale_that_cannot_be_established_is_refused(accz):
    assert _accel_scale(_log_with_accel(accz)) is None


def test_the_scale_is_refused_when_there_is_no_vertical_axis():
    log = _log_with_accel(np.full(500, -9.80665))
    del log.channels["IMU"].data["AccZ"]
    assert _accel_scale(log) is None
    out = turn_coordination(log)
    assert isinstance(out, Unavailable)
    assert "units" in out.reason and "AccZ" in out.what_would_fix_it


def test_a_missing_vertical_axis_never_falls_back_to_guessing_from_accy():
    log = _log_with_accel(np.full(500, -9.80665))
    del log.channels["IMU"].data["AccZ"]
    imu = log.channels["IMU"]
    imu.data["AccY"] = imu.data["AccY"] * 20.0
    assert np.percentile(np.abs(imu.data["AccY"]), 95) > 3.0, (
        "this is the input the old heuristic would have called m/s^2")

    out = turn_coordination(log)
    assert isinstance(out, Unavailable)
    assert "AccZ" in out.what_would_fix_it


def _log_with_accel(accz: np.ndarray):
    from flyingqual.log.synth import planted_lateral, synth_log_lateral

    log = synth_log_lateral(planted_lateral(), duration_s=60.0, input_kind="turn", seed=1)
    imu = log.channels["IMU"]
    imu.data["AccZ"] = np.resize(accz, len(imu.t))
    return log


def test_roll_mode_refuses_without_aileron_steps(flown):
    out = fit_roll_mode(flown)
    assert isinstance(out, Unavailable)
    assert "aileron" in out.reason
    assert "doublet" in out.what_would_fix_it or "roll" in out.what_would_fix_it


def test_no_turn_entries_in_a_wings_level_log(flown):
    assert detect_turn_entries(flown) == []


def test_saturation_is_reported_where_the_units_are_known(flown):
    out = saturation_stats(flown)
    assert not isinstance(out, Unavailable)
    assert out.units == "normalised"
    assert set(out.per_surface) >= {"Ail", "Elev", "Rudd"}
    for name, est in out.per_surface.items():
        assert 0.0 <= est.value <= 1.0, name
        assert est.sigma >= 0.0


def test_saturation_reports_a_surface_that_really_is_on_its_stop():
    log = synth_log(planted_longitudinal(), duration_s=60.0, seed=2)
    aetr = log.channels["AETR"]
    aetr.data["Elev"] = np.full(len(aetr.t), 1.0)
    aetr.data["Ail"] = np.linspace(-0.5, 0.5, len(aetr.t))
    out = saturation_stats(log)
    assert out.per_surface["Elev"].value > 0.9
    assert out.per_surface["Ail"].value < 0.1
    worst = out.worst()
    assert worst is not None and worst[0] == "Elev"


@pytest.fixture
def arduplane():
    # a minute parked with the elevator on its stop, then three steady legs
    t = np.arange(0.0, 240.0, 0.1)
    parked = t < 60.0
    v = np.select([parked, t < 120.0, t < 180.0], [0.0, 16.0, 20.0], 25.0)
    noise = np.random.default_rng(3).normal(0.0, 10.0, len(t))
    pitch = 5.0 * np.sin(0.5 * t)
    return from_columns({
        "ATT": (t, {"Roll": np.zeros_like(t), "Pitch": pitch,
                    "DesPitch": pitch + np.where(parked, 9.0, 2.0)}),
        "IMU": (t, {"GyrY": np.zeros_like(t)}),
        "CTUN": (t, {"As": v}),
        "AETR": (t, {"Ail": 300.0 * np.sin(t),
                     "Elev": np.where(parked, 4500.0, 900.0 - 50.0 * (v - 20.0) + noise),
                     "Rudd": np.zeros_like(t),
                     "Thr": np.where(parked, 0.0, 55.0)}),
    })


def test_the_trim_curve_ignores_the_time_on_the_ground(arduplane):
    out = trim_vs_airspeed(arduplane)
    assert out.units == "centideg"
    assert out.airspeed_range == pytest.approx((16.0, 25.0))
    assert out.slope.value == pytest.approx(-50.0, abs=1.0)
    assert out.r_squared > 0.99


def test_saturation_counts_flight_time_on_the_arduplane_scale(arduplane):
    aetr = arduplane.channels["AETR"]
    aetr.data["Rudd"] = np.where(aetr.t >= 222.0, -4500.0, 0.0)
    aetr.data["Thr"] = np.where(aetr.t >= 204.0, 100.0, aetr.data["Thr"])
    out = saturation_stats(arduplane)
    assert out.units == "centideg"
    assert out.limits["Thr"] == (0.0, 100.0)
    assert {k: round(e.value, 3) for k, e in out.per_surface.items()} == {
        "Ail": 0.0, "Elev": 0.0, "Rudd": 0.1, "Thr": 0.2}
    assert "25% of the log is on the ground and left out" in out.notes


def test_a_throttle_on_another_scale_is_skipped(flown):
    log = synth_log(planted_longitudinal(), duration_s=60.0, seed=2)
    log.channels["AETR"].data["Thr"] = np.full(len(log.channels["AETR"].t), 60.0)
    out = saturation_stats(log)
    assert out.units == "normalised" and "Thr" not in out.per_surface


def test_tracking_ignores_the_time_on_the_ground(arduplane):
    assert tracking_error(arduplane).rms.value == pytest.approx(2.0, abs=0.01)


def test_the_arduplane_scale_is_known_and_other_scales_are_questioned(arduplane):
    assert not [n for n in resample(arduplane).notes if "stick" in n]
    aetr = arduplane.channels["AETR"]
    aetr.data["Elev"] = 1500.0 + aetr.data["Elev"] / 9.0
    assert [n for n in resample(arduplane).notes if "not from ArduPlane" in n]


def test_an_empty_log_refuses_everywhere_rather_than_raising():
    from flyingqual.log.synth import FlightLog

    empty = FlightLog(channels={}, source="empty")
    for fn in (trim_vs_airspeed, saturation_stats, tracking_error, turn_coordination,
               fit_roll_mode):
        out = fn(empty)
        assert isinstance(out, Unavailable) or not out
    assert detect_turn_entries(empty) == []


def test_the_spiral_refuses_by_construction_and_says_what_is_missing(flown):
    from flyingqual.log.passive import fit_spiral

    out = fit_spiral(flown)
    assert isinstance(out, Unavailable)
    assert out.metric == "T2_s"
    assert "no spiral estimator" in out.reason
    assert "--axis lat" in out.what_would_fix_it
