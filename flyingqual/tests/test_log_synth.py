from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import least_squares

from flyingqual.log.contract import Unavailable
from flyingqual.log.passive import (
    _common_grid,
    _on_grid,
    detect_turn_entries,
    fit_roll_mode,
    saturation_stats,
    tracking_error,
    trim_vs_airspeed,
    turn_coordination,
)
from flyingqual.log.resample import estimate_time_offset, resample
from flyingqual.log.synth import (
    planted_lateral,
    planted_longitudinal,
    synth_log,
    synth_log_lateral,
)

WN_DR, ZETA_DR = 2.5, 0.15

# over seeds 0-4 wn is -0.52 to +0.39% off, zeta -3.1 to +1.7%
DR_WN_TOL, DR_ZETA_TOL = 0.02, 0.08


@pytest.fixture(scope="module")
def lat():
    return planted_lateral()


@pytest.fixture(scope="module")
def turn(lat):
    return synth_log_lateral(lat, duration_s=180.0, input_kind="turn", seed=1)


def test_a_clock_offset_moves_timestamps_and_leaves_content_alone():
    base = synth_log(planted_longitudinal(), duration_s=40.0, seed=1)
    skew = synth_log(planted_longitudinal(), duration_s=40.0, seed=1,
                     clock_offsets={"IMU": 0.040})
    a, b = base.channels["IMU"], skew.channels["IMU"]
    assert np.allclose(b.t - a.t, 0.040)
    for field in a.data:
        assert np.array_equal(a.data[field], b.data[field]), field
    assert skew.truth["clock_offsets"] == {"IMU": 0.040}
    assert base.truth["clock_offsets"] == {}


def test_a_clock_offset_on_a_channel_that_is_not_there_is_refused():
    with pytest.raises(ValueError, match="GPS"):
        synth_log(planted_longitudinal(), duration_s=20.0, clock_offsets={"GPS": 0.01})


def test_an_honestly_staggered_log_reads_as_no_skew():
    got = estimate_time_offset(synth_log(planted_longitudinal(), duration_s=90.0, seed=1))
    assert got.trustworthy
    assert got.correlation > 0.9
    assert got.offset_s == pytest.approx(-0.0015, abs=0.0015)


@pytest.mark.parametrize("planted_ms", [-80.0, -40.0, -25.0, 15.0, 40.0, 60.0])
def test_a_planted_clock_skew_is_recovered(planted_ms):
    log = synth_log(planted_longitudinal(), duration_s=90.0, seed=1,
                    clock_offsets={"IMU": planted_ms / 1000.0})
    got = estimate_time_offset(log)
    assert got.trustworthy
    assert 1000.0 * got.offset_s == pytest.approx(planted_ms, abs=4.0)


def test_a_planted_skew_over_a_quarter_sample_is_called_out_in_the_note():
    got = estimate_time_offset(synth_log(planted_longitudinal(), duration_s=90.0, seed=1,
                                         clock_offsets={"IMU": 0.040}))
    assert "one of the" in got.note and "clocks is wrong" in got.note


def test_the_quiet_log_refuses_to_time_anything():
    got = estimate_time_offset(synth_log(planted_longitudinal(), duration_s=90.0,
                                         input_kind="quiet", seed=1))
    assert not got.trustworthy
    assert got.correlation < 0.5
    assert "too quiet" in got.note


def test_a_skewed_log_still_resamples_over_the_overlap():
    rl = resample(synth_log(planted_longitudinal(), duration_s=60.0, seed=1,
                            clock_offsets={"IMU": 0.040}))
    assert rl.t.size > 0
    assert rl.has("q_rad_s", "theta_rad")


@pytest.mark.parametrize("wn,zeta,tau,lam", [
    (2.5, 0.15, 0.5, -0.02),
    (2.0, 0.10, 0.6, 0.03),
    (3.2, 0.30, 0.35, 0.05),
    (1.8, 0.08, 1.0, -0.005),
])
def test_the_planted_lateral_roots_are_the_ones_requested(wn, zeta, tau, lam):
    sys = planted_lateral(wn_dr=wn, zeta_dr=zeta, tau_roll_s=tau,
                          lambda_spiral_per_s=lam)
    w = sys.eig()
    osc = sorted(x for x in w if abs(x.imag) > 1e-9)
    real = sorted(x.real for x in w if abs(x.imag) < 1e-9)
    assert len(osc) == 2 and len(real) == 2
    dr = osc[-1]
    assert abs(dr) == pytest.approx(wn, rel=1e-9)
    assert -dr.real / abs(dr) == pytest.approx(zeta, rel=1e-9)
    assert -1.0 / real[0] == pytest.approx(tau, rel=1e-9)
    assert real[1] == pytest.approx(lam, rel=1e-9)


def test_the_spiral_sign_convention_is_positive_for_divergent():
    divergent = planted_lateral(lambda_spiral_per_s=0.03)
    assert max(w.real for w in divergent.eig()) == pytest.approx(0.03, rel=1e-9)
    assert not divergent.is_stable()
    assert planted_lateral(lambda_spiral_per_s=-0.03).is_stable()


def test_the_planted_lateral_modes_live_in_the_states_they_are_named_for(lat):
    _, V = np.linalg.eig(lat.A)
    W = np.linalg.inv(V)
    part = np.abs(V.T * W)
    part = part / part.sum(axis=1, keepdims=True)
    w = np.linalg.eigvals(lat.A)

    def share(lam, states):
        k = int(np.argmin(np.abs(w - lam)))
        return sum(part[k, i] for i in states)

    osc = [x for x in w if x.imag > 1e-9][0]
    real = sorted(x.real for x in w if abs(x.imag) < 1e-9)
    assert share(osc, (0, 2)) > 0.90, "Dutch roll belongs in (v, r)"
    assert share(real[0], (1,)) > 0.90, "roll belongs in p"
    assert share(real[1], (3,)) > 0.90, "spiral belongs in phi"


def test_the_phi_row_is_the_kinematic_identity(lat):
    assert np.array_equal(lat.A[3], np.array([0.0, 1.0, 0.0, 0.0]))


def test_the_control_matrix_puts_aileron_on_roll_and_rudder_on_yaw(lat):
    assert lat.input_names == ("aileron", "rudder")
    assert abs(lat.B[1, 0]) > 4.0 * abs(lat.B[2, 0]), "aileron is mainly a rolling moment"
    assert abs(lat.B[2, 1]) > abs(lat.B[1, 1]), "rudder is mainly a yawing moment"
    assert lat.B[3, 0] == 0.0 and lat.B[3, 1] == 0.0, "no control enters the phi identity"


def test_roots_that_this_structure_cannot_reach_raise():
    with pytest.raises(RuntimeError):
        planted_lateral(wn_dr=0.005, zeta_dr=0.9, tau_roll_s=0.5,
                        lambda_spiral_per_s=-0.02)


def test_the_lateral_log_carries_the_channels_the_passive_tier_needs(turn):
    assert set(turn.channels) == {"ATT", "IMU", "AETR", "CTUN"}
    assert "DesRoll" in turn.channels["ATT"].data
    assert "AccY" in turn.channels["IMU"].data
    assert turn.truth["axis"] == "lateral"
    ail = turn.channels["AETR"].data["Ail"]
    assert np.max(np.abs(ail)) <= 1.0, "AETR is the normalised scale, not PWM"
    assert saturation_stats(turn).units == "normalised"


def test_the_turn_log_stays_inside_the_small_angle_range(turn):
    bank = turn.channels["ATT"].data["Roll"]
    assert 15.0 < bank.max() < 30.0
    assert bank.min() > -25.0


def test_an_uncorrected_divergent_spiral_is_refused_rather_than_logged():
    with pytest.raises(RuntimeError, match="small-angle"):
        synth_log_lateral(planted_lateral(lambda_spiral_per_s=0.02), duration_s=200.0,
                          input_kind="turn", seed=1)


def test_the_turn_log_produces_the_aileron_steps_the_roll_mode_needs(turn):
    entries = detect_turn_entries(turn)
    assert len(entries) >= 10
    for e in entries:
        assert e.duration_s == pytest.approx(4.0, abs=0.2)
        assert abs(e.step) > 0.0
        assert e.peak_rate_deg_s > 2.0


def test_the_roll_mode_fit_is_biased_by_its_own_first_order_model():
    for tau_true, expect in ((0.35, -0.265), (0.5, -0.169), (0.8, -0.137)):
        sys = planted_lateral(tau_roll_s=tau_true)
        log = synth_log_lateral(sys, duration_s=180.0, input_kind="turn", seed=1)
        got = fit_roll_mode(log)
        assert not isinstance(got, Unavailable), got
        assert got.n_segments >= 10
        rel = (got.tau.value - tau_true) / tau_true
        assert rel == pytest.approx(expect, abs=0.04), f"tau {tau_true}"
        assert got.coverage_verified is False, (
            "a one-sided bias this size must be flagged, whatever the interval says")
        assert any("lower bound" in n for n in got.notes)
        assert got.tau.sigma >= 0.15 * got.tau.value * 0.999, "the model-error floor binds"
        assert _first_order_bias(sys) == pytest.approx(rel, abs=0.03), (
            "the log-path answer must keep tracking the exact-step-response answer, which is "
            "what attributes the bias to the model rather than to the estimator")


def _first_order_bias(sys) -> float:
    dt, span = 0.002, 4.0
    n, m = 4, 2
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = sys.A, sys.B
    Md = expm(M * dt)
    Ad, Bd = Md[:n, :n], Md[:n, n:]
    N = int(span / dt)
    x = np.zeros((N, n))
    u = np.array([0.0157, 0.0157 * 0.5 * (-sys.B[2, 0] / sys.B[2, 1])])
    for k in range(1, N):
        x[k] = Ad @ x[k - 1] + Bd @ u
    t = np.arange(N) * dt
    p = np.degrees(x[:, 1])

    def resid(par):
        pss, tau, p0, ts = par
        te = np.maximum(t - ts, 0.0)
        return p - (p0 + (pss - p0) * (1.0 - np.exp(-te / max(tau, 1e-3))))

    out = least_squares(resid, [p[-1], 0.3, p[0], 0.15],
                        bounds=([-500, 0.02, -500, 0.0], [500, 5.0, 500, 2.0]),
                        max_nfev=4000)
    tau_true = -1.0 / sorted(w.real for w in sys.eig() if abs(w.imag) < 1e-9)[0]
    return float((out.x[1] - tau_true) / tau_true)


def test_turn_coordination_reports_g_that_really_is_g():
    log = synth_log_lateral(planted_lateral(), duration_s=180.0, input_kind="turn", seed=1)
    ay = log.channels["IMU"].data["AccY"]
    assert np.percentile(np.abs(ay), 95) < 3.0, "the old guess would have called this g"
    assert np.max(np.abs(ay)) < 2.5, "and no |AccY| threshold could have told it otherwise"

    got = turn_coordination(log)
    assert not isinstance(got, Unavailable), got
    assert got.n > 200
    assert got.unit == "g lateral"
    assert 0.01 < got.value < 0.05, "a mild slip, in g, not m/s^2 wearing a g label"
    assert "AccZ" in got.method

    grid = _common_grid(log, 10.0)
    roll = _on_grid(log, grid, "ATT", "Roll")
    a = _on_grid(log, grid, "IMU", "AccY")
    banked = np.isfinite(a) & np.isfinite(roll) & (np.abs(roll) >= 12.0)
    raw = float(np.sqrt(np.mean(a[banked] ** 2)))
    assert got.value == pytest.approx(raw / 9.80665, rel=1e-6), (
        "the RMS arithmetic was never wrong; the divisor was")


def test_tracking_error_runs_against_the_autopilot_roll_demand(turn):
    got = tracking_error(turn, axis="roll")
    assert not isinstance(got, Unavailable), got
    assert got.bin_by == "bank"
    assert len(got.bins) >= 3
    assert 5.0 < got.rms.value < 20.0
    assert got.bias.value > 0.0, "an uncorrected response lags the demand"
    assert all(b.value > 0.0 for b in got.bins.values())


def test_the_pitch_axis_still_refuses_on_a_lateral_log(turn):
    assert isinstance(tracking_error(turn, axis="pitch"), Unavailable)
    out = trim_vs_airspeed(turn)
    assert isinstance(out, Unavailable) and "airspeed" in out.reason


def test_a_quiet_lateral_log_refuses_everywhere(lat):
    quiet = synth_log_lateral(lat, duration_s=90.0, input_kind="quiet", seed=1)
    assert detect_turn_entries(quiet) == []
    for fn in (fit_roll_mode, turn_coordination):
        assert isinstance(fn(quiet), Unavailable)
    assert isinstance(tracking_error(quiet, axis="roll"), Unavailable)


@pytest.mark.parametrize("seed", [1, 2])
def test_the_planted_dutch_roll_is_recovered_from_a_rudder_doublet_log(lat, seed):
    from flyingqual.log.freefit import fit_dutch_roll

    log = synth_log_lateral(lat, duration_s=180.0, input_kind="rudder", seed=seed)
    got = fit_dutch_roll(log)
    assert not isinstance(got, Unavailable), got
    assert got.wn.value == pytest.approx(WN_DR, rel=DR_WN_TOL)
    assert got.zeta.value == pytest.approx(ZETA_DR, rel=DR_ZETA_TOL)
    assert abs(got.wn.value - WN_DR) <= 2.0 * got.wn.sigma, "the interval must cover"
    assert abs(got.zeta.value - ZETA_DR) <= 2.0 * got.zeta.sigma, "the interval must cover"
    assert got.coverage_verified is True
    assert got.fit_quality > 0.95
    assert "p/r cross-checked" in " ".join(got.notes)


def test_a_lightly_damped_dutch_roll_refuses_because_the_ring_gate_is_relative(lat):
    from flyingqual.log.freefit import fit_dutch_roll

    light = planted_lateral(zeta_dr=0.10)
    log = synth_log_lateral(light, duration_s=180.0, input_kind="rudder", seed=2)
    got = fit_dutch_roll(log)
    assert isinstance(got, Unavailable)
    assert "quiet sticks" in got.reason


def test_the_rudder_doublet_log_leaves_the_wings_roughly_level(lat):
    log = synth_log_lateral(lat, duration_s=180.0, input_kind="rudder", seed=2)
    assert np.max(np.abs(log.channels["ATT"].data["Roll"])) < 15.0
    assert np.all(log.channels["AETR"].data["Ail"] == 0.0)
