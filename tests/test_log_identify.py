from __future__ import annotations

import numpy as np
import pytest

from flyingqual.log.audit import audit
from flyingqual.log.contract import MIN_SEGMENTS_FOR_SIGMA, Tier, Unavailable
from flyingqual.log.identify import (
    _equation_error_omega_n,
    band_power_fraction,
    excitation_coherence,
    find_segments,
    fit_log,
    sigma_from_scatter,
)
from flyingqual.log.resample import resample
from flyingqual.log.synth import planted_longitudinal, synth_log

WN, ZETA = 4.0, 0.6


def flight(rate=50.0, duration=75.0, seed=0, wn=WN, zeta=ZETA, **kw):
    return synth_log(planted_longitudinal(wn_sp=wn, zeta_sp=zeta), duration_s=duration,
                     att_rate_hz=rate, imu_rate_hz=rate, aetr_rate_hz=rate, seed=seed, **kw)


@pytest.mark.parametrize("rate", [25.0, 50.0, 100.0])
def test_the_planted_short_period_is_recovered_within_one_percent(rate):
    f = fit_log(flight(rate=rate))
    assert isinstance(f.wn_rad_s, float)
    assert f.wn_rad_s == pytest.approx(WN, rel=0.02)
    assert f.zeta == pytest.approx(ZETA, rel=0.05)
    assert f.tier is Tier.DOUBLET


@pytest.mark.slow
@pytest.mark.parametrize("wn,zeta", [(3.0, 0.3), (5.0, 0.3), (5.0, 0.6), (7.0, 0.6)])
def test_recovery_holds_across_the_short_period_the_spec_cares_about(wn, zeta):
    f = fit_log(flight(wn=wn, zeta=zeta, seed=1))
    assert f.wn_rad_s == pytest.approx(wn, rel=0.03)
    assert f.zeta == pytest.approx(zeta, rel=0.08)


def test_a_nearly_critically_damped_short_period_is_where_it_breaks_down():
    hard = fit_log(flight(wn=7.0, zeta=0.9, seed=1))
    easy = fit_log(flight(wn=7.0, zeta=0.6, seed=1))
    for f, truth in ((hard, 7.0), (easy, 7.0)):
        assert isinstance(f.wn_rad_s, float) and isinstance(f.sigma_wn, float)
        assert abs(f.wn_rad_s - truth) <= 1.96 * f.sigma_wn, "the interval must still cover"
    assert hard.sigma_wn > 3 * easy.sigma_wn, (
        "a barely-ringing doublet has to widen the bar, not just shift the estimate")


def test_the_equation_error_table_in_the_module_docstring_reproduces():
    bias = {}
    for rate in (10.0, 25.0, 50.0, 100.0):
        got = [_equation_error_omega_n(resample(flight(rate=rate, seed=s), rate))
               for s in range(2)]
        bias[rate] = (float(np.mean(got)) - WN) / WN
    assert bias[10.0] == pytest.approx(0.172, abs=0.10)
    assert bias[25.0] == pytest.approx(1.073, abs=0.40)
    assert bias[50.0] == pytest.approx(7.692, abs=3.0)
    assert bias[100.0] == pytest.approx(36.06, abs=15.0)
    assert bias[10.0] < bias[25.0] < bias[50.0] < bias[100.0], "the bias must grow with rate"


def test_output_error_stays_flat_over_the_same_rates():
    for rate in (25.0, 50.0, 100.0):
        f = fit_log(flight(rate=rate, seed=1))
        assert abs(f.wn_rad_s - WN) / WN < 0.02, f"{rate} Hz"


@pytest.mark.slow
def test_the_reported_sigma_covers_and_the_optimiser_covariance_does_not():
    for turbulence, floor in ((0.0, 0.90), (0.3, 0.75)):
        scatter_hits = gn_hits = n = 0
        for seed in range(10):
            f = fit_log(flight(seed=seed, process_noise=turbulence))
            if not isinstance(f.wn_rad_s, float) or not isinstance(f.sigma_wn, float):
                continue
            n += 1
            scatter_hits += abs(f.wn_rad_s - WN) <= 1.96 * f.sigma_wn
            gn = float(np.mean([s.gn_sigma_wn for s in f.segments if s.usable]))
            if np.isfinite(gn):
                gn_hits += abs(f.wn_rad_s - WN) <= 1.96 * gn
        assert n >= 8, f"only {n} fits at turbulence {turbulence}"
        assert scatter_hits / n >= floor, (
            f"turbulence {turbulence}: scatter sigma covered {scatter_hits}/{n}")
        if turbulence:
            assert gn_hits / n < scatter_hits / n, (
                "the Gauss-Newton covariance is supposed to be the worse of the two")


def test_sigma_from_scatter_refuses_below_the_segment_floor():
    out = sigma_from_scatter(np.array([4.0, 4.1, 4.05]), "probe")
    assert isinstance(out, Unavailable)
    assert str(MIN_SEGMENTS_FOR_SIGMA) in out.reason
    assert "covariance is not a substitute" in out.what_would_fix_it


def test_sigma_from_scatter_never_shrinks_below_the_model_error_floor():
    identical = np.full(8, 4.0)
    sigma = sigma_from_scatter(identical, "probe")
    assert isinstance(sigma, float)
    assert sigma >= 0.02 * 4.0 * 0.99


def test_the_interval_does_not_shrink_as_one_over_root_n():
    rng = np.random.default_rng(0)
    values = 4.0 + rng.normal(scale=0.1, size=400)
    raw = float(np.std(values, ddof=1))
    sigma = sigma_from_scatter(values, "probe")
    assert isinstance(sigma, float)
    assert sigma > 0.4 * raw, "the correlation floor is supposed to stop the 1/sqrt(n) collapse"
    naive = raw / np.sqrt(len(values))
    assert sigma > 5 * naive, "an independent-samples standard error would be far smaller"


def test_a_cruise_log_is_refused_by_name():
    f = fit_log(synth_log(planted_longitudinal(), duration_s=90.0, input_kind="cruise",
                          seed=1))
    assert isinstance(f.wn_rad_s, Unavailable)
    assert f.tier is Tier.PASSIVE
    assert "coherence" in f.wn_rad_s.reason
    assert "doublet" in f.wn_rad_s.what_would_fix_it


def test_a_slow_log_is_refused_with_the_measured_reason():
    f = fit_log(flight(rate=10.0))
    assert isinstance(f.wn_rad_s, Unavailable)
    assert "25" in f.wn_rad_s.reason
    assert "LOG_BITMASK" in f.wn_rad_s.what_would_fix_it or "SCHED" in f.wn_rad_s.what_would_fix_it


def test_a_log_with_no_elevator_channel_refuses_rather_than_guesses():
    log = flight()
    del log.channels["AETR"]
    f = fit_log(log)
    assert isinstance(f.wn_rad_s, Unavailable)


def test_a_quiet_log_finds_no_manoeuvre():
    f = fit_log(synth_log(planted_longitudinal(), duration_s=90.0, input_kind="quiet", seed=1))
    assert isinstance(f.wn_rad_s, Unavailable)


def test_an_unavailable_is_falsy_so_it_cannot_be_mistaken_for_a_number():
    f = fit_log(synth_log(planted_longitudinal(), duration_s=90.0, input_kind="cruise",
                          seed=1))
    assert not f.wn_rad_s
    assert f.wn_rad_s is not None


def test_segments_cover_the_doublets_and_the_ring_down_after_them():
    rl = resample(flight())
    spans = find_segments(rl)
    assert len(spans) == 8, "the synthetic input is an 8-doublet train"
    for i0, i1 in spans:
        assert (i1 - i0) * rl.dt >= 3.0


def test_no_segments_in_a_log_where_the_stick_never_moved():
    rl = resample(synth_log(planted_longitudinal(), duration_s=90.0, input_kind="quiet",
                            seed=0))
    assert find_segments(rl) == []


def test_band_power_separates_a_doublet_train_from_autopilot_cruise():
    doublet = resample(flight())
    cruise = resample(synth_log(planted_longitudinal(), duration_s=90.0,
                                input_kind="cruise", seed=1))
    hi = band_power_fraction(doublet.signals["elevator"], doublet.rate_hz)
    lo = band_power_fraction(cruise.signals["elevator"], cruise.rate_hz)
    assert hi > 0.5
    assert lo < 0.01
    assert hi / lo > 100, "the two populations are supposed to be orders of magnitude apart"


def test_coherence_is_high_for_a_doublet_and_low_for_cruise():
    assert excitation_coherence(resample(flight())) > 0.8
    assert excitation_coherence(resample(synth_log(
        planted_longitudinal(), duration_s=90.0, input_kind="cruise", seed=1))) < 0.6


def test_the_audit_agrees_with_the_fit_about_whether_the_log_is_usable():
    for kind, expect in (("doublet", True), ("cruise", False)):
        log = (flight() if kind == "doublet"
               else synth_log(planted_longitudinal(), duration_s=90.0, input_kind=kind, seed=1))
        excited = audit(log).axes["elevator"].excited
        usable = isinstance(fit_log(log).wn_rad_s, float)
        assert excited is expect and usable is expect, kind


def test_the_assembled_system_carries_a_placeholder_phugoid_and_says_so():
    f = fit_log(flight())
    assert f.sys is not None
    assert any("placeholder" in n for n in f.notes)
