from __future__ import annotations

import numpy as np
import pytest

from flyingqual.log.contract import Unavailable
from flyingqual.log.freefit import (
    MIN_FIT_QUALITY,
    ModalFit,
    decay_fraction,
    fit_free_mode,
    log_decrement,
    matrix_pencil,
    phase_randomise,
)
from flyingqual.log.synth import planted_longitudinal, synth_log

RATE = 20.0
PERIOD = 12.0
BAND = (PERIOD * 0.6, PERIOD * 1.6)
WN = 2 * np.pi / PERIOD


def damped(zeta, cycles=12, snr_db=None, seed=0, rate=RATE):
    t = np.arange(0.0, cycles * PERIOD, 1.0 / rate)
    y = np.exp(-zeta * WN * t) * np.cos(WN * np.sqrt(1 - zeta**2) * t)
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        y = y + rng.normal(size=t.size) * np.sqrt(np.mean(y**2)) * 10 ** (-snr_db / 20)
    return t, y


def noise(cycles=12, seed=0, rate=RATE):
    t = np.arange(0.0, cycles * PERIOD, 1.0 / rate)
    return t, np.random.default_rng(seed).standard_normal(t.size)


def test_a_lightly_damped_planted_decay_comes_back_at_the_right_frequency():
    r = fit_free_mode(*damped(0.03, snr_db=30), band_s=BAND, metric="probe")
    assert isinstance(r, ModalFit)
    assert r.coverage_verified
    assert r.wn.value == pytest.approx(WN, rel=0.05)


def test_the_interval_covers_where_coverage_was_verified_and_says_so_where_it_was_not():
    for zeta in (0.03, 0.30):
        covered = n = 0
        for seed in range(10):
            r = fit_free_mode(*damped(zeta, snr_db=12, seed=seed), band_s=BAND,
                              metric="probe", seed=seed)
            if isinstance(r, Unavailable):
                continue
            n += 1
            lo, hi = r.wn.interval(2.0)
            covered += lo <= WN <= hi
        assert n >= 8 and covered >= n - 1, (
            f"only {covered}/{n} intervals covered omega_n at zeta {zeta}")

    flagged = n = 0
    for seed in range(6):
        r = fit_free_mode(*damped(0.75, snr_db=12, seed=seed), band_s=BAND, metric="probe",
                          seed=seed)
        if isinstance(r, Unavailable):
            continue
        n += 1
        flagged += not r.coverage_verified
    assert n and flagged == n, "a fit above the measured damping range must declare it"


def test_the_estimator_is_unbiased_across_the_damping_range_that_matters():
    for snr_db in (30, 12):
        for zeta in (0.03, 0.10, 0.30, 0.50, 0.70):
            r = fit_free_mode(*damped(zeta, snr_db=snr_db), band_s=BAND, metric="probe")
            assert isinstance(r, ModalFit), f"refused at zeta {zeta} / {snr_db} dB"
            bias = (r.wn.value - WN) / WN
            assert abs(bias) < 0.02, f"omega_n bias {bias:+.1%} at zeta {zeta}, {snr_db} dB"
            assert abs(r.zeta.value - zeta) / zeta < 0.05, (
                f"zeta bias {(r.zeta.value - zeta) / zeta:+.1%} at zeta {zeta}")


def test_the_damping_bound_does_not_tighten_as_the_record_gets_longer():
    for cycles in (6, 12, 24):
        r = fit_free_mode(*damped(0.50, cycles=cycles, snr_db=30), band_s=BAND,
                          metric="probe")
        assert isinstance(r, ModalFit)
        assert r.zeta.value == pytest.approx(0.50, rel=0.1), (
            f"zeta {r.zeta.value:.3f} over {cycles} cycles")


def test_a_heavily_damped_fit_carries_the_warning_in_its_notes():
    r = fit_free_mode(*damped(0.75, snr_db=30), band_s=BAND, metric="probe")
    assert isinstance(r, ModalFit)
    assert not r.coverage_verified
    assert any("indicative, not as a measurement" in n for n in r.notes)


def test_a_record_under_two_cycles_is_refused_rather_than_fitted():
    r = fit_free_mode(*damped(0.10, cycles=1), band_s=BAND, metric="probe")
    assert isinstance(r, Unavailable)
    assert "cycle" in r.reason or "short" in r.reason


def test_a_constant_record_is_refused():
    t = np.arange(0.0, 200.0, 1.0 / RATE)
    assert isinstance(fit_free_mode(t, np.ones_like(t), BAND, "probe"), Unavailable)


def test_the_fit_quality_gate_does_not_separate_modes_from_noise():
    accepted = 0
    trials = 40
    for seed in range(trials):
        r = fit_free_mode(*noise(seed=seed), band_s=BAND, metric="null", seed=seed)
        accepted += isinstance(r, ModalFit)
    rate = accepted / trials
    assert rate > 0.02, ("the noise false-positive rate collapsed, which is good news that "
                         f"needs the comment on MIN_FIT_QUALITY rewritten (got {rate:.2f})")
    assert rate < 0.25, f"noise false-positive rate got worse: {rate:.2f} (was 5/40 = 0.12)"


def test_block_scatter_would_gate_out_real_modes_not_just_noise():
    from flyingqual.log.freefit import DUTCH_ROLL_BAND_S

    period, rate = 3.0, 50.0
    wn = 2 * np.pi / period

    def dr(cycles, seed):
        t = np.arange(0.0, cycles * period, 1.0 / rate)
        y = np.exp(-0.15 * wn * t) * np.cos(wn * np.sqrt(1 - 0.15**2) * t)
        rng = np.random.default_rng(seed)
        return t, y + rng.normal(size=t.size) * np.sqrt(np.mean(y**2)) * 10 ** (-12 / 20)

    kept = {}
    for cycles in (12, 24):
        accepted = survivors = 0
        for seed in range(20):
            r = fit_free_mode(*dr(cycles, seed), band_s=DUTCH_ROLL_BAND_S, metric="dr",
                              seed=seed)
            if not isinstance(r, ModalFit):
                continue
            accepted += 1
            survivors += (r.period.sigma / r.period.value) <= 0.30
        assert accepted == 20, f"the R^2 gate itself dropped a planted mode: {accepted}/20"
        kept[cycles] = survivors

    assert kept[12] == pytest.approx(17, abs=3), kept
    assert kept[24] == pytest.approx(9, abs=3), kept
    assert kept[24] < kept[12], "the loss must grow with record length, which is the point"


def test_the_shipped_gate_is_documented_as_weak_not_as_a_guarantee():
    assert MIN_FIT_QUALITY == 0.55
    assert "NOT a mode/no-mode threshold" in _freefit_source()


def _freefit_source() -> str:
    import inspect

    from flyingqual.log import freefit

    return inspect.getsource(freefit)


def test_decay_fraction_separates_a_decay_from_stationary_noise():
    decays, nulls = [], []
    for seed in range(15):
        _, y = damped(0.10, snr_db=12, seed=seed)
        decays.append(decay_fraction(y, PERIOD, 1.0 / RATE))
        _, n = noise(seed=seed)
        nulls.append(decay_fraction(n, PERIOD, 1.0 / RATE))
    assert np.median(nulls) == pytest.approx(0.5, abs=0.08)
    assert np.median(decays) > np.median(nulls) + 0.1


def test_decay_fraction_declines_to_answer_on_a_record_it_cannot_smooth():
    assert np.isnan(decay_fraction(np.zeros(4), PERIOD, 1.0 / RATE))
    assert np.isnan(decay_fraction(np.zeros(200), 0.0, 1.0 / RATE))


def test_phase_randomise_preserves_the_power_spectrum_exactly():
    rng = np.random.default_rng(0)
    _, y = damped(0.10, snr_db=20)
    s = phase_randomise(y, rng)
    assert s.shape == y.shape
    assert np.allclose(np.abs(np.fft.rfft(s)), np.abs(np.fft.rfft(y)), rtol=1e-8, atol=1e-8)
    assert not np.allclose(s, y)


def test_matrix_pencil_finds_a_planted_pole():
    _, y = damped(0.10, snr_db=40)
    t = np.arange(0.0, 12 * PERIOD, 1.0 / RATE)
    poles = matrix_pencil(t, y, n_modes=2)
    assert not isinstance(poles, Unavailable)
    best = max(poles, key=lambda p: p.amplitude)
    assert best.period_s == pytest.approx(PERIOD, rel=0.1)
    assert best.zeta == pytest.approx(0.10, abs=0.05)


def test_matrix_pencil_on_a_record_with_nothing_in_it():
    t, y = noise(seed=99)
    out = matrix_pencil(t, y * 0.0, n_modes=2)
    assert isinstance(out, Unavailable) or all(np.isfinite(p.s) for p in out)


def test_log_decrement_agrees_with_the_pencil_on_a_clean_decay():
    t, y = damped(0.10, snr_db=40)
    ld = log_decrement(t, y, band_s=BAND)
    assert isinstance(ld, ModalFit)
    assert ld.period.value == pytest.approx(PERIOD, rel=0.15)


def test_the_planted_phugoid_of_a_synthetic_log_is_recovered():
    from flyingqual.log.freefit import fit_phugoid

    sys_ = planted_longitudinal(wn_sp=4.0, zeta_sp=0.6, wn_ph=0.25, zeta_ph=0.08)
    log = synth_log(sys_, duration_s=300.0, input_kind="quiet",
                    x0=np.array([10.0, 0.0, 0.0, 0.0]), seed=2)
    r = fit_phugoid(log)
    assert isinstance(r, ModalFit)
    planted_period = 2 * np.pi / 0.25
    lo, hi = r.period.interval(2.0)
    assert lo <= planted_period <= hi, f"{planted_period:.2f} not in [{lo:.2f}, {hi:.2f}]"


def test_dutch_roll_refuses_on_a_longitudinal_only_log():
    from flyingqual.log.freefit import fit_dutch_roll

    log = synth_log(planted_longitudinal(), duration_s=120.0, seed=1)
    r = fit_dutch_roll(log)
    assert isinstance(r, Unavailable)
    assert r.what_would_fix_it


def test_the_zeta_wn_product_is_the_decay_rate_with_a_stated_error_bar():
    t, y = damped(0.15, snr_db=30, seed=3)
    f = fit_free_mode(t, y, BAND, "test")
    assert isinstance(f, ModalFit)

    zw = f.zeta_wn
    assert zw.value == pytest.approx(f.zeta.value * f.wn.value, rel=1e-12)
    assert zw.value == pytest.approx(-f.eigenvalue.real, rel=1e-12)
    assert zw.unit == "rad/s"

    perfect = 0.15 * WN
    lo, hi = zw.interval(2.0)
    assert lo <= perfect <= hi, f"{perfect:.4f} not in [{lo:.4f}, {hi:.4f}]"
    assert zw.sigma >= f.wn.value * f.zeta.sigma, "the propagation must not shrink a term"
