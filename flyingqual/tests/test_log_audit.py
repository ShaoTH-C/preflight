from __future__ import annotations

import numpy as np
import pytest

from flyingqual.log.audit import IN_BAND_POWER_GATE, audit, audit_axis, channel_quality
from flyingqual.log.contract import COHERENCE_GATE, Tier, Unavailable
from flyingqual.log.synth import planted_longitudinal, synth_log

SP_METRICS = ("zeta_sp", "wn_sp", "CAP", "dropback", "bandwidth")


@pytest.fixture(scope="module")
def plant():
    return planted_longitudinal(wn_sp=4.0, zeta_sp=0.6)


def test_doublet_log_is_accepted(plant):
    a = audit(synth_log(plant, input_kind="doublet", duration_s=90.0))
    assert a.verdict.tier is Tier.DOUBLET
    assert a.axes["elevator"].excited
    assert not a.verdict.refusals


def test_cruise_log_is_refused(plant):
    a = audit(synth_log(plant, input_kind="cruise", duration_s=90.0))
    assert a.verdict.tier is Tier.PASSIVE
    assert not a.axes["elevator"].excited
    for metric in SP_METRICS:
        u = a.verdict.refused(metric)
        assert isinstance(u, Unavailable), f"{metric} was not refused"
        assert u.what_would_fix_it, f"{metric} refusal carries no fix"
        assert u.tier_required is Tier.DOUBLET


def test_a_refusal_is_falsy_so_it_cannot_be_mistaken_for_a_measurement(plant):
    a = audit(synth_log(plant, input_kind="cruise", duration_s=60.0))
    u = a.verdict.refused("zeta_sp")
    assert not u
    assert not bool(u)


def test_the_two_populations_are_orders_of_magnitude_apart(plant):
    d = audit(synth_log(plant, input_kind="doublet", duration_s=90.0)).axes["elevator"]
    c = audit(synth_log(plant, input_kind="cruise", duration_s=90.0)).axes["elevator"]
    assert d.in_band_power_fraction > 0.5
    assert c.in_band_power_fraction < 0.01
    assert d.in_band_power_fraction > 10 * IN_BAND_POWER_GATE
    assert c.in_band_power_fraction < IN_BAND_POWER_GATE / 4
    assert d.in_band_power_fraction / c.in_band_power_fraction > 500
    assert d.median_in_band_coherence > COHERENCE_GATE
    assert c.median_in_band_coherence < COHERENCE_GATE


@pytest.mark.parametrize("noise", [0.0, 0.05, 0.2, 0.5])
def test_turbulence_pushes_coherence_down_not_up(plant, noise):
    a = audit(synth_log(plant, input_kind="cruise", duration_s=90.0, process_noise=noise))
    assert not a.axes["elevator"].excited, (
        f"turbulence at {noise} made a cruise log look excited"
    )


def test_turbulence_does_not_rescue_a_cruise_log_even_when_the_aircraft_moves(plant):
    lg = synth_log(plant, input_kind="cruise", duration_s=120.0, process_noise=0.4)
    q = lg.channels["IMU"].data["GyrY"]
    assert np.degrees(np.std(q)) > 1.0, "expected the gusts to visibly move the aircraft"
    assert audit(lg).verdict.refused("zeta_sp") is not None


def test_achieved_rate_is_measured_not_assumed(plant):
    lg = synth_log(plant, att_rate_hz=25.0, imu_rate_hz=50.0)
    q = channel_quality(lg)
    assert q["ATT"].achieved_rate_hz == pytest.approx(25.0, rel=0.05)
    assert q["IMU"].achieved_rate_hz == pytest.approx(50.0, rel=0.05)

    lg.channels["ATT"].nominal_rate_hz = 400.0
    assert channel_quality(lg)["ATT"].achieved_rate_hz == pytest.approx(25.0, rel=0.05)


def test_low_attitude_rate_is_flagged(plant):
    lg = synth_log(plant, att_rate_hz=8.0, input_kind="doublet")
    v = audit(lg).verdict
    assert any("ATT" in n for n in v.notes), v.notes


def test_missing_command_channel_refuses_rather_than_guesses(plant):
    lg = synth_log(plant, input_kind="doublet")
    del lg.channels["AETR"]
    v = audit(lg).verdict
    u = v.refused("zeta_sp")
    assert isinstance(u, Unavailable)
    assert "command" in u.reason.lower() or "AETR" in u.what_would_fix_it


def test_audit_axis_on_a_pure_tone_is_fully_coherent():
    fs = 50.0
    t = np.arange(0, 60, 1 / fs)
    u = np.sin(2 * np.pi * 1.5 * t)
    y = 0.5 * np.sin(2 * np.pi * 1.5 * t - 0.3)
    a = audit_axis(u, y, fs, "elevator")
    assert a.median_in_band_coherence > 0.95
    assert a.in_band_power_fraction > 0.9


def test_uncorrelated_output_has_no_coherence():
    fs = 50.0
    t = np.arange(0, 60, 1 / fs)
    rng = np.random.default_rng(0)
    a = audit_axis(np.sin(2 * np.pi * 1.5 * t), rng.standard_normal(len(t)), fs, "elevator")
    assert a.median_in_band_coherence < 0.3


def test_quiet_log_produces_no_axis_entry(plant):
    a = audit(synth_log(plant, input_kind="quiet", duration_s=60.0))
    assert "elevator" not in a.axes
    assert a.verdict.refused("zeta_sp") is not None


def test_forcing_a_fit_on_a_cruise_log_gives_a_confidently_wrong_answer(plant):
    from flyingqual.log.identify import fit_log

    truth = 4.0
    errors = []
    for seed in range(8):
        log = synth_log(plant, duration_s=90.0, input_kind="cruise", seed=seed)
        got = fit_log(log, coherence_gate=0.0)
        if isinstance(got.wn_rad_s, float):
            errors.append((got.wn_rad_s - truth) / truth)

    assert len(errors) >= 6, "expected most seeds to produce some answer once ungated"
    errors = np.array(errors)
    assert errors.min() < -0.2 and errors.max() > 1.0, (
        f"expected wild errors in both directions, got {errors.min():+.2f} to "
        f"{errors.max():+.2f}")
    assert np.mean(np.abs(errors) >= 0.5) >= 0.25, "expected many to be off by half or more"


def test_and_the_gate_stops_every_one_of_them(plant):
    from flyingqual.log.identify import fit_log

    for seed in range(8):
        log = synth_log(plant, duration_s=90.0, input_kind="cruise", seed=seed)
        assert isinstance(fit_log(log).wn_rad_s, Unavailable), seed
