from __future__ import annotations

from functools import cache

import numpy as np
import pytest

jsbsim = pytest.importorskip("jsbsim")

from flyingqual.adapters.jsbsim_adapter import (  # noqa: E402
    LONGITUDINAL_AXES,
    augmentation_report,
    available_models,
    linearize,
    linearize_lateral,
    trim,
)
from flyingqual.lti import pair_eigenvalues  # noqa: E402
from flyingqual.metrics import cap  # noqa: E402
from flyingqual.modes import G_FPS2, identify_longitudinal, n_per_alpha, t_theta2  # noqa: E402

# jets only, piston models lose engine state going through ic/*
CLEAN = [("B747", 20000, 350), ("f16", 10000, 300)]

# T37 is the only bundled jet that trims and has no lateral augmentation
LATERAL_CLEAN = [("T37", 10000, 200), ("B747", 20000, 350), ("737", 20000, 300)]


@cache
def lat(model, alt, kcas, integrate_step=False):
    return linearize_lateral(model, alt, kcas, integrate_step=integrate_step)


def classify(r):
    modes = pair_eigenvalues(r.sys.eig())
    osc = [m for m in modes if m.is_oscillatory]
    real = sorted((m for m in modes if not m.is_oscillatory),
                  key=lambda m: abs(m.eigenvalue.real), reverse=True)
    return osc, real


def test_models_are_bundled_with_the_wheel():
    models = available_models()
    assert len(models) > 40
    for m in ("B747", "f16", "c172p"):
        assert m in models


@pytest.mark.parametrize("model,alt,kcas", CLEAN, ids=[c[0] for c in CLEAN])
def test_trim_converges(model, alt, kcas):
    _, x0, u0, _ = trim(model, alt, kcas)
    assert x0[0] > 100.0
    assert 0.0 <= u0["fcs/throttle-cmd-norm[0]"] <= 1.0


@pytest.mark.parametrize("model,alt,kcas", CLEAN, ids=[c[0] for c in CLEAN])
def test_theta_dot_row_is_exact(model, alt, kcas):
    r = linearize(model, alt, kcas)
    assert r.theta_dot_row_error < 1e-9, (
        f"{model}: theta-dot row off by {r.theta_dot_row_error:.2e}; "
        "the ic round-trip is not reproducing the commanded state"
    )


@pytest.mark.parametrize("model,alt,kcas", CLEAN, ids=[c[0] for c in CLEAN])
def test_reconstructed_trim_is_actually_trimmed(model, alt, kcas):
    r = linearize(model, alt, kcas)
    assert r.trim_residual < 1e-2, f"{model}: residual {r.trim_residual:.3g} ft/s^2"
    assert r.trustworthy


def test_piston_model_is_flagged_not_silently_wrong():
    r = linearize("c172p", 5000, 100)
    assert not r.trustworthy
    assert r.trim_residual > 1e-2
    assert any("prop/piston" in n or "trim residual" in n for n in r.notes)


def test_jacobian_is_not_all_zeros():
    A = linearize("B747", 20000, 350).sys.A
    assert np.abs(A[1, 1]) > 1e-3            # Z_w
    assert np.abs(A[2, 1]) > 1e-6            # M_w
    assert np.abs(A[0, 3]) > 1.0             # -g cos(theta)


def test_step_size_convergence_plateaus():
    vals = []
    for s in (4.0, 2.0, 1.0, 0.5):
        vals.append(linearize("B747", 20000, 350, step_scale=s).sys.A[1, 1])
    vals = np.array(vals)
    spread = np.max(np.abs(vals - vals[-1]))
    assert spread < 1e-3 * abs(vals[-1]) + 1e-6, f"A[1,1] over step scales: {vals}"

    ratios = vals[:-1] / vals[1:]
    assert np.all(np.abs(ratios - 2.0) > 0.5), f"looks like a 1/h artefact: {ratios}"


def test_b747_modes_match_published_ranges():
    # Etkin & Reid B747 cruise: short period near 1 rad/s, phugoid near 0.07
    r = linearize("B747", 20000, 350)
    modes = [m for m in pair_eigenvalues(r.sys.eig()) if m.is_oscillatory]
    assert len(modes) == 2
    sp, ph = sorted(modes, key=lambda m: -m.wn_rad_s)
    assert 0.8 < sp.wn_rad_s < 2.5, f"short period wn={sp.wn_rad_s:.3f}"
    assert 0.25 < sp.zeta < 0.85, f"short period zeta={sp.zeta:.3f}"
    assert 0.02 < ph.wn_rad_s < 0.12, f"phugoid wn={ph.wn_rad_s:.4f}"
    assert 0.0 < ph.zeta < 0.20, f"phugoid zeta={ph.zeta:.4f}"


def test_augmentation_report_distinguishes_pitch_from_lateral():
    b747 = augmentation_report("B747")
    assert b747["lateral_augmentation"], "expected B747 to expose a yaw damper"
    assert not b747["pitch_augmented"]
    assert augmentation_report("f16")["n_fcs_properties"] > 50


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        linearize("definitely_not_an_aircraft", 10000, 250)
    with pytest.raises(ValueError):
        linearize_lateral("definitely_not_an_aircraft", 10000, 250)


@pytest.mark.parametrize("model,alt,kcas", LATERAL_CLEAN, ids=[c[0] for c in LATERAL_CLEAN])
def test_phi_dot_row_is_exact(model, alt, kcas):
    r = lat(model, alt, kcas)
    A = r.sys.A
    assert r.phi_dot_row_error == 0.0, (
        f"{model}: phi-dot row off by {r.phi_dot_row_error:.2e}; the ic round-trip is not "
        "reproducing the commanded state"
    )
    assert A[3, 0] == 0.0 and A[3, 3] == 0.0, f"{model}: phi row {A[3]}"
    theta0 = np.arctan(A[3, 2])
    assert abs(theta0) < 0.1, f"{model}: implied theta0 {theta0:.4f} rad is not wings-level cruise"


@pytest.mark.parametrize("model,alt,kcas", LATERAL_CLEAN, ids=[c[0] for c in LATERAL_CLEAN])
def test_lateral_trim_is_actually_trimmed(model, alt, kcas):
    r = lat(model, alt, kcas)
    assert r.trim_residual < 1e-2, f"{model}: lateral residual {r.trim_residual:.3g}"
    assert np.max(np.abs(r.x0)) < 1e-6, f"{model}: lateral state at trim {r.x0}"
    assert r.trustworthy


@pytest.mark.parametrize("model,alt,kcas", LATERAL_CLEAN, ids=[c[0] for c in LATERAL_CLEAN])
def test_lateral_spectrum_is_one_pair_and_two_real_roots(model, alt, kcas):
    osc, real = classify(lat(model, alt, kcas))
    assert len(osc) == 1, f"{model}: {len(osc)} oscillatory pairs, expected dutch roll only"
    assert len(real) == 2, f"{model}: {len(real)} real roots, expected roll and spiral"


@pytest.mark.parametrize("model,alt,kcas,wn_lo,wn_hi,tau_lo,tau_hi", [
    ("T37", 10000, 200, 1.5, 5.0, 0.2, 1.0),
    ("B747", 20000, 350, 0.7, 2.0, 0.4, 1.6),
    ("737", 20000, 300, 1.2, 3.2, 0.3, 1.4),
], ids=["T37", "B747", "737"])
def test_dutch_roll_and_roll_are_in_plausible_bands(model, alt, kcas, wn_lo, wn_hi,
                                                    tau_lo, tau_hi):
    osc, real = classify(lat(model, alt, kcas))
    dr = osc[0]
    assert wn_lo < dr.wn_rad_s < wn_hi, f"{model}: dutch roll wn={dr.wn_rad_s:.4f}"
    assert 0.0 < dr.zeta < 0.6, f"{model}: dutch roll zeta={dr.zeta:.4f}"
    tau_r = -1.0 / real[0].eigenvalue.real
    assert tau_lo < tau_r < tau_hi, f"{model}: roll tau_R={tau_r:.4f} s"


def test_t37_is_the_bare_airframe_lateral_case():
    r = lat("T37", 10000, 200)
    assert not r.augmented
    assert augmentation_report("T37")["lateral_augmentation"] == []
    osc, real = classify(r)
    assert 0.05 < osc[0].zeta < 0.15, f"zeta_dr={osc[0].zeta:.4f}"
    spiral = real[1].eigenvalue.real
    assert spiral > 0, f"expected a divergent spiral, got {spiral:.6f}"
    assert 40.0 < np.log(2) / spiral < 90.0, f"time to double {np.log(2) / spiral:.1f} s"


def test_a_yaw_damper_shows_up_as_dutch_roll_damping_and_is_flagged():
    r = lat("B747", 20000, 350)
    assert r.augmented
    assert any("yaw-damper" in n for n in augmentation_report("B747")["lateral_augmentation"])
    assert any("not bare airframe" in n for n in r.notes)
    zeta_b747 = classify(r)[0][0].zeta
    zeta_t37 = classify(lat("T37", 10000, 200))[0][0].zeta
    assert zeta_b747 > 3 * zeta_t37, f"B747 {zeta_b747:.4f} vs T37 {zeta_t37:.4f}"


@pytest.mark.parametrize("model,alt,kcas", LATERAL_CLEAN, ids=[c[0] for c in LATERAL_CLEAN])
def test_lateral_a_has_the_textbook_structure(model, alt, kcas):
    r = lat(model, alt, kcas)
    A = r.sys.A
    u0 = r.x0_longitudinal[0]
    assert -A[0, 2] == pytest.approx(u0, rel=0.15), f"{model}: A[0,2]={A[0,2]:.5g} u0={u0:.5g}"
    theta0 = np.arctan(A[3, 2])
    assert A[0, 3] == pytest.approx(G_FPS2 * np.cos(theta0), rel=0.02), f"{model}: {A[0,3]:.5f}"


@pytest.mark.parametrize("model,alt,kcas", LATERAL_CLEAN, ids=[c[0] for c in LATERAL_CLEAN])
def test_b_columns_are_aileron_then_rudder(model, alt, kcas):
    B = lat(model, alt, kcas).sys.B
    assert B.shape == (4, 2)
    assert abs(B[1, 0]) > 3 * abs(B[1, 1]), f"{model}: roll row {B[1]}"
    assert abs(B[2, 1]) > abs(B[2, 0]), f"{model}: yaw row {B[2]}"
    assert np.all(B[3] == 0.0), f"{model}: a surface cannot appear in phi_dot: {B[3]}"


def test_the_extra_integration_step_fabricates_rows_of_b():
    good = lat("B747", 20000, 350)
    bad = lat("B747", 20000, 350, True)

    assert np.max(np.abs(good.sys.B[0])) < 1e-12, f"B747 has no rudder side force: {good.sys.B[0]}"
    assert np.all(good.sys.B[3] == 0.0)
    assert good.phi_dot_row_error == 0.0

    assert bad.sys.B[0, 1] == pytest.approx(-1.044, rel=0.05)
    assert abs(bad.sys.B[3, 1]) == pytest.approx(0.00305, rel=0.05)
    assert bad.phi_dot_row_error == pytest.approx(3.08e-6, rel=0.1)

    assert abs(lat("T37", 10000, 200).sys.B[0, 1]) > 1.0

    assert bad.sys.B[1, 0] == pytest.approx(good.sys.B[1, 0], rel=0.01)
    assert bad.sys.B[2, 1] == pytest.approx(good.sys.B[2, 1], rel=0.01)


def test_the_extra_integration_step_is_pinned_in_the_elevator_column():
    from flyingqual.adapters.jsbsim_adapter import ELEVATOR, _evaluate

    def elevator_column(divisor, integrate_step):
        fdm, x0, u0, alt0 = trim("B747", 20000, 350)
        if divisor != 1:
            fdm.set_dt(fdm.get_delta_t() / divisor)
        _evaluate(fdm, x0, u0, alt0, integrate_step)
        up, um = dict(u0), dict(u0)
        up[ELEVATOR] += 5e-3
        um[ELEVATOR] -= 5e-3
        _, bp, _ = _evaluate(fdm, x0, up, alt0, integrate_step)
        _, bm, _ = _evaluate(fdm, x0, um, alt0, integrate_step)
        return (bp - bm) / 1e-2

    leaky = np.array([elevator_column(d, True) for d in (1, 2, 4, 8)])
    z, th = leaky[:, 1], leaky[:, 3]

    assert z[0] == pytest.approx(-6.941, rel=0.02), f"Z_de over dt: {z}"
    assert z[-1] == pytest.approx(-8.644, rel=0.02), f"Z_de over dt: {z}"
    diffs = np.diff(z)
    assert np.allclose(diffs[:-1] / diffs[1:], 2.0, rtol=0.05), f"not O(dt): {diffs}"

    assert th[0] == pytest.approx(2.52e-3, rel=0.05)
    assert np.allclose(th[:-1] / th[1:], 2.0, rtol=0.02), f"theta_dot row of B: {th}"

    clean = np.array([elevator_column(d, False) for d in (1, 4)])
    assert clean[0, 1] == pytest.approx(-8.891, rel=0.01), f"Z_de default {clean[0, 1]}"
    assert clean[0] == pytest.approx(clean[1], rel=1e-9), "default must be dt-independent"
    assert clean[0, 3] == 0.0
    assert abs(z[0] - clean[0, 1]) / abs(clean[0, 1]) == pytest.approx(0.22, abs=0.02)


def test_what_the_leak_moved_in_the_derived_numbers():
    old = linearize("B747", 20000, 350, integrate_step=True)
    new = linearize("B747", 20000, 350)

    t_old, t_new = t_theta2(old.sys), t_theta2(new.sys)
    na_old = n_per_alpha(old.sys, old.x0[0], t_old)
    na_new = n_per_alpha(new.sys, new.x0[0], t_new)
    sp_old = identify_longitudinal(old.sys).short_period
    sp_new = identify_longitudinal(new.sys).short_period

    assert t_old == pytest.approx(1.42793, rel=1e-3)
    assert t_new == pytest.approx(1.49300, rel=1e-3)
    assert na_old == pytest.approx(17.0000, rel=1e-3)
    assert na_new == pytest.approx(16.2592, rel=1e-3)
    assert cap(sp_old.wn_rad_s, na_old) == pytest.approx(0.173121, rel=1e-3)
    assert cap(sp_new.wn_rad_s, na_new) == pytest.approx(0.180788, rel=1e-3)
    assert sp_old.wn_rad_s == pytest.approx(1.71553, rel=1e-4)
    assert sp_new.wn_rad_s == pytest.approx(1.71448, rel=1e-4)
    assert sp_old.zeta == pytest.approx(0.450229, rel=1e-4)
    assert sp_new.zeta == pytest.approx(0.438425, rel=1e-4)


def test_the_achieved_delta_machinery_is_a_no_op_until_the_step_is_taken():
    from flyingqual.adapters.jsbsim_adapter import _evaluate

    def ratios(integrate_step):
        fdm, x0, u0, alt0 = trim("B747", 20000, 350)
        out = []
        for j, (_, _, h) in enumerate(LONGITUDINAL_AXES):
            xp, xm = x0.copy(), x0.copy()
            xp[j] += h
            xm[j] -= h
            ap, _, _ = _evaluate(fdm, xp, u0, alt0, integrate_step)
            am, _, _ = _evaluate(fdm, xm, u0, alt0, integrate_step)
            out.append((ap[j] - am[j]) / (2 * h))
        return np.array(out)

    clean = ratios(False)
    assert np.max(np.abs(clean - 1.0)) < 1e-12, f"expected an exact ic round-trip: {clean}"

    leaky = ratios(True)
    assert leaky[1] == pytest.approx(0.9940, abs=5e-4), f"w axis {leaky[1]}"
    assert leaky[2] == pytest.approx(0.9934, abs=5e-4), f"q axis {leaky[2]}"


def test_lateral_step_size_convergence_plateaus():
    vals = []
    for s in (4.0, 2.0, 1.0, 0.5):
        vals.append(linearize_lateral("B747", 20000, 350, step_scale=s).sys.A[2, 0])
    vals = np.array(vals)
    spread = np.max(np.abs(vals - vals[-1]))
    assert spread < 1e-3 * abs(vals[-1]) + 1e-9, f"A[2,0] over step scales: {vals}"

    ratios = vals[:-1] / vals[1:]
    assert np.all(np.abs(ratios - 2.0) > 0.5), f"looks like a 1/h artefact: {ratios}"


def test_f16_lateral_is_documented_as_misbehaving_not_used_as_a_reference():
    r = lat("f16", 10000, 300)
    assert r.augmented
    osc, _ = classify(r)
    assert osc[0].zeta > 0.9, f"f16 zeta_dr={osc[0].zeta:.4f}"
    ratio = -r.sys.A[0, 2] / r.x0_longitudinal[0]
    assert ratio < 0.95, f"f16 -A[0,2]/u0 = {ratio:.5f}"
    for model, alt, kcas in LATERAL_CLEAN:
        rc = lat(model, alt, kcas)
        assert -rc.sys.A[0, 2] / rc.x0_longitudinal[0] > 0.99, f"{model} should be clean"
