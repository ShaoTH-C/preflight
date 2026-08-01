from __future__ import annotations

import numpy as np
import pytest

from flyingqual.lti import Mode, StateSpace, pair_eigenvalues, zeros_of
from flyingqual.metrics import bandwidth_and_phase_delay, cap, gibson_dropback
from flyingqual.modes import (
    LateralIndex,
    LongitudinalIndex,
    ModePair,
    identify_lateral,
    identify_longitudinal,
    n_per_alpha,
    spiral_time_to_double_s,
    t_theta2,
    tau_roll_s,
)

G = 32.174


def _short_period_only(wn, zeta, t_theta2_s):
    from scipy.signal import tf2ss

    num = wn ** 2 * np.array([t_theta2_s, 1.0])
    den = np.array([1.0, 2 * zeta * wn, wn ** 2])
    A2, B2, C2, D2 = tf2ss(num, den)
    A = np.zeros((4, 4))
    A[:2, :2] = A2
    A[2, 2] = -1.0
    A[3, 3] = -1.0
    B = np.zeros((4, 1))
    B[:2] = B2
    C = np.zeros((1, 4))
    C[0, :2] = C2
    idx = LongitudinalIndex(u=2, w=3, q=0, theta=1, inferred_from_names=False)
    return StateSpace(A, B, C, D2), idx


def _longitudinal(x_u=-0.045, x_w=0.036, z_u=-0.369, z_w=-2.02,
                  m_u=0.0, m_w=-0.05, m_q=-2.05, u0=774.0):
    return np.array([
        [x_u, x_w, 0.0, -G],
        [z_u, z_w, u0, 0.0],
        [m_u, m_w, m_q, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])


@pytest.mark.parametrize("wn,tt2,u0", [(3.0, 1.25, 700.0), (1.7, 1.43, 781.0),
                                       (5.5, 0.6, 400.0), (0.9, 2.2, 250.0)])
def test_cap_identity(wn, tt2, u0):
    n_alpha = u0 / (G * tt2)
    assert cap(wn, n_alpha) == pytest.approx(wn ** 2 / n_alpha, rel=1e-14)


def test_n_per_alpha_matches_its_definition():
    sys = StateSpace(_longitudinal(), np.array([[0.0], [-28.2], [-2.5], [0.0]]))
    tt2 = t_theta2(sys)
    got = n_per_alpha(sys, 774.0, tt2)
    assert got == pytest.approx(774.0 / (G * tt2), rel=1e-14)


def test_t_theta2_is_the_reciprocal_of_an_actual_zero():
    from flyingqual.modes import t_theta2_zero

    for z_w in (-2.02, -1.2, -3.5):
        sys = StateSpace(_longitudinal(z_w=z_w), np.array([[0.0], [-28.2], [-2.5], [0.0]]))
        zero = t_theta2_zero(sys)
        assert t_theta2(sys) == pytest.approx(1.0 / abs(zero), rel=1e-12)

        zeros = zeros_of(sys, i_out=2)
        finite = zeros[np.isfinite(zeros) & (np.abs(zeros) > 1e-9)]
        assert np.min(np.abs(finite - zero)) < 1e-6 * max(1.0, abs(zero)), (
            "the selected zero is not one of the transfer function's zeros"
        )


def test_t_theta2_is_invariant_to_state_scaling():
    A = _longitudinal()
    B = np.array([[0.0], [-28.2], [-2.5], [0.0]])
    ref = t_theta2(StateSpace(A, B))
    for scale in (np.diag([1.0, 1.0, 1.0, 1.0]), np.diag([3.28, 3.28, 1.0, 1.0])):
        Ti = np.linalg.inv(scale)
        got = t_theta2(StateSpace(scale @ A @ Ti, scale @ B))
        assert got == pytest.approx(ref, rel=1e-9)


@pytest.mark.parametrize("wn,zeta,tt2", [(3.0, 0.6, 1.25), (2.0, 0.7, 1.0),
                                         (5.0, 0.5, 0.4), (1.5, 0.9, 2.0)])
def test_gibson_dropback_closed_form_matches_simulation(wn, zeta, tt2):
    sys, idx = _short_period_only(wn, zeta, tt2)
    res = gibson_dropback(sys, t_theta2_s=tt2, wn_sp=wn, zeta_sp=zeta, index=idx, i_out=0)
    analytic = tt2 - 2 * zeta / wn
    assert res.ratio_closed_form == pytest.approx(analytic, rel=1e-12)
    assert res.ratio_numerical == pytest.approx(analytic, rel=1e-9)
    assert res.tail_fraction < 1e-5, "horizon too short to be reading a settled step"


def test_gibson_refuses_a_bare_airframe():
    sys = StateSpace(_longitudinal(), np.array([[0.0], [-28.2], [-2.5], [0.0]]),
                     C=np.array([[0.0, 0.0, 1.0, 0.0]]))
    with pytest.raises(ValueError):
        gibson_dropback(sys)


def test_zero_dissipation_gives_an_undamped_phugoid():
    # M_u has to be zero too, it leaves an s^1 term on its own
    A = _longitudinal(x_u=0.0, z_w=0.0, m_q=0.0, m_u=0.0)
    sys = StateSpace(A, np.zeros((4, 1)))
    osc = [m for m in pair_eigenvalues(sys.eig()) if m.is_oscillatory]
    assert osc, "expected oscillatory modes"
    for m in osc:
        assert abs(m.zeta) < 1e-10, f"undamped mode came back with zeta={m.zeta:.3e}"


def test_reintroducing_m_u_breaks_the_conservation_case():
    A = _longitudinal(x_u=0.0, z_w=0.0, m_q=0.0, m_u=5.9e-5)
    osc = [m for m in pair_eigenvalues(StateSpace(A, np.zeros((4, 1))).eig())
           if m.is_oscillatory]
    assert any(abs(m.zeta) > 1e-6 for m in osc)


def test_phase_delay_equals_a_true_delay_only_for_linear_phase():
    for tau in (0.05, 0.1, 0.25, 1.0):
        w = np.logspace(-2, 2, 2000)
        phase = -tau * w
        slope = -(phase[-1] - phase[-2]) / (w[-1] - w[-2])
        assert slope == pytest.approx(tau, rel=1e-12)


def test_bandwidth_rejects_a_sign_convention_error():
    sys = StateSpace(_longitudinal(), np.array([[0.0], [-28.2], [-2.5], [0.0]]),
                     C=np.array([[0.0, 0.0, 0.0, 1.0]]))
    with pytest.raises(ValueError):
        bandwidth_and_phase_delay(sys)


@pytest.mark.parametrize("m_w,m_q", [(-0.05, -2.05), (-0.02, -1.0), (-0.10, -3.0)])
def test_identification_is_invariant_to_state_ordering(m_w, m_q):
    import itertools

    A = _longitudinal(m_w=m_w, m_q=m_q)
    B = np.array([[0.0], [-28.2], [-2.5], [0.0]])
    ref = identify_longitudinal(StateSpace(A, B))
    assert ref.short_period is not None and ref.phugoid is not None

    for perm in itertools.permutations(range(4)):
        P = np.zeros((4, 4))
        for i, j in enumerate(perm):
            P[i, j] = 1.0
        where = {orig: new for new, orig in enumerate(perm)}
        idx = LongitudinalIndex(u=where[0], w=where[1], q=where[2], theta=where[3],
                                inferred_from_names=False)
        got = identify_longitudinal(StateSpace(P @ A @ P.T, P @ B), index=idx)
        assert got.short_period.wn_rad_s == pytest.approx(ref.short_period.wn_rad_s, rel=1e-9)
        assert got.phugoid.wn_rad_s == pytest.approx(ref.phugoid.wn_rad_s, rel=1e-9)


def test_short_period_is_faster_than_phugoid():
    lon = identify_longitudinal(StateSpace(_longitudinal(),
                                           np.array([[0.0], [-28.2], [-2.5], [0.0]])))
    assert lon.short_period.wn_rad_s > 10 * lon.phugoid.wn_rad_s


_LATERAL_B = np.array([[0.0, 12.0], [22.0, 3.0], [1.2, -4.5], [0.0, 0.0]])


def _lateral(y_v=-0.10, l_v=-0.0075, l_p=-1.0, l_r=0.3, l_phi=0.0,
             n_v=0.0025, n_p=-0.10, n_r=-0.25, u0=400.0):
    return np.array([
        [y_v, 0.0, -u0, G],
        [l_v, l_p, l_r, l_phi],
        [n_v, n_p, n_r, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])


def _placed_lateral(wn_dr, zeta_dr, lam_roll, lam_spiral):
    s = -zeta_dr * wn_dr
    M = np.zeros((4, 4))
    if zeta_dr < 1.0:
        wd = wn_dr * np.sqrt(1 - zeta_dr ** 2)
        M[:2, :2] = [[s, wd], [-wd, s]]
    else:
        d = wn_dr * np.sqrt(zeta_dr ** 2 - 1)
        M[0, 0], M[1, 1] = s + d, s - d
    M[2, 2], M[3, 3] = lam_roll, lam_spiral
    T = np.array([[1.00, 0.30, 0.10, 0.20],
                  [0.05, 0.10, 1.00, 0.15],
                  [0.25, 1.00, 0.08, 0.10],
                  [0.02, 0.05, 0.20, 1.00]])
    return T @ M @ np.linalg.inv(T)


@pytest.mark.parametrize("wn,zeta,lam_roll,lam_spiral", [
    (1.20, 0.15, -1.25, -0.030),
    (2.40, 0.28, -2.50, 0.015),
    (0.90, 0.09, -0.625, -0.005),
])
def test_lateral_identification_recovers_placed_roots(wn, zeta, lam_roll, lam_spiral):
    lat = identify_lateral(StateSpace(_placed_lateral(wn, zeta, lam_roll, lam_spiral),
                                      _LATERAL_B))
    assert lat.trustworthy
    assert lat.roll_spiral is None
    assert lat.dutch_roll.wn_rad_s == pytest.approx(wn, rel=1e-12)
    assert lat.dutch_roll.zeta == pytest.approx(zeta, rel=1e-12)
    assert lat.roll.eigenvalues[0].real == pytest.approx(lam_roll, rel=1e-12)
    assert lat.spiral.eigenvalues[0].real == pytest.approx(lam_spiral, rel=1e-12)


def test_lateral_identification_is_invariant_to_state_ordering():
    import itertools

    A, B = _lateral(), _LATERAL_B
    ref = identify_lateral(StateSpace(A, B))
    assert ref.trustworthy

    for perm in itertools.permutations(range(4)):
        P = np.zeros((4, 4))
        for i, j in enumerate(perm):
            P[i, j] = 1.0
        where = {orig: new for new, orig in enumerate(perm)}
        idx = LateralIndex(v=where[0], p=where[1], r=where[2], phi=where[3])
        got = identify_lateral(StateSpace(P @ A @ P.T, P @ B), index=idx)
        assert got.trustworthy
        assert got.dutch_roll.wn_rad_s == pytest.approx(ref.dutch_roll.wn_rad_s, rel=1e-9)
        assert tau_roll_s(got) == pytest.approx(tau_roll_s(ref), rel=1e-9)
        assert got.spiral.eigenvalues[0].real == pytest.approx(
            ref.spiral.eigenvalues[0].real, rel=1e-9)


def test_lateral_identification_is_invariant_to_state_scaling():
    A, B = _lateral(), _LATERAL_B
    ref = identify_lateral(StateSpace(A, B))
    for scale in (np.diag([1 / 400.0, 1.0, 1.0, 1.0]),
                  np.diag([1.0, 57.29578, 57.29578, 57.29578]),
                  np.diag([1 / 400.0, 57.29578, 1.0, 0.5])):
        Ti = np.linalg.inv(scale)
        got = identify_lateral(StateSpace(scale @ A @ Ti, scale @ B))
        assert got.trustworthy
        assert got.dutch_roll.wn_rad_s == pytest.approx(ref.dutch_roll.wn_rad_s, rel=1e-9)
        assert got.dutch_roll.zeta == pytest.approx(ref.dutch_roll.zeta, rel=1e-9)
        assert tau_roll_s(got) == pytest.approx(tau_roll_s(ref), rel=1e-9)


def test_the_lateral_labels_match_the_spectrum_on_a_conventional_airframe():
    A = _lateral()
    lat = identify_lateral(StateSpace(A, _LATERAL_B))
    w = np.linalg.eigvals(A)
    osc = w[np.abs(w.imag) > 1e-9]
    reals = np.sort(w[np.abs(w.imag) <= 1e-9].real)
    assert osc.size == 2 and reals.size == 2

    assert lat.trustworthy
    assert lat.dutch_roll.is_oscillatory
    assert lat.dutch_roll.wn_rad_s == pytest.approx(abs(osc[0]), rel=1e-12)
    assert lat.roll.eigenvalues[0].real == pytest.approx(reals[0], rel=1e-12)
    assert lat.spiral.eigenvalues[0].real == pytest.approx(reals[1], rel=1e-12)


def test_a_bank_angle_loop_puts_roll_spiral_above_the_dutch_roll():
    lat = identify_lateral(StateSpace(_lateral(l_phi=-4.0), _LATERAL_B))
    assert lat.roll is None and lat.spiral is None
    assert lat.roll_spiral is not None and lat.roll_spiral.is_oscillatory
    assert lat.trustworthy, "a coupled roll-spiral is a result, not a failure to identify"

    assert lat.dutch_roll.wn_rad_s == pytest.approx(1.03, abs=0.005)
    assert lat.roll_spiral.wn_rad_s == pytest.approx(1.98, abs=0.005)
    assert lat.roll_spiral.wn_rad_s > lat.dutch_roll.wn_rad_s
    assert any("coalesced" in n for n in lat.notes)

    with pytest.raises(ValueError):
        tau_roll_s(lat)
    with pytest.raises(ValueError):
        spiral_time_to_double_s(lat)


def test_the_lateral_participation_gaps_are_wide_on_a_conventional_airframe():
    from flyingqual.modes import _mode_participation, participation_factors

    P, w, _ = participation_factors(_lateral())
    modes = pair_eigenvalues(w)
    cols = [_mode_participation(P, w, m) for m in modes]
    scores = [float(c[0] + c[2] - c[1] - c[3]) for c in cols]
    osc = [k for k, m in enumerate(modes) if m.is_oscillatory]
    rest = [k for k in range(len(modes)) if k not in osc]
    assert len(osc) == 1 and len(rest) == 2

    dr_gap = scores[osc[0]] - float(np.mean([scores[k] for k in rest]))
    rollness = sorted(float(cols[k][1] - cols[k][3]) for k in rest)
    assert dr_gap == pytest.approx(1.410, abs=0.001)
    assert rollness[1] - rollness[0] == pytest.approx(1.559, abs=0.001)
    assert sorted(float(cols[k][2]) for k in rest) == pytest.approx([0.023, 0.153], abs=0.001)


def test_zeta_times_wn_is_the_real_part_it_is_supposed_to_be():
    lat = identify_lateral(StateSpace(_lateral(), _LATERAL_B))
    dr = lat.dutch_roll
    assert dr.is_oscillatory
    assert dr.zeta_wn_rad_s == pytest.approx(-dr.eigenvalues[0].real, rel=1e-12)

    coupled = identify_lateral(StateSpace(_lateral(l_phi=-4.0), _LATERAL_B)).roll_spiral
    assert coupled.zeta_wn_rad_s == pytest.approx(-coupled.eigenvalues[0].real, rel=1e-12)

    straddling = ModePair((Mode(complex(-1.0, 0.0)), Mode(complex(0.5, 0.0))))
    assert np.isnan(straddling.wn_rad_s)
    assert np.isnan(straddling.zeta_wn_rad_s)


def test_four_real_roots_still_split_by_participation():
    lat = identify_lateral(StateSpace(_placed_lateral(1.5, 1.4, -2.0, -0.02), _LATERAL_B))
    assert lat.dutch_roll is not None and not lat.dutch_roll.is_oscillatory
    assert lat.roll.eigenvalues[0].real == pytest.approx(-2.0, rel=1e-9)
    assert lat.spiral.eigenvalues[0].real == pytest.approx(-0.02, rel=1e-9)
    assert any("two real roots" in n for n in lat.notes)

    dr_roots = sorted(z.real for z in lat.dutch_roll.eigenvalues)
    assert dr_roots == pytest.approx([-3.5697, -0.6303], abs=1e-4)
    assert dr_roots[0] < -2.0 < dr_roots[1], "the interleaving this test exists for is gone"


def test_lateral_identification_flags_a_spectrum_it_cannot_separate():
    lat = identify_lateral(StateSpace(_lateral(l_p=-1.0, l_phi=-1.85), _LATERAL_B))
    assert lat.ambiguous
    assert not lat.trustworthy
    assert lat.dutch_roll is not None
    assert any("dutch-roll participation gap is only" in n for n in lat.notes)


def test_a_defective_eigenbasis_is_flagged_not_silently_scored():
    A = np.array([[-1.0, 1.0, 0.0, 0.0],
                  [0.0, -1.0, 0.0, 0.0],
                  [0.0, 0.0, -2.0, 1.0],
                  [0.0, 0.0, 0.0, -2.0]])
    lat = identify_lateral(StateSpace(A, _LATERAL_B))
    assert lat.ambiguous
    assert not lat.trustworthy
    assert any("ill-conditioned" in n for n in lat.notes)


def test_tau_roll_and_spiral_time_to_double_are_the_identified_roots():
    lat = identify_lateral(StateSpace(_lateral(), _LATERAL_B))
    assert tau_roll_s(lat) == pytest.approx(-1.0 / lat.roll.eigenvalues[0].real, rel=1e-14)
    assert spiral_time_to_double_s(lat) == float("inf"), "a convergent spiral has no T2"

    div = identify_lateral(StateSpace(_lateral(l_r=0.9), _LATERAL_B))
    lam_s = div.spiral.eigenvalues[0].real
    assert lam_s > 0, "expected L_r*N_v > L_v*N_r to hand back a divergent spiral"
    assert spiral_time_to_double_s(div) == pytest.approx(np.log(2) / lam_s, rel=1e-14)
    assert any("spiral is divergent" in n for n in div.notes)


def test_participation_outranks_magnitude_when_the_two_disagree():
    lat = identify_lateral(StateSpace(_placed_lateral(1.2, 0.15, -0.02, -2.0), _LATERAL_B))
    assert lat.roll.eigenvalues[0].real == pytest.approx(-0.02, rel=1e-9)
    assert lat.spiral.eigenvalues[0].real == pytest.approx(-2.0, rel=1e-9)
    assert tau_roll_s(lat) == pytest.approx(50.0, rel=1e-9)
    assert any("participation was trusted over magnitude" in n for n in lat.notes)


def test_tau_roll_refuses_a_roll_root_that_does_not_decay():
    lat = identify_lateral(StateSpace(_placed_lateral(1.2, 0.15, 1.25, -0.03), _LATERAL_B))
    assert lat.roll.eigenvalues[0].real == pytest.approx(1.25, rel=1e-12)
    assert any("roll mode is divergent" in n for n in lat.notes)
    with pytest.raises(ValueError):
        tau_roll_s(lat)


def test_lateral_index_infers_from_state_names():
    A, B = _lateral(), _LATERAL_B
    for names in [("v_fps", "p_rad_s", "r_rad_s", "phi_rad"),
                  ("beta", "rollrate", "yawrate", "bank"),
                  ("sideslip", "p", "r", "roll")]:
        idx = LateralIndex.infer(StateSpace(A, B, state_names=names))
        assert idx.as_tuple == (0, 1, 2, 3)
        assert idx.inferred_from_names

    shuffled = StateSpace(A, B, state_names=("phi_rad", "r_rad_s", "v_fps", "p_rad_s"))
    assert LateralIndex.infer(shuffled).as_tuple == (2, 3, 1, 0)


def test_the_two_axes_do_not_borrow_each_others_names():
    lat_named = StateSpace(_lateral(), _LATERAL_B,
                           state_names=("v_fps", "p_rad_s", "r_rad_s", "phi_rad"))
    assert not LongitudinalIndex.infer(lat_named).inferred_from_names

    lon_named = StateSpace(_longitudinal(), np.array([[0.0], [-28.2], [-2.5], [0.0]]),
                           state_names=("u_fps", "w_fps", "q_rad_s", "theta_rad"))
    assert LongitudinalIndex.infer(lon_named).inferred_from_names
    assert LongitudinalIndex.infer(lon_named).as_tuple == (0, 1, 2, 3)
    assert not LateralIndex.infer(lon_named).inferred_from_names
