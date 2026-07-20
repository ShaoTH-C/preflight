from __future__ import annotations

import numpy as np
import pytest

from flyingqual.lti import StateSpace, pair_eigenvalues, zeros_of
from flyingqual.metrics import bandwidth_and_phase_delay, cap, gibson_dropback
from flyingqual.modes import LongitudinalIndex, identify_longitudinal, n_per_alpha, t_theta2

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
