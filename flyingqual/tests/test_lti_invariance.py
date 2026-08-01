from __future__ import annotations

import numpy as np
import pytest

from flyingqual.lti import Mode, StateSpace, pair_eigenvalues, zeros_of

RNG = np.random.default_rng(0)


def _longitudinal_A(x_u=-0.045, x_w=0.036, z_u=-0.369, z_w=-2.02, z_q=0.0,
                    m_u=0.0, m_w=-0.05, m_q=-2.05, u0=774.0, g=32.174, theta0=0.0):
    return np.array([
        [x_u, x_w, 0.0, -g * np.cos(theta0)],
        [z_u, z_w, u0, -g * np.sin(theta0)],
        [m_u, m_w, m_q, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])


def _random_wellconditioned(n=4, max_cond=1e4):
    while True:
        T = RNG.standard_normal((n, n))
        if np.linalg.cond(T) < max_cond:
            return T


def _permutation(n=4):
    P = np.zeros((n, n))
    for i, j in enumerate(RNG.permutation(n)):
        P[i, j] = 1.0
    return P


def _unit_scaling(n=4):
    return np.diag(np.exp(RNG.uniform(-np.log(1000), np.log(1000), n)))


def test_eigenvalues_invariant_under_state_reordering():
    sys = StateSpace(_longitudinal_A(), np.array([[0.0], [-28.2], [-2.5], [0.0]]))
    ref = np.sort_complex(sys.eig())
    for _ in range(200):
        got = np.sort_complex(sys.similarity_transform(_permutation()).eig())
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_eigenvalues_invariant_under_unit_changes():
    sys = StateSpace(_longitudinal_A(), np.array([[0.0], [-28.2], [-2.5], [0.0]]))
    ref = np.sort_complex(sys.eig())
    for _ in range(200):
        got = np.sort_complex(sys.similarity_transform(_unit_scaling()).eig())
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-11)


def test_frequency_response_invariant_under_reordering_and_units():
    sys = StateSpace(_longitudinal_A(), np.array([[0.0], [-28.2], [-2.5], [0.0]]),
                     C=np.array([[0.0, 0.0, 1.0, 0.0]]))
    w = np.logspace(-3, 2, 200)
    ref = sys.freqresp(1j * w)
    for make in (_permutation, _unit_scaling):
        for _ in range(50):
            got = sys.similarity_transform(make()).freqresp(1j * w)
            np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-12)


def test_general_transform_accuracy_is_conditioning_limited():
    sys = StateSpace(_longitudinal_A(), np.array([[0.0], [-28.2], [-2.5], [0.0]]))
    ref = np.sort_complex(sys.eig())

    def worst(max_cond):
        errs = []
        for _ in range(60):
            while True:
                T = RNG.standard_normal((4, 4))
                if np.linalg.cond(T) < max_cond:
                    break
            errs.append(np.max(np.abs(np.sort_complex(sys.similarity_transform(T).eig()) - ref)))
        return max(errs)

    tight, loose = worst(1e2), worst(1e3)
    assert tight < 1e-6, f"well-conditioned transform lost too much: {tight:.2e}"
    assert loose > tight, "expected accuracy to degrade with conditioning"
    assert loose < 1e-3, f"even an ill-conditioned basis should stay usable: {loose:.2e}"


def test_characteristic_polynomial_matches_sympy_symbolically():
    import sympy as sp

    syms = sp.symbols("x_u x_w z_u z_w m_u m_w m_q u0 g")
    x_u, x_w, z_u, z_w, m_u, m_w, m_q, u0, g = syms
    s = sp.Symbol("s")
    A = sp.Matrix([
        [x_u, x_w, 0, -g],
        [z_u, z_w, u0, 0],
        [m_u, m_w, m_q, 0],
        [0, 0, 1, 0],
    ])
    poly = sp.Poly(sp.expand((s * sp.eye(4) - A).det()), s)
    coeffs = [sp.lambdify(syms, c, "numpy") for c in poly.all_coeffs()]

    for _ in range(1000):
        vals = RNG.standard_normal(9)
        vals[7] = abs(vals[7]) * 500 + 100
        vals[8] = 32.174
        want = np.array([float(f(*vals)) for f in coeffs])
        num = np.array([[vals[0], vals[1], 0.0, -vals[8]],
                        [vals[2], vals[3], vals[7], 0.0],
                        [vals[4], vals[5], vals[6], 0.0],
                        [0.0, 0.0, 1.0, 0.0]])
        np.testing.assert_allclose(np.poly(num), want, rtol=1e-12, atol=1e-12)


def test_transfer_function_matches_direct_evaluation():
    sys = StateSpace(_longitudinal_A(), np.array([[0.0], [-28.2], [-2.5], [0.0]]),
                     C=np.array([[0.0, 0.0, 1.0, 0.0]]))
    num, den = sys.transfer_function()
    for s in (0.3 + 0.7j, -1.2 + 2.0j, 5.0 + 0.0j, 0.01 + 0.05j):
        direct = complex(sys.freqresp(np.array([s]))[0])
        poly = np.polyval(num, s) / np.polyval(den, s)
        assert poly == pytest.approx(direct, rel=1e-9, abs=1e-12)


def test_denominator_is_the_characteristic_polynomial():
    sys = StateSpace(_longitudinal_A(), np.array([[0.0], [-28.2], [-2.5], [0.0]]))
    _, den = sys.transfer_function()
    np.testing.assert_allclose(np.sort_complex(np.roots(den)),
                               np.sort_complex(sys.eig()), rtol=1e-9, atol=1e-9)


def test_zeros_match_planted_values():
    from scipy.signal import tf2ss

    num = np.poly([-0.5, -3.0])
    den = np.poly([-0.4 + 0.5j, -0.4 - 0.5j, -2.0 + 3.0j, -2.0 - 3.0j]).real
    A, B, C, D = tf2ss(num, den)
    got = zeros_of(StateSpace(A, B, C, D))
    got = np.sort_complex(got[np.abs(got) < 1e6])
    np.testing.assert_allclose(got.real, np.sort(np.array([-3.0, -0.5])), rtol=1e-8, atol=1e-8)


def test_mode_descriptors_are_exact_for_planted_roots():
    for wn, zeta in [(3.0, 0.6), (0.1, 0.05), (12.0, 0.9), (1.0, 0.0)]:
        lam = complex(-zeta * wn, wn * np.sqrt(max(1 - zeta ** 2, 0.0)))
        m = Mode(lam)
        assert m.wn_rad_s == pytest.approx(wn, rel=1e-12)
        assert m.zeta == pytest.approx(zeta, abs=1e-12)


def test_pairing_survives_near_degenerate_real_parts():
    a = complex(-0.5000000, 3.0)
    b = complex(-0.5000001, 0.2)
    w = np.array([a, np.conj(a), b, np.conj(b)])
    for _ in range(50):
        modes = pair_eigenvalues(RNG.permutation(w))
        wns = sorted(m.wn_rad_s for m in modes)
        assert len(modes) == 2
        assert wns[0] == pytest.approx(abs(b), rel=1e-9)
        assert wns[1] == pytest.approx(abs(a), rel=1e-9)


def test_pairing_handles_all_real_spectrum():
    modes = pair_eigenvalues(np.array([-8.57, -1.64, -0.2, -0.01], dtype=complex))
    assert len(modes) == 4
    assert all(not m.is_oscillatory for m in modes)


def test_time_to_double_for_a_divergent_root():
    m = Mode(complex(0.1, 0.0))
    assert m.time_to_double_s == pytest.approx(np.log(2) / 0.1, rel=1e-12)
    assert np.isinf(Mode(complex(-0.1, 0.0)).time_to_double_s)


def test_construction_rejects_shape_errors():
    with pytest.raises(ValueError):
        StateSpace(np.zeros((3, 4)), np.zeros((3, 1)))
    with pytest.raises(ValueError):
        StateSpace(np.eye(3), np.zeros((2, 1)))
    with pytest.raises(ValueError):
        StateSpace(np.eye(3), np.zeros((3, 1)), C=np.zeros((1, 2)))


def test_residue_path_agrees_with_the_per_frequency_solve():
    worst = 0.0
    for _ in range(60):
        n = int(RNG.integers(2, 9))
        A = RNG.standard_normal((n, n)) - 2.0 * np.eye(n)
        sys = StateSpace(A, RNG.standard_normal((n, 2)), RNG.standard_normal((3, n)),
                         RNG.standard_normal((3, 2)))
        w = np.logspace(-2, 2, 200)
        grid = sys.freqresp(1j * w, 1, 1)
        one_at_a_time = np.array([sys.freqresp(np.array([s]), 1, 1)[0] for s in 1j * w])
        worst = max(worst, float(np.max(np.abs(grid - one_at_a_time)
                                        / np.abs(one_at_a_time))))
    assert worst < 1e-10, worst


def test_a_defective_matrix_falls_back_instead_of_returning_garbage():
    J = np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, -1.0]])
    sys = StateSpace(J, np.array([[0.0], [0.0], [1.0]]), np.array([[1.0, 0.0, 0.0]]))
    w = np.logspace(-2, 2, 500)
    got = sys.freqresp(1j * w, 0, 0)
    exact = 1.0 / (1j * w + 1.0) ** 3
    assert np.max(np.abs(got - exact) / np.abs(exact)) < 1e-12


def test_freqresp_keeps_the_shape_it_was_given():
    A = _longitudinal_A()
    sys = StateSpace(A, np.array([[0.0], [-1.0], [-12.0], [0.0]]))
    assert sys.freqresp(1j * 1.0).shape == (1,)
    assert sys.freqresp(1j * np.linspace(0.1, 10, 50)).shape == (50,)
    grid = np.logspace(-2, 2, 40).reshape(4, 10)
    assert sys.freqresp(1j * grid).shape == (4, 10)


def test_d_term_reaches_the_residue_path():
    A = -np.diag([1.0, 2.0, 3.0])
    D = np.array([[0.7]])
    sys = StateSpace(A, np.ones((3, 1)), np.ones((1, 3)), D)
    w = np.logspace(2, 4, 64)
    assert np.allclose(sys.freqresp(1j * w, 0, 0)[-1], 0.7, atol=1e-3)
