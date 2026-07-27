import numpy as np
import pytest

from contract.contracts import Body, CaseSpec, Domain, Flow, Numerics, Time
from wakelab.solver import Solver


def external(nx=48, ny=32, re=40.0, **kw):
    h = 0.25
    return CaseSpec(
        name="t",
        kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=3.0, y=ny * h / 2, d=1.0),
        flow=Flow(re=re, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
        numerics=Numerics(**kw),
    )


def cavity(n=32, re=100.0):
    return CaseSpec(
        name="t",
        kind="cavity",
        domain=Domain(lx=1.0, ly=1.0, nx=n, ny=n),
        flow=Flow(re=re, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
    )


def divergence(s):
    return (s.u[1:, :] - s.u[:-1, :]) / s.h + (s.v[:, 1:] - s.v[:, :-1]) / s.h


@pytest.mark.parametrize("spec", [external(), cavity()])
def test_velocity_is_divergence_free_after_every_step(spec):
    s = Solver(spec)
    for _ in range(20):
        s.step()
        assert np.abs(divergence(s)).max() < 1e-10


def test_uniform_stream_is_preserved_without_a_body():
    s = Solver(external(ib="none", trigger_amp=0.0))
    for _ in range(30):
        s.step()
    assert np.abs(s.u - 1.0).max() < 1e-10
    assert np.abs(s.v).max() < 1e-10


def test_unimplemented_inlet_refuses_instead_of_running_something_else():
    spec = external()
    spec.flow.inlet = "parabolic"
    with pytest.raises(NotImplementedError):
        Solver(spec)


@pytest.mark.parametrize("iters,tol", [(1, 0.07), (4, 0.01)])
def test_penalty_iterations_close_the_leak(iters, tol):
    s = Solver(external(re=20.0, penalty_iters=iters))
    for _ in range(200):
        s.step()
    deep = s.chi_u > 0.99
    assert np.abs(s.u[deep]).max() < tol


def test_eta_does_not_control_the_leak():
    out = []
    for eta in (1e-4, 1e-6):
        s = Solver(external(re=20.0, eta=eta, penalty_iters=1))
        for _ in range(200):
            s.step()
        out.append(np.abs(s.u[s.chi_u > 0.99]).max())
    assert abs(out[0] - out[1]) < 1e-6


def test_drag_is_positive_and_lift_is_small_early_on():
    spec = external(re=20.0, trigger_amp=0.0)
    s = Solver(spec)
    fx = fy = 0.0
    for _ in range(200):
        fx, fy = s.step()
    cd, cl = s.coefficients(fx, fy)
    assert cd > 0.5
    assert abs(cl) < 0.05 * cd, "symmetric case with no trigger should not lift"


def test_lid_drives_the_cavity_the_right_way():
    s = Solver(cavity())
    for _ in range(400):
        s.step()
    _, y, u_vert, _ = s.centreline_profiles()
    assert u_vert[-1] > 0.3, "flow near the lid must follow it"
    assert u_vert[len(u_vert) // 3] < 0.0, "return flow lower down"


def test_runs_are_reproducible():
    a, b = Solver(external()), Solver(external())
    for _ in range(25):
        fa = a.step()
        fb = b.step()
    assert fa == fb
    assert np.array_equal(a.u, b.u)


@pytest.mark.parametrize("re", [1.0, 20.0, 100.0])
def test_dt_stays_inside_the_ab2_diffusion_limit(re):
    s = Solver(external(re=re))
    assert s.diffusion_number <= 0.125


def test_an_explicit_dt_past_the_limit_is_refused_up_front():
    spec = external(re=20.0)
    spec.time.dt = 0.126 * spec.domain.h**2 / spec.nu
    with pytest.raises(ValueError, match="diffusion number"):
        Solver(spec)

    spec.time.dt = 0.124 * spec.domain.h**2 / spec.nu
    Solver(spec)


def test_blowup_raises_instead_of_returning_nan():
    spec = external(re=200.0)
    spec.time.dt = 6.0 * spec.domain.h / spec.flow.u_inf
    s = Solver(spec)
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError):
        for _ in range(4000):
            s.step()


def test_control_volume_box_rejects_the_domain_edge():
    from wakelab.forces import ControlVolume

    with pytest.raises(ValueError):
        ControlVolume(32, 32, 0.1, 0.01, (0, 10, 5, 20))
