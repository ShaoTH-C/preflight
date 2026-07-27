import numpy as np
import pytest

import wakelab
from wakelab.forces import ControlVolume
from wakelab.solver import Solver


def case(iters, re=20.0, cells=8):
    h = 1.0 / cells
    nx, ny = round(14 / h), round(10 / h)
    return wakelab.CaseSpec(
        name=f"cv{iters}",
        kind="external",
        domain=wakelab.Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=wakelab.Body(kind="circle", x=4.0, y=ny * h / 2, d=1.0),
        flow=wakelab.Flow(re=re, u_inf=1.0, walls="slip"),
        time=wakelab.Time(t_end=25.0, t_stats_start=20.0),
        numerics=wakelab.Numerics(penalty_iters=iters, trigger_amp=0.0),
    )


def force_pair(iters):
    spec = case(iters)
    s = Solver(spec)
    cv = ControlVolume(s.nx, s.ny, s.h, s.nu,
                       ControlVolume.around(spec.body.x, spec.body.y, spec.body.d,
                                            s.h, s.nx, s.ny))
    fx = 0.0
    got = None
    while s.t < spec.time.t_end:
        fx, fy = s.step()
        got = cv.force(s.u, s.v, s.p, s.dt)
    return s.coefficients(fx, 0.0)[0], s.coefficients(got[0], got[1])[0]


@pytest.mark.parametrize("iters", [1, 2, 4])
def test_the_two_force_routes_agree_for_any_penalty_iteration_count(iters):
    pen, cv = force_pair(iters)
    assert abs(cv - pen) / abs(pen) < 0.01, f"iters={iters}: {pen:.4f} vs {cv:.4f}"


@pytest.mark.slow
def test_mirroring_the_body_mirrors_the_lift():
    from wakelab import geometry

    h = 1.0 / 12
    nx, ny = round(16 / h), round(12 / h)
    up = geometry.contour(wakelab.Body(kind="naca", x=0, y=0, d=1, naca="6409"))
    down = up * np.array([1.0, -1.0])

    def lift(points):
        spec = wakelab.CaseSpec(
            name="mirror", kind="external",
            domain=wakelab.Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
            body=wakelab.Body(kind="polygon", x=5.0, y=ny * h / 2, d=1.0,
                              points=points.tolist()),
            flow=wakelab.Flow(re=60.0, u_inf=1.0, walls="slip"),
            time=wakelab.Time(t_end=20.0, t_stats_start=14.0),
            numerics=wakelab.Numerics(trigger_amp=0.0),
        )
        return wakelab.run(spec, sample_every=4).scalars.cl_mean

    a, b = lift(up), lift(down)
    assert abs(a) > 0.01, "the case has to actually lift, or this proves nothing"
    assert abs(a + b) < 1e-9 * abs(a), f"{a:+.6f} vs {b:+.6f}"


@pytest.mark.slow
def test_the_leak_biases_drag_until_the_penalty_loop_converges():
    cds = [force_pair(k)[0] for k in (1, 2, 4)]
    steps = np.abs(np.diff(cds))
    assert steps[1] < steps[0], f"should be settling, got {cds}"
