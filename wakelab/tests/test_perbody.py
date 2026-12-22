import numpy as np
import pytest

import wakelab
from wakelab import geometry
from wakelab.solver import Solver

H = 1.0 / 8
NX, NY = round(14 / H), round(10 / H)
STEPS = 200


def spec(extra=None):
    return wakelab.CaseSpec(
        name="split", kind="external",
        domain=wakelab.Domain(lx=NX * H, ly=NY * H, nx=NX, ny=NY),
        body=wakelab.Body(kind="circle", x=4.0, y=NY * H / 2, d=1.0),
        extra=extra,
        flow=wakelab.Flow(re=40.0, u_inf=1.0),
        time=wakelab.Time(t_end=1.0, t_stats_start=0.0),
        numerics=wakelab.Numerics(trigger_amp=0.0),
    )


TAIL = [wakelab.Body(kind="circle", x=8.0, y=NY * H / 2, d=0.5)]
TWIN = [wakelab.Body(kind="circle", x=4.0, y=NY * H / 2, d=1.0)]


def run(extra=None, steps=STEPS):
    s = Solver(spec(extra))
    fx = fy = 0.0
    for _ in range(steps):
        fx, fy = s.step()
    return s, fx, fy


# from the solver before the force was split per body
ALONE_FX = 0.9357125131009525
PAIR_FX = 1.2153026691737523


def test_one_body_still_sums_the_way_it_always_did():
    s, fx, fy = run()
    assert fx == ALONE_FX
    assert s.fx_body == [fx] and s.fy_body == [fy]


def test_two_bodies_do_not_move_the_total_either():
    _, fx, _ = run(TAIL)
    assert fx == PAIR_FX


def test_the_parts_add_up_to_the_total():
    s, fx, fy = run(TAIL)
    assert sum(s.fx_body) == pytest.approx(fx, rel=1e-11)
    assert sum(s.fy_body) == pytest.approx(fy, abs=1e-14)
    assert min(s.fx_body) > 0.05 * fx, "both bodies have to carry some of it"


def test_a_cell_goes_to_the_body_it_is_inside():
    s = Solver(spec(TAIL))
    xu = np.arange(s.nx + 1) * s.h
    yu = (np.arange(s.ny) + 0.5) * s.h
    own = s.own_u.reshape(s.chi_u.shape)

    support = [geometry.volume_fraction(b, xu, yu, s.h) > 0 for b in s.spec.bodies]
    assert not (support[0] & support[1]).any(), "the case has to be disjoint"
    for k, inside in enumerate(support):
        assert inside.sum() > 10
        assert np.all(own[inside] == k)


def test_bodies_on_top_of_each_other_go_to_the_first_one():
    s, fx, _ = run(TWIN)
    assert fx == ALONE_FX
    assert s.fx_body[1] == 0.0 and s.fy_body[1] == 0.0
    assert s.fx_body[0] == pytest.approx(fx, rel=1e-11)


def test_each_body_is_divided_by_its_own_reference_length():
    s, fx, fy = run(TAIL)
    assert s.h_ref_body == [1.0, 0.5]
    cds = s.body_coefficients(s.fx_body, s.fy_body)
    total = sum(cd * hr for (cd, _), hr in zip(cds, s.h_ref_body)) / s.h_ref
    assert total == pytest.approx(s.coefficients(fx, fy)[0], rel=1e-11)


def test_the_result_carries_a_series_and_a_summary_per_body():
    r = wakelab.run(short(TAIL))
    assert r.series.cd_body is not None and len(r.series.cd_body) == 2
    assert len(r.series.cd_body[0]) == len(r.series.t)
    assert r.scalars.per_body is not None and len(r.scalars.per_body) == 2

    wing, tail = r.scalars.per_body
    assert (wing.ref, wing.h_ref) == ("frontal", 1.0)
    assert (tail.ref, tail.h_ref) == ("frontal", 0.5)
    assert wing.cd_mean != tail.cd_mean
    for b in (wing, tail):
        assert b.cd_mean is not None and b.cl_rms is not None


def test_the_geometry_check_adds_up_every_body():
    def area_error(extra=None):
        checks = wakelab.run(short(extra)).validity.checks
        return next(c.measured for c in checks if c.id == "geometry")

    copy = wakelab.Body(kind="circle", x=9.0, y=NY * H / 2, d=1.0)
    assert area_error([copy]) == pytest.approx(area_error(), rel=1e-9)


def test_one_body_reports_no_per_body_anything():
    r = wakelab.run(short())
    assert r.series.cd_body is None and r.series.cl_body is None
    assert r.scalars.per_body is None


def short(extra=None):
    s = spec(extra)
    s.time.t_end, s.time.t_stats_start = 4.0, 2.0
    return s
