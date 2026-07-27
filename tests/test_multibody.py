import numpy as np
import pytest

import wakelab
from wakelab import geometry


def wing_and_tail(gap=4.0):
    return (
        wakelab.Body(kind="naca", x=6.0, y=6.0, d=1.0, naca="2412", angle_deg=4.0),
        wakelab.Body(kind="naca", x=6.0 + gap, y=6.0, d=0.4, naca="0009", angle_deg=-2.0),
    )


def test_the_union_covers_both_and_only_both():
    wing, tail = wing_and_tail()
    h = 1.0 / 16
    x = (np.arange(round(14 / h)) + 0.5) * h
    y = (np.arange(round(12 / h)) + 0.5) * h

    a = geometry.volume_fraction(wing, x, y, h)
    b = geometry.volume_fraction(tail, x, y, h)
    both = geometry.volume_fraction([wing, tail], x, y, h)

    assert both.sum() * h**2 == pytest.approx((a.sum() + b.sum()) * h**2, rel=1e-9)
    assert np.all(both >= np.maximum(a, b) - 1e-12)
    assert both.max() <= 1.0


def test_one_body_in_a_list_is_the_same_as_one_body():
    wing, _ = wing_and_tail()
    h = 1.0 / 24
    x = (np.arange(round(10 / h)) + 0.5) * h
    y = (np.arange(round(8 / h)) + 0.5) * h
    assert np.array_equal(
        geometry.volume_fraction(wing, x, y, h),
        geometry.volume_fraction([wing], x, y, h),
    )


def spec_with(extra):
    wing, tail = wing_and_tail()
    h = 1.0 / 12
    nx, ny = round(16 / h), round(12 / h)
    return wakelab.CaseSpec(
        name="tandem", kind="external",
        domain=wakelab.Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=wing,
        extra=[tail] if extra else None,
        flow=wakelab.Flow(re=100.0, u_inf=1.0),
        time=wakelab.Time(t_end=1.0, t_stats_start=0.0),
    )


def test_a_second_body_makes_the_coefficients_unvalidated():
    single = {c.id: c for c in wakelab.assess(
        spec_with(False), max_cfl=0.4, max_div=1e-12, diffusion_number=0.08).checks}
    assert "multi_body" not in single

    pair = {c.id: c for c in wakelab.assess(
        spec_with(True), max_cfl=0.4, max_div=1e-12, diffusion_number=0.08).checks}
    assert pair["multi_body"].status == "UNVALIDATED"
    assert pair["multi_body"].measured == 2.0


def test_resolution_is_measured_on_the_body_that_is_worst_off():
    assess = lambda s: {c.id: c for c in wakelab.assess(
        s, max_cfl=0.4, max_div=1e-12, diffusion_number=0.08).checks}

    wing = assess(spec_with(False))["resolution_body"].measured
    pair = assess(spec_with(True))["resolution_body"].measured

    assert wing == pytest.approx(0.12 * 12, rel=0.02)
    assert pair == pytest.approx(0.09 * 0.4 * 12, rel=0.02)
    assert pair < wing
    assert "the narrowest body" in assess(spec_with(True))["resolution_body"].note


def test_the_spec_round_trips_with_extra_bodies():
    import json

    from contract.contracts import CaseSpec

    spec = spec_with(True)
    again = CaseSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert again.hash() == spec.hash()
    assert len(again.bodies) == 2
    assert again.extra[0].naca == "0009"


def test_the_second_body_is_actually_in_the_solve():
    from wakelab.solver import Solver

    def drag_after(steps, extra):
        s = Solver(spec_with(extra))
        fx = 0.0
        for _ in range(steps):
            fx, _ = s.step()
        return fx

    alone, pair = drag_after(300, False), drag_after(300, True)
    assert pair > alone * 1.05, f"tail added nothing: {alone:.5f} -> {pair:.5f}"
