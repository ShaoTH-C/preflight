import numpy as np
import pytest

from wakelab import analysis


def tangential_field(nx, ny, h, x0, y0, ut):
    def build(x, y):
        X, Y = np.meshgrid(x, y, indexing="ij")
        dx, dy = X - x0, Y - y0
        th = np.arctan2(dy, dx)
        m = ut(np.hypot(dx, dy), th)
        return -m * np.sin(th), m * np.cos(th)

    u = build(np.arange(nx + 1) * h, (np.arange(ny) + 0.5) * h)[0]
    v = build((np.arange(nx) + 0.5) * h, np.arange(ny + 1) * h)[1]
    return u, v


def planted(slope_deg_per_d=0.0, theta_s=53.5, n=16):
    h = 1.0 / n
    nx, ny = round(12.0 / h), round(8.0 / h)
    x0, y0 = 4.0, ny * h / 2

    def ut(r, th):
        return np.sin(np.deg2rad(theta_s) + np.deg2rad(slope_deg_per_d) * (r - 0.5) - th)

    u, v = tangential_field(nx, ny, h, x0, y0, ut)
    return analysis.separation_angle(u, v, h, x0, y0, 1.0)


def test_separation_angle_is_measured_from_the_rear_stagnation_point():
    got = planted()
    assert got["resolved"]
    assert abs(got["angle_deg"] - 53.5) < 0.01
    assert got["spread_deg"] < 0.06


def test_separation_angle_refuses_a_single_value_when_the_radii_disagree():
    got = planted(slope_deg_per_d=20.0)
    assert all(a is not None for a in got["per_k"].values())
    assert got["spread_deg"] > analysis.SEP_SPREAD_LIMIT
    assert not got["resolved"]
    assert got["angle_deg"] is None


def test_separation_angle_reports_nothing_when_the_flow_never_reverses():
    h = 1.0 / 16
    nx, ny = round(12.0 / h), round(8.0 / h)
    u, v = tangential_field(nx, ny, h, 4.0, ny * h / 2,
                            lambda r, th: -np.ones_like(th))
    got = analysis.separation_angle(u, v, h, 4.0, ny * h / 2, 1.0)
    assert set(got["per_k"].values()) == {None}
    assert got["spread_deg"] is None
    assert not got["resolved"]


@pytest.mark.slow
def test_re40_separation_angle_does_not_resolve_on_a_penalised_body():
    from contract.contracts import Body, CaseSpec, Domain, Flow, Numerics, Time
    from wakelab.solver import Solver

    h = 1.0 / 12
    nx, ny = round(20.0 / h), round(12.0 / h)
    spec = CaseSpec(
        name="re40_sep", kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=6.0, y=ny * h / 2, d=1.0),
        flow=Flow(re=40.0, u_inf=1.0, walls="slip"),
        time=Time(t_end=60.0, t_stats_start=0.0),
        numerics=Numerics(),
    )
    s = Solver(spec)
    while s.t < spec.time.t_end:
        s.step()

    got = analysis.separation_angle(s.u, s.v, s.h, spec.body.x, spec.body.y, spec.body.d)
    angles = [got["per_k"][k] for k in analysis.SEP_RADII]
    assert all(a is not None for a in angles)
    assert angles == sorted(angles, reverse=True), "further out reads as earlier separation"
    assert got["spread_deg"] == pytest.approx(8.478, abs=0.05)
    assert not got["resolved"]
    assert got["angle_deg"] is None


def test_recirculation_length_finds_the_planted_crossing():
    h, nx, ny = 0.1, 200, 120
    i = np.arange(nx + 1)[:, None]
    j = np.arange(ny)[None, :]
    u = 0.3 * (i * h - 8.37) + 0.002 * (j - 60)
    assert analysis.recirculation_length(u, h, 6.0, 6.0, 1.0) == pytest.approx(1.87)
