import numpy as np
import pytest

from contract.contracts import Body, CaseSpec, Disk, Domain, Flow, Numerics, Time
from wakelab.solver import Solver, _disk_fraction

N = 16


def case(disks, n=N, lx=10.0, ly=6.0, re=200.0, u_inf=1.0, **kw):
    return CaseSpec(
        name="disc", kind="external",
        domain=Domain(lx=lx, ly=ly, nx=int(lx * n), ny=int(ly * n)),
        body=Body(kind="circle", x=1.0, y=ly / 2, d=1.0),
        flow=Flow(re=re, u_inf=u_inf),
        time=Time(t_end=1.0, t_stats_start=0.0),
        numerics=Numerics(ib="none", trigger_amp=0.0, penalty_iters=1, **kw),
        disks=disks,
    )


def thrust(disk, u_inf=1.0):
    return 0.5 * u_inf**2 * disk.ct * disk.span


def integral(s):
    return np.array([s.disk_fu.sum(), s.disk_fv.sum()]) * s.h**2


EXACT = 1e-15


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, 180.0, -47.0])
@pytest.mark.parametrize("shift", [0.0, 0.3, 0.5, 0.831])
def test_the_source_integrates_to_the_thrust(angle, shift):
    h = 1.0 / N
    disk = Disk(x=4.0 + shift * h, y=3.0 + shift * h, span=1.0,
                angle_deg=angle, ct=0.45, thickness=0.1)
    s = Solver(case([disk]))
    a = np.deg2rad(angle)
    want = thrust(disk) * np.array([np.cos(a), np.sin(a)])
    assert np.abs(integral(s) - want).max() < EXACT


def test_the_thrust_does_not_move_when_the_disc_slides_inside_a_cell():
    h = 1.0 / N
    got = []
    for shift in np.linspace(0.0, 1.0, 17):
        disk = Disk(x=4.0 + shift * h, y=3.0, span=1.0, ct=0.45)
        got.append(integral(Solver(case([disk])))[0])
    assert np.ptp(got) < EXACT
    assert abs(got[0] - thrust(Disk(x=0, y=0, span=1.0, ct=0.45))) < EXACT


@pytest.mark.parametrize("thickness", [0.4 / N, 1.0 / N, 0.1, 0.5])
def test_a_disc_thinner_than_a_cell_still_delivers_its_thrust(thickness):
    disk = Disk(x=4.0, y=3.0, span=1.0, ct=0.45, thickness=thickness)
    s = Solver(case([disk]))
    assert abs(integral(s)[0] - thrust(disk)) < EXACT


@pytest.mark.parametrize("u_inf", [0.5, 1.0, 2.5])
def test_the_thrust_goes_as_the_square_of_the_free_stream(u_inf):
    disk = Disk(x=4.0, y=3.0, span=1.0, ct=0.45)
    s = Solver(case([disk], u_inf=u_inf))
    assert abs(integral(s)[0] - thrust(disk, u_inf)) < EXACT


def test_two_discs_add_up():
    a = Disk(x=3.0, y=3.0, span=1.0, ct=0.45)
    b = Disk(x=6.0, y=3.0, span=0.6, angle_deg=90.0, ct=0.2)
    s = Solver(case([a, b]))
    assert abs(integral(s)[0] - thrust(a)) < EXACT
    assert abs(integral(s)[1] - thrust(b)) < EXACT


@pytest.mark.parametrize("angle", [0.0, 35.0])
def test_a_step_puts_that_momentum_into_the_field(angle):
    disk = Disk(x=4.0, y=3.0, span=1.0, angle_deg=angle, ct=0.45)
    s = Solver(case([disk]))
    before = np.array([s.u.sum(), s.v.sum()]) * s.h**2
    s.step()
    after = np.array([s.u.sum(), s.v.sum()]) * s.h**2

    px = s.h * (s.p[0, :].sum() + s.p[-1, :].sum())
    py = s.h * (s.p[:, -1].sum() - s.p[:, 0].sum())
    got = (after - before) / s.dt - np.array([px, -py])

    a = np.deg2rad(angle)
    want = thrust(disk) * np.array([np.cos(a), np.sin(a)])
    assert np.abs(got - want).max() < 1e-12


def test_the_disc_pushes_the_way_its_angle_says():
    push = Solver(case([Disk(x=4.0, y=3.0, span=1.0, ct=0.45)], n=8))
    brake = Solver(case([Disk(x=4.0, y=3.0, span=1.0, angle_deg=180.0, ct=0.45)], n=8))
    for _ in range(200):
        push.step()
        brake.step()
    j = push.ny // 2
    i = int(4.0 / push.h)
    assert push.u[i, j] > 1.0, "ct>0 at angle 0 accelerates the flow through it"
    assert brake.u[i, j] < 1.0, "the same disc turned around slows it"


@pytest.mark.parametrize("angle,across,along", [(0.0, 0.25, 1.0), (90.0, 1.0, 0.25)])
def test_the_span_is_across_the_axis_and_not_along_it(angle, across, along):
    h = 1.0 / N
    x, y = np.arange(129) * h, (np.arange(129) + 0.5) * h
    disk = Disk(x=4.0, y=3.0, span=1.0, angle_deg=angle, thickness=0.25)
    i, j = np.nonzero(_disk_fraction(disk, x, y, h))
    assert (np.ptp(i) + 1) * h == pytest.approx(across, abs=2 * h)
    assert (np.ptp(j) + 1) * h == pytest.approx(along, abs=2 * h)


def test_a_disc_that_misses_the_grid_refuses():
    disk = Disk(x=40.0, y=3.0, span=1.0, ct=0.45)
    with pytest.raises(ValueError, match="covers no interior cell"):
        Solver(case([disk]))


def test_a_cavity_refuses_a_disc():
    spec = CaseSpec(
        name="box", kind="cavity",
        domain=Domain(lx=1.0, ly=1.0, nx=32, ny=32),
        flow=Flow(re=100.0, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
        disks=[Disk(x=0.5, y=0.5, span=0.2, ct=0.4)],
    )
    with pytest.raises(ValueError, match="free stream"):
        Solver(spec)


def test_a_case_with_no_discs_is_untouched():
    s = Solver(case(None))
    assert s.disk_fu is None
    for _ in range(30):
        s.step()
    assert np.abs(s.u - 1.0).max() < 1e-10
    assert np.abs(s.v).max() < 1e-10


def test_the_box_counts_the_thrust_it_contains_and_no_more():
    from wakelab.forces import ControlVolume

    for dx, want in ((1.5, thrust(Disk(x=0, y=0, span=1.0, ct=0.45))), (6.0, 0.0)):
        s = Solver(case([Disk(x=4.0 + dx, y=3.0, span=1.0, ct=0.45)], lx=14.0))
        box = ControlVolume.around(4.0, 3.0, 1.0, s.h, s.nx, s.ny, 2.5)
        cv = ControlVolume(s.nx, s.ny, s.h, s.nu, box, s.disk_fu, s.disk_fv)
        assert cv.disk[0] == pytest.approx(want, abs=EXACT)
        assert cv.disk[1] == pytest.approx(0.0, abs=EXACT)


def test_the_two_force_routes_agree_wherever_the_disc_sits():
    from wakelab import cases

    got = {}
    for where, x in (("inside", 8.0), ("outside", 12.0)):
        spec = CaseSpec(
            name="cyl+disc", kind="external",
            domain=Domain(lx=15.0, ly=8.0, nx=90, ny=48),
            body=Body(kind="circle", x=6.0, y=4.0, d=1.0),
            flow=Flow(re=40.0, u_inf=1.0),
            time=Time(t_end=12.0, t_stats_start=7.0),
            numerics=Numerics(penalty_iters=2),
            disks=[Disk(x=x, y=4.0, span=1.0, ct=0.3)],
        )
        r = cases.run(spec)
        check = {c.id: c for c in r.validity.checks}["force_consistency"]
        got[where] = (r.scalars.cd_mean, r.perf["cd_cv"], check)

    for where, (cd_pen, cd_cv, check) in got.items():
        assert check.status == "OK", f"{where}: {check.measured:.3f}"
        assert abs(cd_cv - cd_pen) / cd_pen < 0.01, where

    pen_gap = got["inside"][0] - got["outside"][0]
    cv_gap = got["inside"][1] - got["outside"][1]
    assert cv_gap == pytest.approx(pen_gap, abs=0.01), "the two routes must move together"
    assert pen_gap > 0.02, "the disc has to actually change the drag, or this proves nothing"


def checks(spec):
    from wakelab import validity

    v = validity.assess(spec, max_cfl=0.4, max_div=1e-12, diffusion_number=0.08)
    return {c.id: c for c in v.checks}


@pytest.mark.parametrize("n", [16, 64])
def test_a_disc_never_reads_ok_however_fine_the_grid(n):
    got = checks(case([Disk(x=4.0, y=3.0, span=1.0, ct=0.45)], n=n))
    assert got["actuator_disc"].status == "UNVALIDATED"
    assert got["disc_resolution"].status == "OK"


@pytest.mark.parametrize("span,status", [(1.0, "OK"), (0.75, "OK"), (0.5, "MARGINAL"),
                                         (0.375, "MARGINAL"), (0.3, "INVALID")])
def test_the_span_check_counts_cells_not_diameters(span, status):
    got = checks(case([Disk(x=4.0, y=3.0, span=span, ct=0.45)]))
    assert got["disc_resolution"].measured == pytest.approx(span * N)
    assert got["disc_resolution"].status == status


def test_the_shortest_disc_is_the_one_reported():
    got = checks(case([Disk(x=3.0, y=3.0, span=1.0, ct=0.4),
                       Disk(x=6.0, y=3.0, span=0.3, ct=0.4)]))
    assert got["actuator_disc"].measured == 2.0
    assert got["disc_resolution"].measured == pytest.approx(0.3 * N)
    assert got["disc_resolution"].status == "INVALID"


def test_a_case_without_discs_says_nothing_about_them():
    got = checks(case(None))
    assert "actuator_disc" not in got
    assert "disc_resolution" not in got


def disc_only(span=1.0, n=N, lx=10.0, ly=6.0):
    return CaseSpec(
        name="bare disc", kind="external",
        domain=Domain(lx=lx, ly=ly, nx=int(lx * n), ny=int(ly * n)),
        flow=Flow(re=200.0, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
        numerics=Numerics(trigger_amp=0.0),
        disks=[Disk(x=4.0, y=ly / 2, span=span, ct=0.45)],
    )


def test_a_disc_with_no_body_runs():
    spec = disc_only()
    s = Solver(spec)
    assert s.h_ref == spec.disks[0].span, "the span is the only length there is"
    assert s.kick is None and s.n_bodies == 0
    assert not s.chi_u.any(), "nothing to penalise"

    for _ in range(50):
        fx, fy = s.step()
    assert fx == 0.0 and fy == 0.0, "no body, so the penalisation removes nothing"
    assert s.fx_body == [] and s.fy_body == []
    assert s.u[int(4.5 / s.h), s.ny // 2] > 1.0


def test_a_bare_disc_reports_a_sane_check_table():
    got = checks(disc_only())
    assert {"actuator_disc", "disc_resolution", "physics_regime", "cfl",
            "diffusion_number", "divergence"} <= set(got)
    assert not ({"resolution_body", "resolution_bl", "blockage", "domain_upstream",
                 "domain_downstream", "section_regime", "multi_body", "geometry",
                 "body_leakage"} & set(got))
    regime = got["physics_regime"]
    assert regime.status == "UNVALIDATED"
    assert "cylinder" not in (regime.threshold + regime.ref).lower()
    assert "disc" in regime.threshold

    from wakelab import validity

    v = validity.assess(disc_only(), max_cfl=0.4, max_div=1e-12,
                        diffusion_number=0.08, leak_max=0.0, leak_mean=0.0,
                        area_raster=0.0, area_nominal=0.0)
    ids = {c.id for c in v.checks}
    assert "body_leakage" not in ids
    assert "geometry" not in ids


def test_a_bare_disc_run_produces_a_result():
    from wakelab import cases

    spec = disc_only()
    spec.time.t_end, spec.time.t_stats_start = 2.0, 1.0
    r = cases.run(spec)
    assert r.scalars.cd_mean == 0.0, "the thrust is not the drag on a body"
    assert r.scalars.per_body is None and r.series.cd_body is None
    assert r.scalars.recirc_len is None, "measured from a body that is not there"

    got = {c.id: c for c in r.validity.checks}
    assert got["actuator_disc"].status == "UNVALIDATED", "no run clears the model"
    assert "body_leakage" not in got, "there is no body for anything to leak into"
    assert got["statistics"].status == "INVALID"


def test_the_disc_checks_carry_a_threshold_and_a_source():
    got = checks(case([Disk(x=4.0, y=3.0, span=1.0, ct=0.45)]))
    for cid in ("actuator_disc", "disc_resolution"):
        assert got[cid].threshold.strip(), f"{cid} compares against nothing"
        assert got[cid].ref.strip(), f"{cid} has a threshold with no stated source"


def _phase_sweep(thickness, span, h, hard):
    x = np.arange(65) * h
    y = (np.arange(65) + 0.5) * h
    got = []
    for sx in np.linspace(0.0, 1.0, 9)[:-1]:
        for sy in np.linspace(0.0, 1.0, 9)[:-1]:
            disk = Disk(x=1.0 + sx * h, y=1.0 + sy * h, span=span, thickness=thickness)
            w = _disk_fraction(disk, x, y, h)
            if hard:
                w = (w > 0.5).astype(float)
            got.append(w.sum() * h**2 / (span * thickness))
    return min(got), max(got)


def test_the_raw_fraction_over_counts_and_a_mask_is_far_worse():
    h = 1.0 / N
    soft = _phase_sweep(0.1, 1.0, h, hard=False)
    mask = _phase_sweep(0.1, 1.0, h, hard=True)
    assert soft == pytest.approx((1.0, 1.0234), abs=5e-4)
    assert mask == pytest.approx((0.5859, 1.25), abs=5e-4)


@pytest.mark.parametrize("cells,worst", [(0.4, 1.797), (0.5, 1.531), (0.8, 1.133),
                                         (1.0, 1.063), (1.6, 1.023), (4.0, 1.016)])
def test_the_over_count_is_one_sided_and_runs_away_below_one_cell(cells, worst):
    h = 1.0 / N
    lo, hi = _phase_sweep(cells * h, 1.0, h, hard=False)
    assert lo == pytest.approx(1.0, abs=1e-9), "the bias is one-sided"
    assert hi == pytest.approx(worst, abs=1e-3)
