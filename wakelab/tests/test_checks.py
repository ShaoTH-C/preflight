import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import pytest
from checks import every_check  # noqa: E402

from contract.contracts import STATUS_ORDER  # noqa: E402

CHECKS = every_check()


def test_the_expected_checks_are_all_reachable():
    ids = {c.id for c in CHECKS}
    assert ids == {
        "cfl", "diffusion_number", "divergence", "physics_regime",
        "resolution_body", "resolution_bl", "section_regime", "blockage",
        "domain_upstream", "domain_downstream", "geometry", "body_leakage",
        "statistics", "shedding_peak", "force_consistency", "multi_body",
        "actuator_disc", "disc_resolution", "plan_view",
    }, ids


def test_no_check_is_out_of_reach_of_the_probe_cases():
    from checks import declared_ids  # noqa: E402

    assert declared_ids() - {c.id for c in CHECKS} == set()


def test_an_aerofoil_has_no_reynolds_number_where_everything_passes():
    from contract.contracts import Body, CaseSpec, Domain, Flow, Time
    from wakelab import validity

    def verdicts(re):
        spec = CaseSpec(
            name="foil", kind="external",
            domain=Domain(lx=20.0, ly=12.0, nx=320, ny=192),
            body=Body(kind="naca", x=6.0, y=6.0, d=1.0, naca="0012"),
            flow=Flow(re=re, u_inf=1.0),
            time=Time(t_end=1.0, t_stats_start=0.0),
        )
        v = validity.assess(spec, max_cfl=0.4, max_div=1e-12, diffusion_number=0.08)
        got = {c.id: c.status for c in v.checks}
        return got["section_regime"], got["physics_regime"]

    assert verdicts(60) == ("INVALID", "OK")
    assert verdicts(5000) == ("OK", "UNVALIDATED")
    for re in (60, 150, 500, 1000, 5000):
        assert verdicts(re) != ("OK", "OK"), f"Re={re} should not clear both"


def test_the_plan_view_slope_factors_are_the_helmbold_formula():
    import math

    def over_2d(a):
        return (2.0 + math.sqrt(a * a + 4.0)) / a

    assert f"{over_2d(1.2):.2f}" == "3.61"
    assert f"{over_2d(1.8):.2f}" == "2.61"

    check = {c.id: c for c in CHECKS}["plan_view"]
    assert "3.61 at A=1.2 and 2.61 at A=1.8" in check.ref
    assert "1.2 to 1.8" in check.note and "3.6 to 2.6" in check.note
    assert check.status == "UNVALIDATED"


def test_the_disc_spread_numbers_agree_with_each_other():
    spans = (4, 6, 8, 12, 16, 24)
    spread = (4.9, 3.2, 2.4, 1.6, 1.2, 0.9)
    product = (0.196, 0.192, 0.190, 0.193, 0.199, 0.216)

    check = {c.id: c for c in CHECKS}["disc_resolution"]
    assert " / ".join(str(n) for n in spans) + " cells" in check.ref
    assert " / ".join(str(s) for s in spread) + "% of the" in check.ref
    assert " / ".join(f"{p:.3f}" for p in product) in check.ref

    for n, s, p in zip(spans, spread, product):
        assert p == pytest.approx(s / 100 * n, abs=0.05 / 100 * n), f"span {n}"

    assert min(product) == product[2], "shallowest at 8 cells"
    assert max(product) == product[-1], "worst at the widest disc"
    assert f"between {min(product) * 100:.0f} and {max(product) * 100:.0f}%" \
        in check.note

    assert f"12 is the choice that {spread[3]}% is tolerable" in check.ref
    assert f"6 that {spread[1]}% is not" in check.ref


def test_the_naca_6409_thickness_in_the_resolution_comment_is_the_real_one():
    import numpy as np

    from contract.contracts import Body
    from wakelab import geometry

    def across(code):
        poly = geometry.contour(Body(kind="naca", x=0, y=0, d=1.0, naca=code))
        return float(min(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))) * 16

    assert f"{across('6409'):.1f}" == "1.9"
    assert f"{across('0009'):.1f}" == "1.4", "the number the comment used to quote"

    src = (Path(__file__).resolve().parents[1] / "wakelab/validity.py").read_text(
        encoding="utf-8")
    assert "6409 at 16 cells per chord is 1.9 cells across" in src


def test_an_outline_that_encloses_no_area_is_invalid_not_absent():
    from contract.contracts import Body, CaseSpec, Domain, Flow, Time
    from wakelab import geometry, validity

    crossed = [[-0.5, -0.25], [0.5, 0.2500001], [0.5, -0.25], [-0.5, 0.25]]
    body = Body(kind="polygon", x=8.0, y=6.0, d=1.0, points=crossed)
    assert 0 < geometry.nominal_area(body) < 1e-6, "the residue this exists for"

    spec = CaseSpec(
        name="crossed", kind="external",
        domain=Domain(lx=20.0, ly=12.0, nx=400, ny=240),
        body=body,
        flow=Flow(re=100.0, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
    )
    got = {c.id: c for c in validity.assess(
        spec, max_cfl=0.4, max_div=1e-12, diffusion_number=0.08,
        area_raster=0.25, area_nominal=geometry.nominal_area(body)).checks}

    assert got["geometry"].status == "INVALID"
    assert got["geometry"].measured is None, "no garbage ratio in the table"
    assert "encloses no area" in got["geometry"].note

    square = [[-0.5, -0.25], [0.5, 0.25], [0.5, -0.25], [-0.5, 0.25]]
    exact = Body(kind="polygon", x=8.0, y=6.0, d=1.0, points=square)
    assert geometry.nominal_area(exact) == 0.0
    spec.body = exact
    still = {c.id: c for c in validity.assess(
        spec, max_cfl=0.4, max_div=1e-12, diffusion_number=0.08,
        area_raster=0.25, area_nominal=0.0).checks}
    assert still["geometry"].status == "INVALID"


def test_a_body_smaller_than_a_cell_takes_the_same_branch():
    from contract.contracts import Body, CaseSpec, Domain, Flow, Time
    from wakelab import geometry, validity

    spec = CaseSpec(
        name="tiny", kind="external",
        domain=Domain(lx=20.0, ly=12.0, nx=100, ny=60),
        body=Body(kind="circle", x=8.0, y=6.0, d=0.1),
        flow=Flow(re=100.0, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
    )
    got = {c.id: c for c in validity.assess(
        spec, max_cfl=0.4, max_div=1e-12, diffusion_number=0.08,
        area_raster=0.0, area_nominal=geometry.nominal_area(spec.body)).checks}
    assert got["geometry"].status == "INVALID"


def test_the_domain_bands_are_measured_on_the_worst_body_not_the_first():
    from contract.contracts import Body, CaseSpec, Domain, Flow, Time
    from wakelab import validity

    def assess(extra):
        spec = CaseSpec(
            name="tandem", kind="external",
            domain=Domain(lx=20.0, ly=12.0, nx=320, ny=192),
            body=Body(kind="circle", x=6.0, y=6.0, d=1.0),
            extra=extra,
            flow=Flow(re=100.0, u_inf=1.0),
            time=Time(t_end=1.0, t_stats_start=0.0),
        )
        return {c.id: c for c in validity.assess(
            spec, max_cfl=0.4, max_div=1e-12, diffusion_number=0.08).checks}

    alone = assess(None)
    assert alone["domain_downstream"].measured == 14.0
    assert alone["domain_downstream"].status == "OK"

    pair = assess([Body(kind="circle", x=14.0, y=6.0, d=1.0)])
    assert pair["domain_downstream"].measured == 6.0
    assert pair["domain_downstream"].status == "INVALID"
    assert "the worst body" in pair["domain_downstream"].note
    assert "the worst body" not in alone["domain_downstream"].note


def test_the_worst_body_is_the_worst_ratio_not_the_nearest_edge():
    from contract.contracts import Body, CaseSpec, Domain, Flow, Time
    from wakelab import validity

    spec = CaseSpec(
        name="ratio", kind="external",
        domain=Domain(lx=40.0, ly=24.0, nx=640, ny=384),
        body=Body(kind="circle", x=5.0, y=12.0, d=0.5),
        extra=[Body(kind="circle", x=6.0, y=12.0, d=1.0)],
        flow=Flow(re=100.0, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
    )
    got = {c.id: c for c in validity.assess(
        spec, max_cfl=0.4, max_div=1e-12, diffusion_number=0.08).checks}

    assert got["domain_upstream"].measured == 6.0
    assert got["blockage"].measured == pytest.approx(1.0 / 24)


def test_a_top_view_never_reads_ok():
    from contract.contracts import Body, CaseSpec, Domain, Flow, Time
    from wakelab import validity

    def spec(view):
        return CaseSpec(
            name="plan", kind="external", view=view,
            domain=Domain(lx=40.0, ly=24.0, nx=1280, ny=768),
            body=Body(kind="circle", x=12.0, y=12.0, d=1.0),
            flow=Flow(re=100.0, u_inf=1.0),
            time=Time(t_end=1.0, t_stats_start=0.0),
        )

    clean = dict(max_cfl=0.4, max_div=1e-12, diffusion_number=0.08, steady=True,
                 cd_pen=1.0, cd_cv=1.0, leak_max=0.0, leak_mean=0.0)
    side = validity.assess(spec("side"), **clean)
    assert side.verdict == "OK", [c.id for c in side.checks if c.status != "OK"]

    top = validity.assess(spec("top"), **clean)
    assert top.verdict == "UNVALIDATED"
    assert [c.id for c in top.checks if c.status != "OK"] == ["plan_view"]


@pytest.mark.parametrize("c", CHECKS, ids=lambda c: c.id)
def test_a_check_carries_its_threshold_and_source(c):
    assert c.threshold.strip(), f"{c.id} compares against nothing"
    assert c.status in STATUS_ORDER
    if c.id == "statistics" and c.measured is None:
        return
    assert c.ref.strip(), f"{c.id} has a threshold with no stated source"


def test_provisional_thresholds_are_declared_not_disguised():
    provisional = {c.id for c in CHECKS if c.ref.startswith("PROVISIONAL")}
    assert provisional == {
        "resolution_body", "resolution_bl", "statistics",
    }, provisional
