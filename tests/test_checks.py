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
        "actuator_disc", "disc_resolution",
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
