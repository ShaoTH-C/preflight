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
        "resolution_body", "resolution_bl", "blockage", "domain_upstream",
        "domain_downstream", "geometry", "body_leakage", "statistics",
        "shedding_peak", "force_consistency",
    }, ids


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
        "resolution_body", "resolution_bl",
        "domain_upstream", "domain_downstream", "statistics",
    }, provisional
