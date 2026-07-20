from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jsbsim")

from flyingqual.envelope import default_grid, sweep  # noqa: E402

ALTS = np.array([10000.0, 25000.0])
SPDS = np.array([280.0, 340.0])


@pytest.fixture(scope="module")
def b747():
    return sweep("B747", ALTS, SPDS)


def test_every_grid_point_is_accounted_for(b747):
    assert len(b747.points) == ALTS.size * SPDS.size
    assert b747.n_ok >= 3


def test_modes_are_physically_sensible_across_the_grid(b747):
    for p in b747.points:
        if not p.trustworthy or p.short_period is None:
            continue
        assert 0.5 < p.short_period.wn_rad_s < 5.0
        assert 0.1 < p.short_period.zeta < 1.0
        if p.phugoid is not None:
            assert 0.01 < p.phugoid.wn_rad_s < 0.5


def test_grid_has_nan_where_points_failed(b747):
    g = b747.grid(lambda p: p.short_period.wn_rad_s if p.short_period else None)
    assert g.shape == (ALTS.size, SPDS.size)
    assert np.isfinite(g).sum() == b747.n_trustworthy or np.isnan(g).any()


def test_failures_are_recorded_not_dropped():
    sw = sweep("B747", np.array([45000.0]), np.array([90.0]))
    assert len(sw.points) == 1
    p = sw.points[0]
    if not p.ok:
        assert p.reason, "a failed point must carry a reason"


def test_default_grid_shapes():
    a, v = default_grid("B747", n_alt=5, n_speed=6)
    assert a.size == 5 and v.size == 6
    a, v = default_grid("no_such_model", n_alt=3, n_speed=4)
    assert a.size == 3 and v.size == 4


def test_summary_mentions_the_counts(b747):
    s = b747.summary()
    assert "trustworthy" in s and "B747" in s
