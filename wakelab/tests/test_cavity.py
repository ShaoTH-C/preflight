import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from cavity import deviations, run  # noqa: E402

from wakelab import refdata  # noqa: E402


@pytest.fixture(scope="module")
def re100():
    s, _, rate = run(100, 48, quiet=True)
    assert rate < 1e-6, "did not reach steady state"
    return s


def test_matches_ghia_centreline_profiles(re100):
    du, dv, ku, kv = deviations(re100, 100)
    # measured 0.0089 and 0.0111 at 48 cells
    assert du[ku].max() < 0.012
    assert dv[kv].max() < 0.015


def test_divergence_is_at_machine_precision(re100):
    assert re100.max_div < 1e-12, "the transform Poisson solve is direct, not iterative"


@pytest.mark.slow
def test_the_suspect_ghia_station_is_the_reference_not_the_grid():
    idx = int(np.argmin(np.abs(refdata.GHIA_X - 0.9063)))
    gaps, others = [], []
    for n in (48, 96):
        s, _, rate = run(400, n, quiet=True)
        assert rate < 1e-6
        _, dv, _, kv = deviations(s, 400)
        gaps.append(float(dv[idx]))
        others.append(float(dv[kv].max()))

    assert others[1] < 0.5 * others[0], f"the rest of the column converges: {others}"
    assert min(gaps) > 10 * others[1], f"this station does not: {gaps} vs {others}"
    assert abs(gaps[0] - gaps[1]) < 0.1 * gaps[1], f"and barely moves: {gaps}"
