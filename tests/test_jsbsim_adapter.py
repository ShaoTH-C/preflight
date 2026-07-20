from __future__ import annotations

import numpy as np
import pytest

jsbsim = pytest.importorskip("jsbsim")

from flyingqual.adapters.jsbsim_adapter import (  # noqa: E402
    augmentation_report,
    available_models,
    linearize,
    trim,
)
from flyingqual.lti import pair_eigenvalues  # noqa: E402

# jets only, piston models lose engine state going through ic/*
CLEAN = [("B747", 20000, 350), ("f16", 10000, 300)]


def test_models_are_bundled_with_the_wheel():
    models = available_models()
    assert len(models) > 40
    for m in ("B747", "f16", "c172p"):
        assert m in models


@pytest.mark.parametrize("model,alt,kcas", CLEAN, ids=[c[0] for c in CLEAN])
def test_trim_converges(model, alt, kcas):
    _, x0, u0, _ = trim(model, alt, kcas)
    assert x0[0] > 100.0
    assert 0.0 <= u0["fcs/throttle-cmd-norm[0]"] <= 1.0


@pytest.mark.parametrize("model,alt,kcas", CLEAN, ids=[c[0] for c in CLEAN])
def test_theta_dot_row_is_exact(model, alt, kcas):
    r = linearize(model, alt, kcas)
    assert r.theta_dot_row_error < 1e-9, (
        f"{model}: theta-dot row off by {r.theta_dot_row_error:.2e}; "
        "the ic round-trip is not reproducing the commanded state"
    )


@pytest.mark.parametrize("model,alt,kcas", CLEAN, ids=[c[0] for c in CLEAN])
def test_reconstructed_trim_is_actually_trimmed(model, alt, kcas):
    r = linearize(model, alt, kcas)
    assert r.trim_residual < 1e-2, f"{model}: residual {r.trim_residual:.3g} ft/s^2"
    assert r.trustworthy


def test_piston_model_is_flagged_not_silently_wrong():
    r = linearize("c172p", 5000, 100)
    assert not r.trustworthy
    assert r.trim_residual > 1e-2
    assert any("prop/piston" in n or "trim residual" in n for n in r.notes)


def test_jacobian_is_not_all_zeros():
    A = linearize("B747", 20000, 350).sys.A
    assert np.abs(A[1, 1]) > 1e-3            # Z_w
    assert np.abs(A[2, 1]) > 1e-6            # M_w
    assert np.abs(A[0, 3]) > 1.0             # -g cos(theta)


def test_step_size_convergence_plateaus():
    vals = []
    for s in (4.0, 2.0, 1.0, 0.5):
        vals.append(linearize("B747", 20000, 350, step_scale=s).sys.A[1, 1])
    vals = np.array(vals)
    spread = np.max(np.abs(vals - vals[-1]))
    assert spread < 1e-3 * abs(vals[-1]) + 1e-6, f"A[1,1] over step scales: {vals}"

    ratios = vals[:-1] / vals[1:]
    assert np.all(np.abs(ratios - 2.0) > 0.5), f"looks like a 1/h artefact: {ratios}"


def test_b747_modes_match_published_ranges():
    # Etkin & Reid B747 cruise: short period near 1 rad/s, phugoid near 0.07
    r = linearize("B747", 20000, 350)
    modes = [m for m in pair_eigenvalues(r.sys.eig()) if m.is_oscillatory]
    assert len(modes) == 2
    sp, ph = sorted(modes, key=lambda m: -m.wn_rad_s)
    assert 0.8 < sp.wn_rad_s < 2.5, f"short period wn={sp.wn_rad_s:.3f}"
    assert 0.25 < sp.zeta < 0.85, f"short period zeta={sp.zeta:.3f}"
    assert 0.02 < ph.wn_rad_s < 0.12, f"phugoid wn={ph.wn_rad_s:.4f}"
    assert 0.0 < ph.zeta < 0.20, f"phugoid zeta={ph.zeta:.4f}"


def test_augmentation_report_distinguishes_pitch_from_lateral():
    b747 = augmentation_report("B747")
    assert b747["lateral_augmentation"], "expected B747 to expose a yaw damper"
    assert not b747["pitch_augmented"]
    assert augmentation_report("f16")["n_fcs_properties"] > 50


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        linearize("definitely_not_an_aircraft", 10000, 250)
