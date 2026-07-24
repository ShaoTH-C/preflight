from __future__ import annotations

import numpy as np
import pytest

from flyingqual import specdb
from flyingqual.classify import (
    GUARANTEED_INSIDE_SIGMAS,
    Classification,
    Verdict,
    boundary_crossing_width,
    classify_point,
    classify_scalar,
    combine,
)

CAP = specdb.CAP_ZETA_CAT_B
# L1 [0.30, 2.0], L2 [0.20, 2.0], L3 [0.15, inf)
LADDER = specdb.scalar_ladder("zeta_sp", "B", "I")


def _prov():
    return specdb.Provenance("MIL-F-8785C", "C", "test", 1, "synthetic fixture")


def _rung(lo, hi, level, metric="zeta_sp"):
    return specdb.ScalarRequirement(metric, lo, hi, "-", level, "*", ("*",), _prov())


@pytest.mark.parametrize("value,expected", [
    (0.50, Verdict.LEVEL_1), (0.30, Verdict.LEVEL_1), (0.25, Verdict.LEVEL_2),
    (0.20, Verdict.LEVEL_2), (0.17, Verdict.LEVEL_3), (0.15, Verdict.LEVEL_3),
    (0.10, Verdict.WORSE_THAN_LEVEL_3),
    # Table IV has no upper limit for Level 3
    (2.5, Verdict.LEVEL_3),
])
def test_with_no_uncertainty_it_reduces_to_interval_membership(value, expected):
    assert classify_scalar(value, LADDER).verdict is expected


@pytest.mark.parametrize("value", [0.05, 0.15, 0.2, 0.3, 0.45, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("sigma", [0.0, 0.01, 0.05, 0.2])
def test_probabilities_are_a_distribution_for_every_input(value, sigma):
    p = classify_scalar(value, LADDER, value_sigma=sigma).probabilities
    assert sum(p.values()) == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in p.values())


def test_a_value_on_a_boundary_gets_the_better_level():
    assert classify_scalar(0.30, LADDER).verdict is Verdict.LEVEL_1
    assert classify_scalar(0.30 - 1e-9, LADDER).verdict is Verdict.LEVEL_2


def test_a_bar_straddling_a_threshold_comes_back_uncertain():
    assert classify_scalar(0.305, LADDER, value_sigma=0.0).verdict is Verdict.LEVEL_1
    assert classify_scalar(0.305, LADDER, value_sigma=0.05).is_uncertain


def test_margin_is_in_sigmas_and_infinite_without_them():
    assert classify_scalar(0.5, LADDER).margin_sigmas == float("inf")
    r = classify_scalar(0.40, LADDER, value_sigma=0.02)
    assert r.margin_sigmas == pytest.approx(5.0, rel=1e-6)


def test_levels_are_forced_to_nest_even_if_the_database_is_wrong():
    bad = [_rung(0.10, 2.0, 1), _rung(0.30, 1.0, 2), _rung(0.05, 5.0, 3)]
    p = classify_scalar(0.20, bad, value_sigma=0.02).probabilities
    assert all(v >= 0.0 for v in p.values())
    assert sum(p.values()) == pytest.approx(1.0)


def test_a_ladder_that_cannot_reach_level_1_is_refused():
    with pytest.raises(ValueError, match="unreachable"):
        classify_scalar(0.25, [_rung(0.20, 2.0, 2), _rung(0.15, None, 3)])


def test_a_ladder_that_repeats_a_level_is_refused():
    with pytest.raises(ValueError, match="repeats"):
        classify_scalar(0.25, [_rung(0.30, 2.0, 1), _rung(0.31, 2.0, 1)])


def test_a_ladder_mixing_metrics_is_refused():
    with pytest.raises(ValueError, match="mixes metrics"):
        classify_scalar(0.25, [_rung(0.30, 2.0, 1), _rung(0.20, 2.0, 2, metric="zeta_p")])


def test_a_negative_sigma_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        classify_scalar(0.25, LADDER, value_sigma=-0.1)


def test_an_empty_ladder_is_refused():
    with pytest.raises(ValueError, match="no requirement"):
        classify_scalar(0.25, [])


@pytest.mark.parametrize("value", [0.12, 0.18, 0.25, 0.33, 0.45, 0.8])
def test_a_wider_error_bar_never_buys_more_confidence_in_the_best_level(value):
    best = classify_scalar(value, LADDER).most_likely
    previous = 1.1
    for sigma in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4):
        p = classify_scalar(value, LADDER, value_sigma=sigma).probabilities[best]
        assert p <= previous + 1e-9, f"P({best.name}) rose at sigma={sigma}"
        previous = p


def test_a_one_sided_requirement_is_handled():
    r = classify_scalar(0.16, LADDER, value_sigma=0.01)
    assert r.probabilities[Verdict.LEVEL_3] > 0.0


def test_the_verdict_carries_its_provenance():
    assert "3.2.2.1.2" in classify_scalar(0.4, LADDER).note


@pytest.mark.parametrize("point", [
    (0.50, np.log10(0.5)), (0.32, np.log10(0.5)), (0.26, np.log10(0.5)),
    (0.35, np.log10(0.10)), (0.10, np.log10(0.001)),
])
def test_the_verdict_does_not_depend_on_the_seed(point):
    verdicts = {classify_point(point, CAP, seed=s).verdict for s in range(20)}
    assert len(verdicts) == 1, f"{point} gave {[v.name for v in verdicts]}"


def test_probabilities_sum_to_one_and_exclude_the_uncertain_state():
    r = classify_point((0.32, np.log10(0.5)), CAP, n_draws=4000)
    assert sum(r.probabilities.values()) == pytest.approx(1.0)
    assert Verdict.WITHIN_DIGITIZATION_UNCERTAINTY not in r.probabilities


def test_a_point_clear_of_every_boundary_skips_the_monte_carlo():
    r = classify_point((0.9, np.log10(0.5)), CAP)
    assert r.n_draws == 0
    assert r.margin_sigmas >= GUARANTEED_INSIDE_SIGMAS
    assert "Monte Carlo skipped" in r.note


def test_the_short_circuit_agrees_with_a_large_monte_carlo():
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(60):
        pt = (float(rng.uniform(0.05, 0.9)), float(rng.uniform(-1.6, 1.4)))
        quick = classify_point(pt, CAP, seed=0)
        if quick.n_draws:
            continue
        checked += 1
        for seed in (3, 7, 11):
            big = classify_point(pt, CAP, n_draws=8000, vertex_sigma_scale=1.0, seed=seed)
            assert big.verdict is quick.verdict, pt
    assert checked > 5, "the short circuit never fired; the test proved nothing"


def test_treating_the_boundary_as_exact_removes_the_uncertainty():
    exact = classify_point((0.32, np.log10(0.5)), CAP, vertex_sigma_scale=0.0)
    assert exact.verdict is Verdict.LEVEL_1
    assert classify_point((0.32, np.log10(0.5)), CAP).is_uncertain


def test_input_sigma_alone_can_make_a_decided_point_uncertain():
    pt = (0.9, np.log10(0.5))
    assert classify_point(pt, CAP, vertex_sigma_scale=0.0).verdict is Verdict.LEVEL_1
    assert classify_point(pt, CAP, vertex_sigma_scale=0.0, input_sigma=0.6).is_uncertain


def test_a_provisional_boundary_says_so_in_every_result():
    assert classify_point((0.5, 0.0), CAP).provisional
    assert "PROVISIONAL" in classify_point((0.32, np.log10(0.5)), CAP).summary()


def test_correlated_tracing_error_keeps_the_levels_nested():
    b2, b3 = CAP.by_level(2), CAP.by_level(3)
    n = 4000
    for correlation, floor in ((0.0, 0.50), (1.0, 0.999)):
        rng = np.random.default_rng(0)
        shared = rng.standard_normal((n, 1, 2)) if correlation else None

        def draw(b, _c=correlation, _s=shared, _r=rng):
            v = b.vertices + _r.normal(size=(n, b.n_vertices, 2)) * b.sigma * np.sqrt(1 - _c)
            return v if _s is None else v + _s * b.sigma.mean(axis=0) * np.sqrt(_c)

        v2, v3 = draw(b2), draw(b3)
        nested = np.ones(n, bool)
        for k in range(b2.n_vertices):
            nested &= specdb.points_in_polygon(v3, v2[:, k, :])
        assert nested.mean() >= floor, f"correlation={correlation}: {nested.mean():.3f}"


def test_the_correlation_model_moves_the_probabilities_but_not_the_verdict():
    pt = (0.26, np.log10(0.5))
    results = [classify_point(pt, CAP, n_draws=8000, correlation=c) for c in (0.0, 0.5, 1.0)]
    assert {r.verdict for r in results} == {Verdict.WITHIN_DIGITIZATION_UNCERTAINTY}
    p1 = [r.probabilities[Verdict.LEVEL_1] for r in results]
    assert p1[0] < p1[-1] - 0.03, f"the correlation model should matter, got {p1}"


def test_an_out_of_range_correlation_is_refused():
    with pytest.raises(ValueError, match="correlation"):
        classify_point((0.3, 0.0), CAP, correlation=1.5)


def test_bad_monte_carlo_settings_are_refused():
    with pytest.raises(ValueError, match="n_draws"):
        classify_point((0.3, 0.0), CAP, n_draws=0)
    with pytest.raises(ValueError, match="vertex_sigma_scale"):
        classify_point((0.3, 0.0), CAP, vertex_sigma_scale=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        classify_point((0.3, 0.0), CAP, input_sigma=-0.1)
    with pytest.raises(ValueError, match="length-2"):
        classify_point((0.3, 0.0), CAP, input_sigma=[0.1, 0.2, 0.3])


def test_combining_one_result_returns_it():
    r = classify_scalar(0.32, LADDER, value_sigma=0.03)
    c = combine([r])
    assert c.verdict is r.verdict
    for v in r.probabilities:
        assert c.probabilities[v] == pytest.approx(r.probabilities[v])


def test_combining_takes_the_worst_component():
    good = classify_scalar(0.60, LADDER)
    bad = classify_scalar(0.17, LADDER)
    assert combine([good, bad]).verdict is Verdict.LEVEL_3


def test_combining_an_empty_sequence_is_refused():
    with pytest.raises(ValueError, match="at least one"):
        combine([])


def test_combining_correlated_dutch_roll_checks_barely_moves_the_answer():
    lam = -0.20 + 1.05j
    zeta_d = float(-lam.real / abs(lam))
    wn_d = float(abs(lam))
    parts = [
        classify_scalar(zeta_d, specdb.scalar_ladder("zeta_d", "B", "I"), value_sigma=0.02),
        classify_scalar(zeta_d * wn_d, specdb.scalar_ladder("zeta_d_wn_d", "B", "I"),
                        value_sigma=0.02),
        classify_scalar(wn_d, specdb.scalar_ladder("wn_d", "B", "I"), value_sigma=0.05),
    ]
    worst = min(p.probabilities[Verdict.LEVEL_1] for p in parts)
    assert combine(parts).probabilities[Verdict.LEVEL_1] == pytest.approx(worst, abs=0.002)


def test_the_uncertain_band_is_a_contiguous_interval_around_the_boundary():
    lo, hi, width = boundary_crossing_width(CAP, 0, np.linspace(0.15, 0.50, 40),
                                            np.log10(0.5), n_draws=2000)
    assert np.isfinite(width) and width > 0
    assert lo < 0.30 < hi, f"the Level 1 zeta edge at 0.30 should sit inside [{lo}, {hi}]"


def test_a_sweep_that_never_enters_the_band_returns_nan():
    lo, hi, width = boundary_crossing_width(CAP, 0, np.linspace(0.8, 0.9, 5), np.log10(0.5),
                                            n_draws=500)
    assert np.isnan(lo) and np.isnan(hi) and np.isnan(width)


def test_classification_repr_and_summary_are_informative():
    r = classify_scalar(0.32, LADDER, value_sigma=0.03)
    assert isinstance(r, Classification)
    assert "LEVEL_1" in r.summary()
    assert "n_draws" in repr(r)
