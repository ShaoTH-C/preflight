from __future__ import annotations

import hashlib

import numpy as np
import pytest

from flyingqual import specdb
from flyingqual.classify import Verdict, classify_scalar

CATEGORIES = ("A", "B", "C")

# changes with every requirement row added
LADDER_FINGERPRINT = "1cf43846284486d7ea1e16c29a06eadc811b7552a30ae7e37095bf5102bee886"
LADDER_FINGERPRINT_ROWS = 395


def _ladder_fingerprint(**kw) -> tuple[str, int]:
    rows: list[str] = []
    for metric in specdb.metrics_available():
        for category in CATEGORIES:
            for cls in specdb.ALL_CLASSES:
                try:
                    lad = specdb.scalar_ladder(metric, category, cls, **kw)
                except (KeyError, specdb.SpecError) as exc:
                    rows.append(f"{metric}|{category}|{cls}|refused:{type(exc).__name__}")
                    continue
                for r in lad:
                    rows.append(f"{metric}|{category}|{cls}|{r.level}|{r.lo}|{r.hi}|"
                                f"{r.units}|{r.note}|{r.provenance.cite()}")
    return hashlib.sha256("\n".join(rows).encode()).hexdigest(), len(rows)


def test_the_shipped_database_is_internally_consistent():
    assert specdb.check_consistency(specdb.SCALAR_REQUIREMENTS, strict=False) == []


def test_every_lookup_reaches_level_1():
    assert specdb.check_ladders(strict=False) == []


@pytest.mark.parametrize("aircraft_class", specdb.ALL_CLASSES)
def test_roll_mode_level_1_is_reachable_for_every_class(aircraft_class):
    lad = specdb.scalar_ladder("tau_R", "A", aircraft_class)
    assert classify_scalar(0.8, lad).verdict is Verdict.LEVEL_1


def test_class_ii_rows_cover_both_basings():
    lad_parent = specdb.scalar_ladder("tau_R", "A", "II")
    for child in ("II-L", "II-C"):
        assert [r.hi for r in specdb.scalar_ladder("tau_R", "A", child)] == \
               [r.hi for r in lad_parent]


def test_a_bare_class_ii_query_is_refused_where_the_spec_distinguishes_basing():
    with pytest.raises(specdb.SpecError, match="subdivided"):
        specdb.scalar_ladder("zeta_d", "C", "II")


def test_metrics_that_legitimately_stop_short_still_resolve():
    assert [r.level for r in specdb.scalar_ladder("zeta_p", "B", "I")] == [1, 2]
    assert [r.level for r in specdb.scalar_ladder("T2_p", "B", "I")] == [3]


def test_ties_are_broken_toward_the_stricter_row():
    lad = specdb.scalar_ladder("zeta_d", "A", "IV")
    assert lad[0].lo == pytest.approx(0.40)


def test_a_restricted_threshold_carries_its_restriction_into_the_verdict():
    r = classify_scalar(0.25, specdb.scalar_ladder("zeta_d", "A", "IV"))
    assert "CO and GA" in r.note


def test_naming_no_flight_phase_reproduces_the_ladders_from_before_phases_existed():
    assert _ladder_fingerprint() == (LADDER_FINGERPRINT, LADDER_FINGERPRINT_ROWS)
    assert _ladder_fingerprint(flight_phase=None) == (LADDER_FINGERPRINT,
                                                      LADDER_FINGERPRINT_ROWS)


@pytest.mark.parametrize("phase", ["CO", "GA"])
def test_naming_the_restricted_phase_keeps_the_stricter_row(phase):
    lad = specdb.scalar_ladder("zeta_d", "A", "IV", phase)
    assert lad[0].lo == pytest.approx(0.40)
    assert lad[0].flight_phases == ("CO", "GA")


@pytest.mark.parametrize("phase", ["CR", "TF", "RR"])
def test_naming_another_phase_in_the_category_drops_the_restricted_row(phase):
    lad = specdb.scalar_ladder("zeta_d", "A", "IV", phase)
    assert lad[0].lo == pytest.approx(0.19)
    assert lad[0].flight_phases is None
    assert "CO and GA" not in lad[0].note


def test_an_unrestricted_row_survives_every_phase():
    unrestricted = specdb.scalar_ladder("zeta_sp", "B", "I")
    for phase in (None, *specdb.phases_named(), "CR", "PA"):
        assert [r.lo for r in specdb.scalar_ladder("zeta_sp", "B", "I", phase)] == \
               [r.lo for r in unrestricted]


def test_a_phase_lookup_still_reaches_every_level():
    assert specdb.check_ladders(strict=False) == []
    assert specdb.phases_named() == ("CO", "GA")


def test_a_row_restricted_to_no_phase_at_all_is_refused():
    with pytest.raises(specdb.SpecError, match="flight_phases"):
        specdb.ScalarRequirement("m", 0.0, 1.0, "-", 1, "*", ("*",), _prov(), flight_phases=())
    with pytest.raises(specdb.SpecError, match="blank flight phase"):
        specdb.ScalarRequirement("m", 0.0, 1.0, "-", 1, "*", ("*",), _prov(),
                                 flight_phases=("CO", " "))


def test_levels_defined_is_the_reference_a_lookup_is_checked_against():
    assert specdb.levels_defined("tau_R") == {1, 2, 3}
    assert specdb.levels_defined("T2_p") == {3}
    assert specdb.levels_defined("nonexistent") == frozenset()


@pytest.mark.parametrize("metric", specdb.metrics_available())
def test_every_ladder_nests(metric):
    for category in CATEGORIES:
        for cls in specdb.ALL_CLASSES:
            try:
                lad = specdb.scalar_ladder(metric, category, cls)
            except (KeyError, specdb.SpecError):
                continue
            for tighter, looser in zip(lad, lad[1:], strict=False):
                if looser.lo is not None:
                    assert tighter.lo is not None and tighter.lo >= looser.lo
                if looser.hi is not None:
                    assert tighter.hi is not None and tighter.hi <= looser.hi


def test_provenance_is_a_construction_precondition():
    for field, bad in (("document", ""), ("revision", " "), ("paragraph", ""),
                       ("transcribed_from", "")):
        kw = dict(document="d", revision="r", paragraph="p", page=1, transcribed_from="t")
        kw[field] = bad
        with pytest.raises(specdb.SpecError):
            specdb.Provenance(**kw)


def test_page_must_be_a_positive_int_and_a_bool_is_not_one():
    ok = dict(document="d", revision="r", paragraph="p", transcribed_from="t")
    with pytest.raises(specdb.SpecError):
        specdb.Provenance(page=0, **ok)
    with pytest.raises(specdb.SpecError):
        specdb.Provenance(page=True, **ok)


def _prov():
    return specdb.Provenance("MIL-F-8785C", "C", "test", 1, "synthetic fixture")


def test_an_interval_unbounded_on_both_sides_is_not_a_requirement():
    with pytest.raises(specdb.SpecError):
        specdb.ScalarRequirement("m", None, None, "-", 1, "*", ("*",), _prov())


def test_an_inverted_interval_is_rejected_at_construction():
    with pytest.raises(specdb.SpecError, match="exceeds"):
        specdb.ScalarRequirement("m", 2.0, 1.0, "-", 1, "*", ("*",), _prov())


def test_disputed_requires_a_note():
    with pytest.raises(specdb.SpecError):
        specdb.ScalarRequirement("m", 0.0, 1.0, "-", 1, "*", ("*",), _prov(), disputed=True)


def test_unknown_class_and_category_are_rejected():
    with pytest.raises(specdb.SpecError):
        specdb.ScalarRequirement("m", 0.0, 1.0, "-", 1, "D", ("*",), _prov())
    with pytest.raises(specdb.SpecError):
        specdb.ScalarRequirement("m", 0.0, 1.0, "-", 1, "*", ("V",), _prov())


def test_points_in_polygon_is_orientation_invariant():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    pts = np.array([[0.5, 0.5], [1.5, 0.5], [-0.1, 0.5], [0.5, 2.0]])
    assert np.array_equal(specdb.points_in_polygon(square, pts),
                          specdb.points_in_polygon(square[::-1], pts))
    assert specdb.points_in_polygon(square, pts).tolist() == [True, False, False, False]


def test_points_in_polygon_broadcasts_over_a_stack_of_polygons():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    stack = square[None, :, :] + np.array([[[0.0, 0.0]], [[2.0, 0.0]]])
    pts = np.array([[0.5, 0.5], [0.5, 0.5]])
    assert specdb.points_in_polygon(stack, pts).tolist() == [True, False]


def test_a_self_intersecting_boundary_is_caught():
    bowtie = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert not specdb.polygon_is_simple(bowtie)
    b = specdb.TracedBoundary(1, "B", ("*",), bowtie, 0.01, _prov())
    assert any("self-intersecting" in p for p in specdb.check_consistency(b, strict=False))


def test_a_provisional_boundary_with_zero_sigma_claims_false_precision():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    b = specdb.TracedBoundary(1, "B", ("*",), square, 0.0, _prov(), provisional=True)
    assert any("false precision" in p for p in specdb.check_consistency(b, strict=False))


def test_non_nested_levels_are_caught_by_the_boundary_set_check():
    inner = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
    outer = np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]])
    bs = specdb.BoundarySet(
        "probe", "x", "y",
        (specdb.TracedBoundary(1, "B", ("*",), inner, 0.01, _prov()),
         specdb.TracedBoundary(2, "B", ("*",), outer, 0.01, _prov())))
    assert any("not nested" in p for p in specdb.check_consistency(bs, strict=False))


def test_the_shipped_cap_boundary_nests_and_is_flagged_provisional():
    assert specdb.check_consistency(specdb.CAP_ZETA_CAT_B, strict=False) == []
    assert specdb.CAP_ZETA_CAT_B.provisional
    assert "PLACEHOLDER" in specdb.CAP_ZETA_CAT_B.note


def test_to_cap_plane_refuses_a_non_positive_cap():
    with pytest.raises(specdb.SpecError):
        specdb.to_cap_plane(0.5, 0.0)


def test_sixty_requirements_ship_and_every_one_cites_a_page():
    assert len(specdb.SCALAR_REQUIREMENTS) == 60
    for r in specdb.SCALAR_REQUIREMENTS:
        assert r.provenance.document == "MIL-F-8785C"
        assert r.provenance.page > 0
        assert r.provenance.cite()
