from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

EVERYSPEC_8785C = "https://everyspec.com/MIL-SPECS/MIL-SPECS-MIL-F/MIL-F-8785C.028392.pdf"

SOURCING_CAVEAT = (
    "Single-source. Read first-hand off the everyspec.com scan of MIL-F-8785C (5 Nov 1980). "
    "No independent second document was consulted, so transcription errors would not have "
    "been caught by cross-checking."
)

TRACING_PROCEDURE = """\
Replacing a placeholder boundary with a real tracing
---------------------------------------------------
1. Get the page image at >=300 dpi. For MIL-F-8785C figures 1-3 that is the everyspec scan;
   for MIL-STD-1797A use the DTIC copy. Record the exact file hash in `transcribed_from`.
2. Establish the axis transform from at least four printed gridline labels per axis, not two.
   Both axes on these figures are logarithmic; fit in log10 space and report the residual.
   A fit residual above ~0.5% of a decade means the scan is skewed -- deskew first.
3. Trace the Level boundary as a polyline, sampling more densely where curvature is high.
   Trace the same curve three times in separate sittings.
4. Per-vertex sigma is the observed spread across the three tracings, added in quadrature
   with half the drawn line width converted to data units. The line on these scans is thick;
   half-linewidth typically dominates and is not negligible.
5. Check nesting (Level 1 inside Level 2 inside Level 3) with `check_consistency` before
   shipping. Coincident edges are legal, crossings are not.
6. Set `provisional=False` only once steps 1-5 are done and `transcribed_from` names the
   image, the operator, and the date.
"""

ALL_CLASSES: tuple[str, ...] = ("I", "II", "II-L", "II-C", "III", "IV")

# MIL-F-8785C 1.3, land and carrier based. Table VII says II and means both
_CLASS_CHILDREN: dict[str, tuple[str, ...]] = {"II": ("II-L", "II-C")}


def _class_matches(row_classes: Sequence[str], query: str) -> bool:
    if "*" in row_classes or query in row_classes:
        return True
    return any(query in kids and parent in row_classes
               for parent, kids in _CLASS_CHILDREN.items())


class SpecError(ValueError):
    pass


class SpecConsistencyError(SpecError):
    pass


@dataclass(frozen=True)
class Provenance:
    document: str
    revision: str
    paragraph: str
    page: int
    transcribed_from: str
    retrieved_from: str = ""

    def __post_init__(self) -> None:
        for name in ("document", "revision", "paragraph", "transcribed_from"):
            if not str(getattr(self, name)).strip():
                raise SpecError(f"provenance.{name} is mandatory and was empty or blank")
        if not isinstance(self.page, int) or isinstance(self.page, bool) or self.page <= 0:
            raise SpecError(f"provenance.page must be a positive int, got {self.page!r}")

    def cite(self) -> str:
        return f"{self.document} (rev {self.revision}) para {self.paragraph} p.{self.page}"


def _check_common(prov: object, category: str, level: int, classes: Sequence[str]) -> None:
    if not isinstance(prov, Provenance):
        raise SpecError("provenance is mandatory and must be a Provenance instance")
    if category not in ("A", "B", "C", "*"):
        raise SpecError(f"category must be one of A, B, C, * -- got {category!r}")
    if level not in (1, 2, 3):
        raise SpecError(f"level must be 1, 2 or 3 -- got {level!r}")
    if not classes:
        raise SpecError("aircraft_class must name at least one class (or '*')")
    for c in classes:
        if c != "*" and c not in ALL_CLASSES:
            raise SpecError(f"unknown aircraft class {c!r}")


@dataclass(frozen=True)
class ScalarRequirement:
    metric: str
    lo: float | None
    hi: float | None
    units: str
    level: int
    category: str
    aircraft_class: tuple[str, ...]
    provenance: Provenance
    flight_phases: tuple[str, ...] | None = None
    note: str = ""
    disputed: bool = False
    dispute_note: str = ""

    confidence: str = "high"

    def __post_init__(self) -> None:
        _check_common(self.provenance, self.category, self.level, self.aircraft_class)
        if not self.metric.strip():
            raise SpecError("metric name is mandatory")
        if self.lo is None and self.hi is None:
            raise SpecError(
                f"{self.metric}: an interval unbounded on both sides is not a requirement")
        if self.lo is not None and self.hi is not None and self.lo > self.hi:
            raise SpecError(f"{self.metric}: lo={self.lo} exceeds hi={self.hi}")
        if self.disputed and not self.dispute_note.strip():
            raise SpecError(f"{self.metric}: disputed=True requires a dispute_note")
        if self.flight_phases is not None:
            if not self.flight_phases:
                raise SpecError(f"{self.metric}: flight_phases must name a phase, or be None "
                                "for a row stated across the whole category")
            for p in self.flight_phases:
                if not str(p).strip():
                    raise SpecError(f"{self.metric}: blank flight phase name")

    def contains(self, value: float) -> bool:
        if self.lo is not None and value < self.lo:
            return False
        return not (self.hi is not None and value > self.hi)

    def applies_to(self, category: str, aircraft_class: str,
                   flight_phase: str | None = None) -> bool:
        # no phase given means unknown, so the restricted rows stay in
        cat_ok = self.category == "*" or self.category == category
        phase_ok = (self.flight_phases is None or flight_phase is None
                    or flight_phase in self.flight_phases)
        return cat_ok and phase_ok and _class_matches(self.aircraft_class, aircraft_class)

    def __repr__(self) -> str:
        lo = "-inf" if self.lo is None else f"{self.lo:g}"
        hi = "+inf" if self.hi is None else f"{self.hi:g}"
        return (f"ScalarRequirement({self.metric} in [{lo}, {hi}] {self.units}, "
                f"L{self.level}, cat {self.category}, {self.provenance.cite()})")


@dataclass(frozen=True)
class TracedBoundary:
    """sigma is one standard deviation of the tracing, per vertex and axis."""

    level: int
    category: str
    aircraft_class: tuple[str, ...]
    vertices: np.ndarray
    sigma: np.ndarray
    provenance: Provenance
    provisional: bool = True
    note: str = ""

    confidence: str = "low"

    def __post_init__(self) -> None:
        _check_common(self.provenance, self.category, self.level, self.aircraft_class)
        v = np.atleast_2d(np.asarray(self.vertices, float))
        if v.ndim != 2 or v.shape[1] != 2:
            raise SpecError(f"vertices must be (n, 2), got {v.shape}")
        if len(v) < 3:
            raise SpecError(f"a boundary needs at least 3 vertices, got {len(v)}")
        s = np.asarray(self.sigma, float)
        if s.ndim == 0:
            s = np.full(v.shape, float(s))
        elif s.ndim == 1 and len(s) == len(v):
            s = np.repeat(s[:, None], 2, axis=1)
        elif s.shape != v.shape:
            try:
                s = np.broadcast_to(s, v.shape).copy()
            except ValueError:
                raise SpecError(
                    f"sigma must broadcast to {v.shape}, got {np.shape(self.sigma)}") from None
        if np.any(s < 0):
            raise SpecError("sigma must be non-negative")
        if not np.all(np.isfinite(v)):
            raise SpecError("vertices must be finite")
        object.__setattr__(self, "vertices", v)
        object.__setattr__(self, "sigma", s)

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    def contains(self, points: np.ndarray) -> np.ndarray:
        return points_in_polygon(self.vertices, np.asarray(points, float))

    def __repr__(self) -> str:
        tag = "PROVISIONAL" if self.provisional else "traced"
        return (f"TracedBoundary(L{self.level}, cat {self.category}, {self.n_vertices} verts, "
                f"{tag}, sigma~{self.sigma.mean():.3g}, {self.provenance.cite()})")


@dataclass(frozen=True)
class BoundarySet:
    name: str
    x_metric: str
    y_metric: str
    boundaries: tuple[TracedBoundary, ...]
    note: str = ""

    def __post_init__(self) -> None:
        if not self.boundaries:
            raise SpecError(f"{self.name}: a BoundarySet needs at least one boundary")
        levels = [b.level for b in self.boundaries]
        if len(set(levels)) != len(levels):
            raise SpecError(f"{self.name}: duplicate levels {sorted(levels)}")
        object.__setattr__(self, "boundaries",
                           tuple(sorted(self.boundaries, key=lambda b: b.level)))

    @property
    def provisional(self) -> bool:
        return any(b.provisional for b in self.boundaries)

    def by_level(self, level: int) -> TracedBoundary:
        for b in self.boundaries:
            if b.level == level:
                return b
        raise KeyError(f"{self.name}: no Level {level} boundary")

    def levels(self) -> tuple[int, ...]:
        return tuple(b.level for b in self.boundaries)


def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _segments_properly_cross(p1, p2, p3, p4) -> bool:
    # touching is fine, Category B Levels 1 and 2 share the zeta = 2.0 edge
    d1, d2 = _orient(p3, p4, p1), _orient(p3, p4, p2)
    d3, d4 = _orient(p1, p2, p3), _orient(p1, p2, p4)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def polygon_is_simple(vertices: np.ndarray) -> bool:
    v = np.asarray(vertices, float)
    n = len(v)
    if n < 3:
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if j == i or j == (i + 1) % n or i == (j + 1) % n:
                continue
            if _segments_properly_cross(v[i], v[(i + 1) % n], v[j], v[(j + 1) % n]):
                return False
    return True


def points_in_polygon(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    # half open, a point exactly on an edge can read either way
    poly = np.asarray(polygon, float)
    pts = np.asarray(points, float)
    x = pts[..., 0][..., None]
    y = pts[..., 1][..., None]
    xi, yi = poly[..., :, 0], poly[..., :, 1]
    xj, yj = np.roll(xi, -1, axis=-1), np.roll(yi, -1, axis=-1)
    straddle = (yi > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
    hits = straddle & (x < x_cross)
    return np.count_nonzero(hits, axis=-1) % 2 == 1


def _polygon_within(inner: np.ndarray, outer: np.ndarray, tol: float) -> list[str]:
    problems: list[str] = []
    inside = points_in_polygon(outer, inner)
    if not np.all(inside):
        bad = np.flatnonzero(~inside)
        really_out = [k for k in bad if _distance_to_polygon(outer, inner[k]) > tol]
        if really_out:
            problems.append(
                f"{len(really_out)} inner vertex/vertices lie outside the outer boundary "
                f"(first at index {really_out[0]}, {inner[really_out[0]]})")
    for i in range(len(inner)):
        a0, a1 = inner[i], inner[(i + 1) % len(inner)]
        for j in range(len(outer)):
            b0, b1 = outer[j], outer[(j + 1) % len(outer)]
            if _segments_properly_cross(a0, a1, b0, b1):
                problems.append(f"inner edge {i} crosses outer edge {j}")
                return problems
    return problems


def _distance_to_polygon(polygon: np.ndarray, point: np.ndarray) -> float:
    v = np.asarray(polygon, float)
    p = np.asarray(point, float)
    a = v
    b = np.roll(v, -1, axis=0)
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    denom = np.where(denom == 0.0, 1.0, denom)
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return float(np.min(np.linalg.norm(p - proj, axis=1)))


def check_consistency(obj: object, strict: bool = True, nesting_tol: float = 1e-9) -> list[str]:
    problems: list[str] = []

    if isinstance(obj, (ScalarRequirement, TracedBoundary, BoundarySet)):
        items: list[object] = [obj]
    elif isinstance(obj, Iterable):
        items = list(obj)
    else:
        raise SpecError(f"cannot check {type(obj).__name__}")

    for item in items:
        if isinstance(item, ScalarRequirement):
            problems += _check_scalar(item)
        elif isinstance(item, TracedBoundary):
            problems += _check_traced(item)
        elif isinstance(item, BoundarySet):
            problems += _check_boundary_set(item, nesting_tol)
        else:
            problems.append(f"unrecognised entry type {type(item).__name__}")

    if problems and strict:
        raise SpecConsistencyError(
            f"{len(problems)} consistency problem(s):\n  " + "\n  ".join(problems))
    return problems


def _check_provenance(item: object, label: str) -> list[str]:
    prov = getattr(item, "provenance", None)
    if not isinstance(prov, Provenance):
        return [f"{label}: missing provenance"]
    for name in ("document", "revision", "paragraph", "transcribed_from"):
        if not str(getattr(prov, name, "")).strip():
            return [f"{label}: provenance.{name} is blank"]
    if not isinstance(prov.page, int) or prov.page <= 0:
        return [f"{label}: provenance.page is not a positive int"]
    return []


def _check_scalar(r: ScalarRequirement) -> list[str]:
    label = f"scalar {r.metric} L{r.level} cat {r.category}"
    problems = _check_provenance(r, label)
    if r.lo is None and r.hi is None:
        problems.append(f"{label}: unbounded on both sides")
    if r.lo is not None and r.hi is not None and r.lo > r.hi:
        problems.append(f"{label}: inverted interval [{r.lo}, {r.hi}]")
    if r.disputed and not r.dispute_note.strip():
        problems.append(f"{label}: disputed without a dispute_note")
    return problems


def _check_traced(b: TracedBoundary) -> list[str]:
    label = f"traced L{b.level} cat {b.category}"
    problems = _check_provenance(b, label)
    if not polygon_is_simple(b.vertices):
        problems.append(f"{label}: polygon is self-intersecting")
    if np.all(b.sigma == 0.0) and b.provisional:
        problems.append(f"{label}: provisional boundary with zero sigma claims false precision")
    return problems


def _check_boundary_set(bs: BoundarySet, tol: float) -> list[str]:
    problems: list[str] = []
    for b in bs.boundaries:
        problems += [f"{bs.name}: {p}" for p in _check_traced(b)]
    ordered = sorted(bs.boundaries, key=lambda b: b.level)
    for inner, outer in zip(ordered, ordered[1:], strict=False):
        if not polygon_is_simple(inner.vertices) or not polygon_is_simple(outer.vertices):
            continue
        for p in _polygon_within(inner.vertices, outer.vertices, tol):
            problems.append(
                f"{bs.name}: Level {inner.level} is not nested inside Level {outer.level}: {p}")
    return problems


def _prov(paragraph: str, page: int, what: str) -> Provenance:
    return Provenance(
        document="MIL-F-8785C",
        revision="C",
        paragraph=paragraph,
        page=page,
        transcribed_from=(f"{what}. Read first-hand from the page image of the everyspec.com "
                          f"scan (MIL-F-8785C, 5 Nov 1980). {SOURCING_CAVEAT}"),
        retrieved_from=EVERYSPEC_8785C,
    )


_SP_PAGE, _SP_PARA = 13, "3.2.2.1.2"
_SP_NOTE = ("Level 3 minimum may be reduced above 20,000 ft with procuring-activity approval "
            "(Table IV footnote). Not modelled here.")

# Table IV: category, level, min and max zeta_sp
_SHORT_PERIOD: tuple[tuple[str, int, float, float | None], ...] = (
    ("A", 1, 0.35, 1.30),
    ("A", 2, 0.25, 2.00),
    ("A", 3, 0.15, None),
    ("C", 1, 0.35, 1.30),
    ("C", 2, 0.25, 2.00),
    ("C", 3, 0.15, None),
    ("B", 1, 0.30, 2.00),
    ("B", 2, 0.20, 2.00),
    ("B", 3, 0.15, None),
)

# Table VI: (level, category, classes, min zeta_d, min zeta_d*wn_d, min wn_d)
_DUTCH_ROLL: tuple[tuple[int, str, tuple[str, ...], float, float | None, float], ...] = (
    (1, "A", ("IV",), 0.40, None, 1.0),          # CO and GA flight phases only
    (1, "A", ("I", "IV"), 0.19, 0.35, 1.0),
    (1, "A", ("II", "III"), 0.19, 0.35, 0.4),
    (1, "B", ("*",), 0.08, 0.15, 0.4),
    (1, "C", ("I", "II-C", "IV"), 0.08, 0.15, 1.0),
    (1, "C", ("II-L", "III"), 0.08, 0.10, 0.4),
    (2, "*", ("*",), 0.02, 0.05, 0.4),
    (3, "*", ("*",), 0.00, None, 0.4),
)

# Table VII: level, category, classes, max tau_R in s
_ROLL_MODE: tuple[tuple[int, str, tuple[str, ...], float], ...] = (
    (1, "A", ("I", "IV"), 1.0),
    (2, "A", ("I", "IV"), 1.4),
    (1, "A", ("II", "III"), 1.4),
    (2, "A", ("II", "III"), 3.0),
    (1, "B", ("*",), 1.4),
    (2, "B", ("*",), 3.0),
    (1, "C", ("I", "II-C", "IV"), 1.0),
    (2, "C", ("I", "II-C", "IV"), 1.4),
    (1, "C", ("II-L", "III"), 1.4),
    (2, "C", ("II-L", "III"), 3.0),
    (3, "*", ("*",), 10.0),
)

# Table VIII, min time to double in s. Category B Level 1 really is 20
_SPIRAL: tuple[tuple[str, int, float], ...] = (
    ("A", 1, 12.0), ("A", 2, 8.0), ("A", 3, 4.0),
    ("C", 1, 12.0), ("C", 2, 8.0), ("C", 3, 4.0),
    ("B", 1, 20.0), ("B", 2, 8.0), ("B", 3, 4.0),
)


def _build_scalars() -> tuple[ScalarRequirement, ...]:
    out: list[ScalarRequirement] = []

    for cat, level, lo, hi in _SHORT_PERIOD:
        out.append(ScalarRequirement(
            metric="zeta_sp", lo=lo, hi=hi, units="-", level=level, category=cat,
            aircraft_class=("*",), note=_SP_NOTE if level == 3 else "",
            provenance=_prov(_SP_PARA, _SP_PAGE, "Table IV, short-period damping ratio limits")))

    ph = _prov("3.2.1.2", 12, "Phugoid stability, items a-c")
    out.append(ScalarRequirement(metric="zeta_p", lo=0.04, hi=None, units="-", level=1,
                                 category="*", aircraft_class=("*",), provenance=ph))
    out.append(ScalarRequirement(metric="zeta_p", lo=0.0, hi=None, units="-", level=2,
                                 category="*", aircraft_class=("*",), provenance=ph))
    out.append(ScalarRequirement(
        metric="T2_p", lo=55.0, hi=None, units="s", level=3, category="*",
        aircraft_class=("*",), provenance=ph,
        note="Phugoid Level 3 is stated as time to double, so it is not on the zeta_p ladder."))

    dr = _prov("3.3.1.1", 22, "Table VI, minimum Dutch roll frequency and damping")
    for level, cat, classes, z, zw, wn in _DUTCH_ROLL:
        restricted = z == 0.40
        phases = ("CO", "GA") if restricted else None
        extra = ("Category A CO and GA flight phases only; the governing damping requirement "
                 "is whichever yields the larger zeta_d.") if restricted else ""
        out.append(ScalarRequirement(metric="zeta_d", lo=z, hi=None, units="-", level=level,
                                     category=cat, aircraft_class=classes, provenance=dr,
                                     flight_phases=phases, note=extra))
        if zw is not None:
            out.append(ScalarRequirement(metric="zeta_d_wn_d", lo=zw, hi=None, units="rad/s",
                                         level=level, category=cat, aircraft_class=classes,
                                         provenance=dr, flight_phases=phases, note=extra))
        out.append(ScalarRequirement(metric="wn_d", lo=wn, hi=None, units="rad/s", level=level,
                                     category=cat, aircraft_class=classes, provenance=dr,
                                     flight_phases=phases, note=extra))

    rm = _prov("3.3.1.2", 23, "Table VII, maximum roll-mode time constant")
    for level, cat, classes, tau in _ROLL_MODE:
        out.append(ScalarRequirement(metric="tau_R", lo=None, hi=tau, units="s", level=level,
                                     category=cat, aircraft_class=classes, provenance=rm))

    sp = _prov("3.3.1.3", 23, "Table VIII, spiral stability minimum time to double amplitude")
    for cat, level, t2 in _SPIRAL:
        out.append(ScalarRequirement(metric="T2_s", lo=t2, hi=None, units="s", level=level,
                                     category=cat, aircraft_class=("*",), provenance=sp))

    rs = _prov("3.3.1.4", 23, "Coupled roll-spiral oscillation, zeta_RS * wn_RS")
    for level, val in ((1, 0.5), (2, 0.3), (3, 0.15)):
        for cat in ("B", "C"):
            out.append(ScalarRequirement(
                metric="zeta_rs_wn_rs", lo=val, hi=None, units="rad/s", level=level,
                category=cat, aircraft_class=("*",), provenance=rs,
                note="A coupled roll-spiral mode is permitted only for Category B and C."))

    return tuple(out)


SCALAR_REQUIREMENTS: tuple[ScalarRequirement, ...] = _build_scalars()


def _specificity(r: ScalarRequirement) -> tuple[int, bool]:
    return (r.category != "*") + ("*" not in r.aircraft_class), r.flight_phases is not None


def _width(r: ScalarRequirement) -> float:
    lo = -np.inf if r.lo is None else r.lo
    hi = np.inf if r.hi is None else r.hi
    return float(hi - lo)


def levels_defined(metric: str) -> frozenset[int]:
    return frozenset(r.level for r in SCALAR_REQUIREMENTS if r.metric == metric)


def scalar_ladder(metric: str, category: str = "B", aircraft_class: str = "I",
                  flight_phase: str | None = None) -> tuple[ScalarRequirement, ...]:
    """Requirements for one metric, best Level first.

    metric is one of metrics_available(), flight_phase something like "CO" or "GA". Without a
    phase the stricter row is returned where the spec has two.
    """
    hits = [r for r in SCALAR_REQUIREMENTS
            if r.metric == metric and r.applies_to(category, aircraft_class, flight_phase)]
    if not hits:
        raise KeyError(f"no {metric!r} requirement for category {category} class "
                       f"{aircraft_class}"
                       + (f" flight phase {flight_phase}" if flight_phase else ""))
    best: dict[int, ScalarRequirement] = {}
    for r in hits:
        cur = best.get(r.level)
        if cur is None or (_specificity(r), -_width(r)) > (_specificity(cur), -_width(cur)):
            best[r.level] = r

    missing = levels_defined(metric) - set(best)
    if missing:
        where = (f"category {category} class {aircraft_class}"
                 + (f" flight phase {flight_phase}" if flight_phase else ""))
        children = _CLASS_CHILDREN.get(aircraft_class)
        hint = (f" Class {aircraft_class} is subdivided into {' and '.join(children)} for this "
                f"requirement, so name the basing instead."
                if children else
                f" No row covers {where} at "
                f"{'that Level' if len(missing) == 1 else 'those Levels'}.")
        raise SpecError(
            f"{metric!r} is stated at Levels {sorted(levels_defined(metric))} but "
            f"{where} only matches {sorted(best)}.{hint} "
            "Classifying against the partial ladder would make the missing Levels "
            "unreachable and report a better aircraft as a worse one."
        )
    return tuple(best[k] for k in sorted(best))


def metrics_available() -> tuple[str, ...]:
    return tuple(sorted({r.metric for r in SCALAR_REQUIREMENTS}))


def phases_named() -> tuple[str, ...]:
    return tuple(sorted({p for r in SCALAR_REQUIREMENTS if r.flight_phases
                         for p in r.flight_phases}))


# cruise, a real phase that no row is restricted to
_UNRESTRICTED_PHASE_PROBE = "CR"


def check_ladders(strict: bool = True) -> list[str]:
    problems: list[str] = []
    phases: tuple[str | None, ...] = (None, *phases_named(), _UNRESTRICTED_PHASE_PROBE)
    for metric in metrics_available():
        for category in ("A", "B", "C"):
            for cls in ALL_CLASSES:
                for phase in phases:
                    where = (f"{metric} cat {category} class {cls}"
                             + (f" phase {phase}" if phase else ""))
                    try:
                        lad = scalar_ladder(metric, category, cls, phase)
                    except KeyError:
                        continue
                    except SpecError as exc:
                        if cls in _CLASS_CHILDREN:
                            continue    # bare II is ambiguous
                        problems.append(f"{where}: {exc}")
                        continue
                    levels = [r.level for r in lad]
                    if levels != sorted(set(levels)):
                        problems.append(
                            f"{where}: ladder is not a strictly increasing set of "
                            f"levels {levels}")
                    for a, b in zip(lad, lad[1:], strict=False):
                        lo_ok = b.lo is None or (a.lo is not None and a.lo >= b.lo)
                        hi_ok = b.hi is None or (a.hi is not None and a.hi <= b.hi)
                        if not (lo_ok and hi_ok):
                            problems.append(
                                f"{where}: Level {a.level} [{a.lo}, {a.hi}] is not contained "
                                f"in Level {b.level} [{b.lo}, {b.hi}]; the Levels do not nest")
    if problems and strict:
        raise SpecConsistencyError(
            f"{len(problems)} ladder problem(s):\n  " + "\n  ".join(problems))
    return problems


_CAP_PROV = Provenance(
    document="MIL-F-8785C",
    revision="C",
    paragraph="figure 2 (short-period frequency requirements, Category B) with Table IV",
    page=15,
    transcribed_from=(
        "PLACEHOLDER, NOT TRACED. The zeta_sp edges are the Table IV Category B limits (p.13, "
        "read first-hand). The CAP edges are the asymptote values printed in the right margin "
        "of figure 2 (p.15): 0.085 and 3.6 for Level 1, 0.038 and 10.0 for Level 2. Those four "
        "numbers are printed text and were read directly. What is INVENTED here is the SHAPE: "
        "the real Level regions are curves with rounded corners, and this stands in for them "
        "as an axis-aligned box. No curve was traced off any image. The Level 3 box is worse "
        "still -- MIL-F-8785C states no upper CAP bound for Level 3, so its outer edges are "
        "arbitrary padding chosen only to make the nesting check meaningful."),
    retrieved_from=EVERYSPEC_8785C,
)

_CAP_SIGMA_ZETA = 0.05
_CAP_SIGMA_LOGCAP = 0.08


def _box(x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _cap_box(level: int, zeta_lo: float, zeta_hi: float, cap_lo: float, cap_hi: float,
             note: str) -> TracedBoundary:
    v = _box(zeta_lo, zeta_hi, np.log10(cap_lo), np.log10(cap_hi))
    s = np.tile([_CAP_SIGMA_ZETA, _CAP_SIGMA_LOGCAP], (len(v), 1))
    return TracedBoundary(level=level, category="B", aircraft_class=("*",), vertices=v, sigma=s,
                          provenance=_CAP_PROV, provisional=True, note=note)


CAP_ZETA_CAT_B = BoundarySet(
    name="CAP vs zeta_sp, Category B (PLACEHOLDER)",
    x_metric="zeta_sp",
    y_metric="log10_CAP",
    note=("PLACEHOLDER GEOMETRY. Do not report a Level from this as if it came from the "
          "figure. The corner values are sourced (Table IV, and the printed asymptote labels "
          "on figure 2) but the rectangular shape is an assumption and the Level 3 outer edge "
          "is invented. Replace via TRACING_PROCEDURE before any use that matters."),
    boundaries=(
        _cap_box(1, 0.30, 2.00, 0.085, 3.6,
                 "zeta from Table IV Cat B L1; CAP from figure 2 printed labels 0.085/3.6."),
        _cap_box(2, 0.20, 2.00, 0.038, 10.0,
                 "zeta from Table IV Cat B L2; CAP from figure 2 printed labels 0.038/10.0."),
        _cap_box(3, 0.15, 3.00, 0.010, 100.0,
                 "zeta lower bound from Table IV Cat B L3. Every other edge is invented "
                 "padding -- the spec sets no upper CAP bound for Level 3."),
    ),
)

BOUNDARY_SETS: tuple[BoundarySet, ...] = (CAP_ZETA_CAT_B,)


def to_cap_plane(zeta_sp: float | np.ndarray,
                 cap: float | np.ndarray) -> np.ndarray:
    z = np.asarray(zeta_sp, float)
    c = np.asarray(cap, float)
    if np.any(c <= 0):
        raise SpecError("CAP must be positive to take a logarithm")
    return np.stack(np.broadcast_arrays(z, np.log10(c)), axis=-1)


__all__ = [
    "ALL_CLASSES", "BOUNDARY_SETS", "BoundarySet", "CAP_ZETA_CAT_B", "EVERYSPEC_8785C",
    "Provenance", "SCALAR_REQUIREMENTS", "SOURCING_CAVEAT", "ScalarRequirement", "SpecError",
    "SpecConsistencyError", "TRACING_PROCEDURE", "TracedBoundary", "check_consistency",
    "check_ladders", "levels_defined", "metrics_available", "phases_named",
    "points_in_polygon", "polygon_is_simple", "scalar_ladder", "to_cap_plane",
]
