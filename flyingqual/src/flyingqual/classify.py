from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.special import ndtr

from flyingqual.specdb import (
    BoundarySet,
    ScalarRequirement,
    TracedBoundary,
    levels_defined,
    points_in_polygon,
)

DEFAULT_FLIP_FRACTION = 0.05
GUARANTEED_INSIDE_SIGMAS = 3.0


class Verdict(Enum):
    LEVEL_1 = 1
    LEVEL_2 = 2
    LEVEL_3 = 3
    WORSE_THAN_LEVEL_3 = 4
    WITHIN_DIGITIZATION_UNCERTAINTY = 0

    def __str__(self) -> str:
        return self.name


_ORDER: tuple[Verdict, ...] = (
    Verdict.LEVEL_1, Verdict.LEVEL_2, Verdict.LEVEL_3, Verdict.WORSE_THAN_LEVEL_3,
)
_RANK = {v: i for i, v in enumerate(_ORDER)}


@dataclass(frozen=True)
class Classification:
    verdict: Verdict
    probabilities: dict[Verdict, float]
    n_draws: int
    margin_sigmas: float = float("inf")
    flip_fraction: float = DEFAULT_FLIP_FRACTION
    approximate: bool = False
    note: str = ""

    @property
    def most_likely(self) -> Verdict:
        return max(_ORDER, key=lambda v: self.probabilities.get(v, 0.0))

    @property
    def confidence(self) -> float:
        return self.probabilities.get(self.most_likely, 0.0)

    @property
    def is_uncertain(self) -> bool:
        return self.verdict is Verdict.WITHIN_DIGITIZATION_UNCERTAINTY

    def summary(self) -> str:
        parts = [f"{v.name}={self.probabilities.get(v, 0.0):.3f}"
                 for v in _ORDER if self.probabilities.get(v, 0.0) > 0.0]
        tag = " [APPROXIMATE BOUNDARY]" if self.approximate else ""
        return f"{self.verdict.name} ({', '.join(parts)}){tag}"

    def __repr__(self) -> str:
        return f"Classification({self.summary()}, n_draws={self.n_draws})"


def _normalise(counts: dict[Verdict, float]) -> dict[Verdict, float]:
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("no probability mass -- nothing was classified")
    return {v: counts.get(v, 0.0) / total for v in _ORDER}


def _decide(probs: dict[Verdict, float], flip_fraction: float) -> Verdict:
    best = max(_ORDER, key=lambda v: probs.get(v, 0.0))
    return (Verdict.WITHIN_DIGITIZATION_UNCERTAINTY
            if 1.0 - probs.get(best, 0.0) > flip_fraction else best)


def _level_verdict(level: int) -> Verdict:
    return {1: Verdict.LEVEL_1, 2: Verdict.LEVEL_2, 3: Verdict.LEVEL_3}[level]


def _p_inside(value: float, sigma: float, lo: float | None, hi: float | None) -> float:
    if sigma <= 0.0:
        below = lo is not None and value < lo
        above = hi is not None and value > hi
        return 0.0 if (below or above) else 1.0
    p_lo = 0.0 if lo is None else float(ndtr((lo - value) / sigma))
    p_hi = 1.0 if hi is None else float(ndtr((hi - value) / sigma))
    return max(0.0, p_hi - p_lo)


def classify_scalar(value: float,
                    requirement: ScalarRequirement | Sequence[ScalarRequirement],
                    value_sigma: float = 0.0,
                    flip_fraction: float = DEFAULT_FLIP_FRACTION) -> Classification:
    reqs = [requirement] if isinstance(requirement, ScalarRequirement) else list(requirement)
    if not reqs:
        raise ValueError("no requirement given")
    metrics = {r.metric for r in reqs}
    if len(metrics) > 1:
        raise ValueError(f"ladder mixes metrics {sorted(metrics)}; classify them separately")
    if value_sigma < 0:
        raise ValueError(f"value_sigma must be non-negative, got {value_sigma}")

    reqs.sort(key=lambda r: r.level)
    levels = [r.level for r in reqs]
    if len(set(levels)) != len(levels):
        raise ValueError(f"ladder repeats a Level: {levels}; one requirement per Level")
    metric = next(iter(metrics))
    unreachable = sorted(lv for lv in levels_defined(metric) if lv < levels[0])
    if unreachable:
        raise ValueError(
            f"{metric!r} is stated at Level(s) {unreachable} but this ladder starts at Level "
            f"{levels[0]}, so {'that Level is' if len(unreachable) == 1 else 'those Levels are'} "
            "unreachable and a better aircraft would be reported as a worse one. Build the "
            "ladder with specdb.scalar_ladder(), which refuses rather than dropping a row."
        )
    p_in = [_p_inside(float(value), float(value_sigma), r.lo, r.hi) for r in reqs]
    # Levels nest, a bad row would give a negative probability here
    p_cum = np.maximum.accumulate(np.asarray(p_in, float))

    counts: dict[Verdict, float] = {}
    previous = 0.0
    for r, p in zip(reqs, p_cum, strict=False):
        counts[_level_verdict(r.level)] = float(p - previous)
        previous = float(p)
    counts[Verdict.WORSE_THAN_LEVEL_3] = float(1.0 - previous)

    probs = _normalise(counts)
    margin = _scalar_margin(float(value), float(value_sigma), reqs)
    note = reqs[0].provenance.cite()
    caveats = {r.note for r in reqs if r.note}
    if caveats:
        note += " | " + "; ".join(sorted(caveats))
    disputed = [r for r in reqs if r.disputed]
    if disputed:
        note += " | DISPUTED: " + "; ".join(r.dispute_note for r in disputed)

    return Classification(
        verdict=_decide(probs, flip_fraction),
        probabilities=probs,
        n_draws=0,
        margin_sigmas=margin,
        flip_fraction=flip_fraction,
        note=note,
    )


def _scalar_margin(value: float, sigma: float, reqs: Sequence[ScalarRequirement]) -> float:
    if sigma <= 0.0:
        return float("inf")
    edges = [b for r in reqs for b in (r.lo, r.hi) if b is not None]
    return min((abs(value - b) / sigma for b in edges), default=float("inf"))


def _as_sigma_vec(sigma: float | Sequence[float] | np.ndarray) -> np.ndarray:
    s = np.asarray(sigma, float)
    if s.ndim == 0:
        s = np.array([float(s), float(s)])
    if s.shape != (2,):
        raise ValueError(f"input_sigma must be a scalar or a length-2 vector, got {s.shape}")
    if np.any(s < 0):
        raise ValueError("input_sigma must be non-negative")
    return s


def _margin_in_sigmas(point: np.ndarray, boundary: TracedBoundary,
                      input_sigma: np.ndarray) -> float:
    v = boundary.vertices
    s = boundary.sigma
    a, b = v, np.roll(v, -1, axis=0)
    sa, sb = s, np.roll(s, -1, axis=0)
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    denom = np.where(denom == 0.0, 1.0, denom)
    t = np.clip(np.einsum("ij,ij->i", point - a, ab) / denom, 0.0, 1.0)
    closest = a + t[:, None] * ab
    delta = point - closest
    d = np.linalg.norm(delta, axis=1)

    # on an edge delta is zero, without the edge normal the margin comes out infinite
    normal = np.stack([-ab[:, 1], ab[:, 0]], axis=1)
    nlen = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = normal / np.where(nlen == 0.0, 1.0, nlen)
    safe_d = np.where(d[:, None] == 0.0, 1.0, d[:, None])
    u = np.where(d[:, None] > 0.0, delta / safe_d, normal)

    edge_sigma = np.maximum(np.abs(sa * u).sum(axis=1), np.abs(sb * u).sum(axis=1))
    total = np.sqrt(edge_sigma ** 2 + (np.abs(input_sigma * u).sum(axis=1)) ** 2)

    margins = np.where(total > 0.0, d / np.where(total == 0.0, 1.0, total), np.inf)
    return float(np.min(margins))


def _deterministic_level(point: np.ndarray, boundaries: Sequence[TracedBoundary]) -> Verdict:
    for b in boundaries:
        if bool(points_in_polygon(b.vertices, point)):
            return _level_verdict(b.level)
    return Verdict.WORSE_THAN_LEVEL_3


def classify_point(point: Sequence[float] | np.ndarray,
                   boundary_set: BoundarySet,
                   n_draws: int = 2000,
                   input_sigma: float | Sequence[float] | np.ndarray = 0.0,
                   vertex_sigma_scale: float = 1.0,
                   correlation: float = 1.0,
                   flip_fraction: float = DEFAULT_FLIP_FRACTION,
                   seed: int | None = 0) -> Classification:
    """Level of a point against traced boundaries, by Monte Carlo.

    correlation: share of the tracing error common to the whole figure, 0 to 1. Below 1 some
    draws no longer have Level 1 inside Level 2.
    vertex_sigma_scale: 0 takes the boundary as exact
    """
    p = np.asarray(point, float).reshape(2)
    if n_draws < 1:
        raise ValueError(f"n_draws must be positive, got {n_draws}")
    if vertex_sigma_scale < 0:
        raise ValueError("vertex_sigma_scale must be non-negative")
    if not 0.0 <= correlation <= 1.0:
        raise ValueError(f"correlation must be in [0, 1], got {correlation}")
    in_sigma = _as_sigma_vec(input_sigma)
    ordered = sorted(boundary_set.boundaries, key=lambda b: b.level)

    margin = min(_margin_in_sigmas(p, _scaled(b, vertex_sigma_scale), in_sigma)
                 for b in ordered)
    if margin >= GUARANTEED_INSIDE_SIGMAS:
        decided = _deterministic_level(p, ordered)
        return Classification(
            verdict=decided,
            probabilities={v: (1.0 if v is decided else 0.0) for v in _ORDER},
            n_draws=0,
            margin_sigmas=margin,
            flip_fraction=flip_fraction,
            approximate=boundary_set.approximate,
            note=f"{margin:.1f} sigma clear of every boundary; Monte Carlo skipped",
        )

    rng = np.random.default_rng(seed)
    pts = p + rng.normal(size=(n_draws, 2)) * in_sigma

    # one draw for every Level, so they stay nested
    shared = rng.standard_normal((n_draws, 1, 2)) if correlation > 0.0 else None

    level_of_draw = np.full(n_draws, len(_ORDER) - 1, dtype=int)
    for b in reversed(ordered):
        s = b.sigma * vertex_sigma_scale
        v = b.vertices + rng.normal(size=(n_draws, b.n_vertices, 2)) * s * _independent(correlation)
        if shared is not None:
            v = v + shared * s.mean(axis=0) * np.sqrt(correlation)
        inside = points_in_polygon(v, pts)
        level_of_draw = np.where(inside, _RANK[_level_verdict(b.level)], level_of_draw)

    counts = {v: float(np.count_nonzero(level_of_draw == _RANK[v])) for v in _ORDER}
    probs = _normalise(counts)
    return Classification(
        verdict=_decide(probs, flip_fraction),
        probabilities=probs,
        n_draws=n_draws,
        margin_sigmas=margin,
        flip_fraction=flip_fraction,
        approximate=boundary_set.approximate,
        note=(f"{boundary_set.name}; tracing error {correlation:.0%} shared across the figure"
              if correlation else boundary_set.name),
    )


def _independent(correlation: float) -> float:
    return float(np.sqrt(1.0 - correlation))


def _scaled(b: TracedBoundary, scale: float) -> TracedBoundary:
    if scale == 1.0:
        return b
    return TracedBoundary(level=b.level, category=b.category, aircraft_class=b.aircraft_class,
                          vertices=b.vertices, sigma=b.sigma * scale,
                          provenance=b.provenance, approximate=b.approximate, note=b.note)


def combine(results: Iterable[Classification],
            flip_fraction: float = DEFAULT_FLIP_FRACTION) -> Classification:
    items = list(results)
    if not items:
        raise ValueError("combine() needs at least one result")

    # assumes independent errors: P(worst <= L) is the product of P(each <= L)
    cum = np.ones(len(_ORDER))
    for r in items:
        running, acc = [], 0.0
        for v in _ORDER:
            acc += r.probabilities.get(v, 0.0)
            running.append(acc)
        cum *= np.asarray(running, float)

    counts: dict[Verdict, float] = {}
    previous = 0.0
    for v, c in zip(_ORDER, cum, strict=False):
        counts[v] = float(c - previous)
        previous = float(c)

    probs = _normalise(counts)
    return Classification(
        verdict=_decide(probs, flip_fraction),
        probabilities=probs,
        n_draws=max(r.n_draws for r in items),
        margin_sigmas=min(r.margin_sigmas for r in items),
        flip_fraction=flip_fraction,
        approximate=any(r.approximate for r in items),
        note="combined: " + "; ".join(r.note for r in items if r.note),
    )


def boundary_crossing_width(boundary_set: BoundarySet,
                            axis: int,
                            sweep: np.ndarray,
                            fixed: float,
                            n_draws: int = 2000,
                            input_sigma: float | Sequence[float] | np.ndarray = 0.0,
                            correlation: float = 1.0,
                            flip_fraction: float = DEFAULT_FLIP_FRACTION,
                            seed: int | None = 0) -> tuple[float, float, float]:
    """(lo, hi, width) of the uncertain band, nan when the sweep never enters it."""
    flagged = []
    for s in np.asarray(sweep, float):
        pt = (s, fixed) if axis == 0 else (fixed, s)
        r = classify_point(pt, boundary_set, n_draws=n_draws, input_sigma=input_sigma,
                           correlation=correlation, flip_fraction=flip_fraction, seed=seed)
        if r.is_uncertain:
            flagged.append(float(s))
    if not flagged:
        return float("nan"), float("nan"), float("nan")
    return min(flagged), max(flagged), max(flagged) - min(flagged)


__all__ = [
    "Classification", "DEFAULT_FLIP_FRACTION", "GUARANTEED_INSIDE_SIGMAS", "Verdict",
    "boundary_crossing_width", "classify_point", "classify_scalar", "combine",
]
