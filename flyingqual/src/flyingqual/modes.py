from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .lti import Mode, StateSpace, pair_eigenvalues, zeros_of

G_FPS2 = 32.174

_ALIASES = {
    "u": ("u", "ub", "vt", "vtrue", "axial"),
    "w": ("w", "wb", "alpha", "aoa"),
    "q": ("q", "pitchrate"),
    "theta": ("theta", "th", "pitch", "pitchattitude"),
}
_LAT_ALIASES = {
    "v": ("v", "vb", "beta", "sideslip"),
    "p": ("p", "rollrate"),
    "r": ("r", "yawrate"),
    "phi": ("phi", "roll", "bank", "rollattitude"),
}
_SUFFIXES = ("fps", "ftsec", "fts", "radsec", "rads", "rad", "deg", "dps", "ftpersec")


def _norm(name: str) -> str:
    s = "".join(c for c in name.strip().lower() if c.isalnum())
    for suf in _SUFFIXES:
        if s.endswith(suf) and len(s) > len(suf):
            return s[: -len(suf)]
    return s


def _match_aliases(names: list[str], table: dict[str, tuple[str, ...]]) -> dict[str, int]:
    found: dict[str, int] = {}
    for key, aliases in table.items():
        for i, nm in enumerate(names):
            if nm in aliases and i not in found.values():
                found[key] = i
                break
    return found


@dataclass(frozen=True)
class LongitudinalIndex:
    u: int
    w: int
    q: int
    theta: int
    inferred_from_names: bool = False

    @property
    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.u, self.w, self.q, self.theta)

    @classmethod
    def infer(cls, sys: StateSpace) -> LongitudinalIndex:
        if sys.n_states != 4:
            raise ValueError(f"longitudinal state must be 4 states, got {sys.n_states}")
        names = [_norm(n) for n in sys.state_names]
        if len(names) == 4:
            found = _match_aliases(names, _ALIASES)
            if len(found) == 4:
                return cls(found["u"], found["w"], found["q"], found["theta"], True)
        return cls(0, 1, 2, 3, False)


@dataclass(frozen=True)
class LateralIndex:
    v: int
    p: int
    r: int
    phi: int
    inferred_from_names: bool = False

    @property
    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.v, self.p, self.r, self.phi)

    @classmethod
    def infer(cls, sys: StateSpace) -> LateralIndex:
        if sys.n_states != 4:
            raise ValueError(f"lateral state must be 4 states, got {sys.n_states}")
        names = [_norm(n) for n in sys.state_names]
        if len(names) == 4:
            found = _match_aliases(names, _LAT_ALIASES)
            if len(found) == 4:
                return cls(found["v"], found["p"], found["r"], found["phi"], True)
        return cls(0, 1, 2, 3, False)


@dataclass(frozen=True)
class ModePair:
    modes: tuple[Mode, ...]
    name: str = ""

    @property
    def eigenvalues(self) -> tuple[complex, ...]:
        out: list[complex] = []
        for m in self.modes:
            out.append(m.eigenvalue)
            if m.is_oscillatory:
                out.append(np.conj(m.eigenvalue))
        return tuple(out)

    @property
    def is_oscillatory(self) -> bool:
        return len(self.modes) == 1 and self.modes[0].is_oscillatory

    @property
    def is_divergent(self) -> bool:
        return any(z.real > 1e-12 for z in self.eigenvalues)

    @property
    def wn_rad_s(self) -> float:
        if self.is_oscillatory:
            return self.modes[0].wn_rad_s
        l1, l2 = (z.real for z in self.eigenvalues)
        prod = l1 * l2
        return float(np.sqrt(prod)) if prod > 0 else float("nan")

    @property
    def zeta(self) -> float:
        if self.is_oscillatory:
            return self.modes[0].zeta
        wn = self.wn_rad_s
        if not np.isfinite(wn) or wn <= 1e-12:
            return float("nan")
        l1, l2 = (z.real for z in self.eigenvalues)
        return float(-(l1 + l2) / (2 * wn))

    @property
    def zeta_wn_rad_s(self) -> float:
        return float(self.zeta * self.wn_rad_s)

    @property
    def time_constants_s(self) -> tuple[float, ...]:
        return tuple(float("inf") if abs(z.real) < 1e-12 else float(-1.0 / z.real)
                     for z in self.eigenvalues if abs(z.imag) < 1e-12)

    def __repr__(self) -> str:
        tag = self.name or "pair"
        if self.is_oscillatory:
            return f"ModePair({tag}: wn={self.wn_rad_s:.4f} rad/s, zeta={self.zeta:.4f})"
        roots = ", ".join(f"{z.real:.5f}" for z in self.eigenvalues)
        return f"ModePair({tag}: real roots [{roots}])"


@dataclass(frozen=True)
class LongitudinalModes:
    short_period: ModePair | None
    phugoid: ModePair | None
    ambiguous: bool = False
    notes: tuple[str, ...] = ()
    participation: np.ndarray | None = None
    index: LongitudinalIndex | None = None

    @property
    def trustworthy(self) -> bool:
        return (not self.ambiguous) and self.short_period is not None and self.phugoid is not None


@dataclass(frozen=True)
class LateralModes:
    """Either roll and spiral are set, or roll_spiral when the two have merged into one pair."""

    dutch_roll: ModePair | None
    roll: ModePair | None
    spiral: ModePair | None
    roll_spiral: ModePair | None = None
    ambiguous: bool = False
    notes: tuple[str, ...] = ()
    participation: np.ndarray | None = None
    index: LateralIndex | None = None

    @property
    def trustworthy(self) -> bool:
        if self.ambiguous or self.dutch_roll is None:
            return False
        if self.roll_spiral is not None:
            return self.roll is None and self.spiral is None
        return self.roll is not None and self.spiral is not None


def participation_factors(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    # |V_ki * inv(V)_ik|, the same whatever units the states are in
    w, V = np.linalg.eig(np.asarray(A, float))
    order = np.lexsort((w.imag, w.real))
    w, V = w[order], V[:, order]
    cond = float(np.linalg.cond(V))
    P = np.abs(V * np.linalg.inv(V).T)
    P /= P.sum(axis=0, keepdims=True)
    return P, w, cond


def _mode_participation(P: np.ndarray, w: np.ndarray, mode: Mode) -> np.ndarray:
    cols = [k for k, lam in enumerate(w)
            if abs(lam - mode.eigenvalue) < 1e-9 * max(1.0, abs(lam))
            or abs(lam - np.conj(mode.eigenvalue)) < 1e-9 * max(1.0, abs(lam))]
    return P[:, cols].mean(axis=1)


def _two_by_two_partitions(modes: list[Mode], scores: list[float]
                           ) -> list[tuple[float, tuple[int, ...], tuple[int, ...]]]:
    # (gap, high-scoring ids, low-scoring ids), widest gap first
    sizes = [2 if m.is_oscillatory else 1 for m in modes]
    seen: set[frozenset] = set()
    out: list[tuple[float, tuple[int, ...], tuple[int, ...]]] = []
    for r in range(1, len(modes) + 1):
        for comb in combinations(range(len(modes)), r):
            rest = tuple(i for i in range(len(modes)) if i not in comb)
            if sum(sizes[i] for i in comb) != 2 or sum(sizes[i] for i in rest) != 2:
                continue
            key = frozenset((frozenset(comb), frozenset(rest)))
            if key in seen:
                continue
            seen.add(key)
            a = float(np.mean([scores[i] for i in comb]))
            b = float(np.mean([scores[i] for i in rest]))
            out.append((a - b, comb, rest) if a >= b else (b - a, rest, comb))
    out.sort(key=lambda t: -t[0])
    return out


def identify_longitudinal(sys: StateSpace, index: LongitudinalIndex | None = None,
                          ambiguity_margin: float = 0.15) -> LongitudinalModes:
    idx = index or LongitudinalIndex.infer(sys)
    if sys.n_states != 4:
        raise ValueError(f"longitudinal state must be 4 states, got {sys.n_states}")

    P, w, cond = participation_factors(sys.A)
    modes = pair_eigenvalues(w)
    notes: list[str] = []
    ambiguous = False

    if not idx.inferred_from_names:
        notes.append("state order assumed [u, w, q, theta]; no usable state_names on the system")
    if cond > 1e10:
        notes.append(f"eigenvector basis is ill-conditioned (cond={cond:.3g}); "
                     "participation factors are unreliable here")
        ambiguous = True

    fast, slow = (idx.w, idx.q), (idx.u, idx.theta)
    cols = [_mode_participation(P, w, m) for m in modes]
    scores = [float(c[list(fast)].sum() - c[list(slow)].sum()) for c in cols]

    partitions = _two_by_two_partitions(modes, scores)
    if not partitions:
        return LongitudinalModes(None, None, True,
                                 tuple(notes + ["spectrum does not split into two pairs"]),
                                 P, idx)

    gap, sp_ids, ph_ids = partitions[0]
    if gap < ambiguity_margin:
        ambiguous = True
        notes.append(f"short-period/phugoid participation gap is only {gap:.3f}; "
                     "the two families are not cleanly separated")
    if len(partitions) > 1 and partitions[1][0] > gap - ambiguity_margin:
        ambiguous = True
        notes.append(f"a competing partition scores {partitions[1][0]:.3f} against {gap:.3f}; "
                     "assignment is not decisive")

    sp = ModePair(tuple(modes[i] for i in sp_ids), "short_period")
    ph = ModePair(tuple(modes[i] for i in ph_ids), "phugoid")

    if np.isfinite(sp.wn_rad_s) and np.isfinite(ph.wn_rad_s) and sp.wn_rad_s < ph.wn_rad_s:
        notes.append(f"the (w, q)-dominated mode is slower ({sp.wn_rad_s:.4g} rad/s) than the "
                     f"(u, theta)-dominated one ({ph.wn_rad_s:.4g} rad/s); participation was "
                     "trusted over frequency, check the model")
    if ph.is_divergent:
        notes.append("phugoid is divergent")
    if not sp.is_oscillatory:
        notes.append("short period is two real roots, not an oscillation")
    if sp.is_divergent:
        notes.append("short period contains a divergent root (relaxed static stability)")

    return LongitudinalModes(sp, ph, ambiguous, tuple(notes), P, idx)


def identify_lateral(sys: StateSpace, index: LateralIndex | None = None,
                     ambiguity_margin: float = 0.15) -> LateralModes:
    # never by frequency, a closed bank loop puts roll-spiral above the Dutch roll
    idx = index or LateralIndex.infer(sys)
    if sys.n_states != 4:
        raise ValueError(f"lateral state must be 4 states, got {sys.n_states}")

    P, w, cond = participation_factors(sys.A)
    modes = pair_eigenvalues(w)
    notes: list[str] = []
    ambiguous = False

    if not idx.inferred_from_names:
        notes.append("state order assumed [v, p, r, phi]; no usable state_names on the system")
    if cond > 1e10:
        notes.append(f"eigenvector basis is ill-conditioned (cond={cond:.3g}); "
                     "participation factors are unreliable here")
        ambiguous = True

    sideslip, rolling = (idx.v, idx.r), (idx.p, idx.phi)
    cols = [_mode_participation(P, w, m) for m in modes]
    scores = [float(c[list(sideslip)].sum() - c[list(rolling)].sum()) for c in cols]

    partitions = _two_by_two_partitions(modes, scores)
    if not partitions:
        return LateralModes(None, None, None, None, True,
                            tuple(notes + ["spectrum does not split into two pairs"]), P, idx)

    gap, dr_ids, rest_ids = partitions[0]
    if gap < ambiguity_margin:
        ambiguous = True
        notes.append(f"dutch-roll participation gap is only {gap:.3f}; the (v, r) and "
                     "(p, phi) families are not cleanly separated")
    if len(partitions) > 1 and partitions[1][0] > gap - ambiguity_margin:
        ambiguous = True
        notes.append(f"a competing partition scores {partitions[1][0]:.3f} against {gap:.3f}; "
                     "assignment is not decisive")

    dr = ModePair(tuple(modes[i] for i in dr_ids), "dutch_roll")
    roll = spiral = roll_spiral = None

    if len(rest_ids) == 1:
        roll_spiral = ModePair((modes[rest_ids[0]],), "roll_spiral")
        notes.append("roll and spiral have coalesced into one oscillatory pair")
        if roll_spiral.is_divergent:
            notes.append("roll-spiral pair is divergent")
    else:
        i, j = rest_ids
        rollness = [float(cols[k][idx.p] - cols[k][idx.phi]) for k in (i, j)]
        if rollness[1] > rollness[0]:
            i, j = j, i
            rollness.reverse()
        roll, spiral = ModePair((modes[i],), "roll"), ModePair((modes[j],), "spiral")

        rs_gap = rollness[0] - rollness[1]
        if rs_gap < ambiguity_margin:
            ambiguous = True
            notes.append(f"roll/spiral p-participation gap is only {rs_gap:.3f}; the two real "
                         "roots are not cleanly separated")
        if abs(modes[i].eigenvalue.real) < abs(modes[j].eigenvalue.real):
            notes.append(f"the p-dominated root ({modes[i].eigenvalue.real:.4g}) is slower "
                         f"than the phi-dominated one ({modes[j].eigenvalue.real:.4g}); "
                         "participation was trusted over magnitude, check the model")
        if roll.is_divergent:
            notes.append("roll mode is divergent")
        if spiral.is_divergent:
            notes.append("spiral is divergent")

    if not dr.is_oscillatory:
        notes.append("dutch roll is two real roots, not an oscillation")
    if dr.is_divergent:
        notes.append("dutch roll contains a divergent root")

    return LateralModes(dr, roll, spiral, roll_spiral, ambiguous, tuple(notes), P, idx)


def tau_roll_s(modes: LateralModes) -> float:
    if modes.roll is None:
        if modes.roll_spiral is not None:
            raise ValueError("roll and spiral are coupled into an oscillatory pair; there is "
                             "no roll-mode time constant. Use modes.roll_spiral")
        raise ValueError("no roll mode was identified; tau_R is undefined")
    lam = modes.roll.eigenvalues[0].real
    if lam >= 0.0:
        raise ValueError(f"roll root is at {lam:.4g} and does not decay; tau_R is undefined")
    return float(-1.0 / lam)


def spiral_time_to_double_s(modes: LateralModes) -> float:
    """inf when the spiral converges."""
    if modes.spiral is None:
        if modes.roll_spiral is not None:
            raise ValueError("roll and spiral are coupled into an oscillatory pair; there is "
                             "no spiral time to double. Use modes.roll_spiral")
        raise ValueError("no spiral mode was identified; time to double is undefined")
    return modes.spiral.modes[0].time_to_double_s


def pitch_rate_output(sys: StateSpace, index: LongitudinalIndex | None = None) -> int:
    idx = index or LongitudinalIndex.infer(sys)
    e = np.zeros(sys.n_states)
    e[idx.q] = 1.0
    for i in range(sys.n_outputs):
        if np.allclose(sys.C[i], e):
            return i
    raise ValueError("no output row reads pitch rate; pass i_out explicitly")


def t_theta2_zero(sys: StateSpace, index: LongitudinalIndex | None = None,
                  i_out: int | None = None, i_in: int = 0) -> complex:
    # three finite zeros: the origin, -1/T_theta1 and the one we want
    # 1/T_theta2 = -Z_w + M_w*Z_de/M_de with Z_de small, so take the one nearest |Z_w|
    # the short-period frequency is no anchor, a relaxed-stability airframe has none
    idx = index or LongitudinalIndex.infer(sys)
    i_out = pitch_rate_output(sys, idx) if i_out is None else i_out
    z = zeros_of(sys, i_out, i_in)
    if z.size == 0:
        raise ValueError("q/elevator has no finite zeros; T_theta2 is undefined")

    scale = max(1.0, float(np.max(np.abs(z))))
    z = z[np.abs(z) > 1e-8 * scale]
    real_z = z[np.abs(z.imag) <= 1e-6 * np.maximum(np.abs(z.real), 1.0)]
    if real_z.size == 0:
        raise ValueError(f"q/elevator has no real non-zero zero; got {z}. "
                         "T_theta2 is not defined for this model")

    anchor = abs(float(sys.A[idx.w, idx.w]))
    pick = real_z[int(np.argmin(np.abs(np.abs(real_z.real) - anchor)))]
    return complex(pick.real, 0.0)


def t_theta2(sys: StateSpace, index: LongitudinalIndex | None = None,
             i_out: int | None = None, i_in: int = 0) -> float:
    return float(1.0 / abs(t_theta2_zero(sys, index, i_out, i_in)))


def n_per_alpha(sys: StateSpace, u0_fps: float, t_theta2_s: float | None = None,
                index: LongitudinalIndex | None = None) -> float:
    """g per radian."""
    t = t_theta2(sys, index) if t_theta2_s is None else t_theta2_s
    return float(u0_fps / (G_FPS2 * t))


@dataclass(frozen=True)
class ApproxMode:
    wn_rad_s: float
    zeta: float
    basis: str = ""


def short_period_approximation(sys: StateSpace, u0_fps: float,
                               index: LongitudinalIndex | None = None) -> ApproxMode:
    idx = index or LongitudinalIndex.infer(sys)
    A = sys.A
    z_w, m_w, m_q = A[idx.w, idx.w], A[idx.q, idx.w], A[idx.q, idx.q]
    wn_sq = z_w * m_q - u0_fps * m_w
    if wn_sq <= 0:
        return ApproxMode(float("nan"), float("nan"),
                          "2-DOF [w, q]; wn^2 <= 0, statically unstable short period")
    wn = float(np.sqrt(wn_sq))
    return ApproxMode(wn, float(-(z_w + m_q) / (2 * wn)), "2-DOF [w, q]")


def phugoid_approximation(sys: StateSpace, u0_fps: float,
                          index: LongitudinalIndex | None = None) -> ApproxMode:
    # Lanchester, 30% off or even the wrong sign is normal
    idx = index or LongitudinalIndex.infer(sys)
    A = sys.A
    x_u, z_u = A[idx.u, idx.u], A[idx.w, idx.u]
    wn_sq = -z_u * G_FPS2 / u0_fps
    if wn_sq > 0:
        wn, basis = float(np.sqrt(wn_sq)), "Lanchester with Z_u"
    else:
        wn, basis = float(np.sqrt(2.0) * G_FPS2 / u0_fps), "Lanchester sqrt(2)*g/U0"
    return ApproxMode(wn, float(-x_u / (2 * wn)), basis)
