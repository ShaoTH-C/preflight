from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import simpson
from scipy.linalg import expm
from scipy.optimize import brentq

from .lti import StateSpace
from .modes import (
    LongitudinalIndex,
    identify_longitudinal,
    pitch_rate_output,
    t_theta2,
)

RAD2DEG = 180.0 / np.pi


def _pitch_attitude_output(sys: StateSpace, index: LongitudinalIndex | None) -> int:
    idx = index or LongitudinalIndex.infer(sys)
    e = np.zeros(sys.n_states)
    e[idx.theta] = 1.0
    for i in range(sys.n_outputs):
        if np.allclose(sys.C[i], e):
            return i
    raise ValueError("no output row reads pitch attitude; pass i_out explicitly")


def cap(wn_sp: float, n_alpha: float) -> float:
    """wn_sp^2 / (n/alpha) in 1/(g s^2), n_alpha in g per radian."""
    if n_alpha == 0:
        raise ValueError("n/alpha is zero; CAP is undefined")
    return float(wn_sp**2 / n_alpha)


@dataclass(frozen=True)
class Dropback:
    q_ss: float
    ratio_closed_form: float
    ratio_numerical: float
    dropback_closed_form: float
    dropback_numerical: float
    droop: float
    q_peak_over_q_ss: float
    n_samples: int
    horizon_s: float
    tail_fraction: float
    notes: tuple[str, ...] = ()

    @property
    def relative_disagreement(self) -> float:
        d = abs(self.ratio_closed_form)
        return abs(self.ratio_numerical - self.ratio_closed_form) / d if d > 0 else float("nan")


def _step_response_modal(sys: StateSpace, i_out: int, i_in: int, t: np.ndarray):
    A = sys.A
    lam, V = np.linalg.eig(A)
    if np.linalg.cond(V) > 1e12:
        raise ValueError("A is not diagonalisable to working precision; "
                         "the modal step response cannot be formed")
    y = np.linalg.solve(V, sys.B[:, i_in].astype(complex))
    r = sys.C[i_out].astype(complex) @ V
    if np.min(np.abs(lam)) < 1e-12:
        raise ValueError("A has an eigenvalue at the origin; the step response does not settle")
    coef = r * y / lam
    q = np.zeros(t.shape, complex)
    for c, l in zip(coef, lam, strict=True):
        q += c * (np.exp(l * t) - 1.0)
    return q.real + float(sys.D[i_out, i_in])


def gibson_dropback(sys: StateSpace, t_theta2_s: float | None = None,
                    wn_sp: float | None = None, zeta_sp: float | None = None,
                    index: LongitudinalIndex | None = None,
                    i_out: int | None = None, i_in: int = 0,
                    settle_factor: float = 12.0, max_samples: int = 400_000) -> Dropback:
    """Positive is dropback, negative is droop."""
    notes: list[str] = []
    if i_out is None:
        i_out = pitch_rate_output(sys, index)
    if t_theta2_s is None or wn_sp is None or zeta_sp is None:
        ident = identify_longitudinal(sys, index)
        if ident.short_period is None:
            raise ValueError("no short period identified; pass wn_sp and zeta_sp explicitly")
        wn_sp = ident.short_period.wn_rad_s if wn_sp is None else wn_sp
        zeta_sp = ident.short_period.zeta if zeta_sp is None else zeta_sp
        t_theta2_s = t_theta2(sys, index) if t_theta2_s is None else t_theta2_s
        notes.extend(ident.notes)
    if not np.isfinite(wn_sp) or not np.isfinite(zeta_sp):
        raise ValueError("short-period wn/zeta are not finite; dropback closed form is undefined")

    A, B = sys.A, sys.B[:, [i_in]]
    lam = np.linalg.eigvals(A)
    decay = -float(np.max(lam.real))
    if decay <= 0:
        raise ValueError("system is not stable; the pitch-rate step response does not settle")

    x_ss = np.linalg.solve(A, -B).ravel()
    q_ss = float(sys.C[i_out] @ x_ss + sys.D[i_out, i_in])
    if abs(q_ss) < 1e-14 * max(1.0, float(np.linalg.norm(x_ss))):
        raise ValueError(
            "steady-state pitch rate is zero, so DB/q_ss is undefined for this system. "
            "This is structural, not a numerical accident: q/elevator of a bare longitudinal "
            "airframe has a numerator zero at the origin, because a stable aircraft holding a "
            "fixed elevator deflection ends up back at q = 0. The q_ss the Gibson criterion "
            "means is the short-period plateau, with the phugoid frozen. Pass the 2-DOF "
            "[w, q] short-period model, or a system whose loop supplies the missing "
            "integration, e.g. a rate-command law."
        )

    T = settle_factor / decay
    fastest = float(np.max(np.abs(lam)))
    dt = min(2 * np.pi / (fastest * 2000.0), T / 20000.0) if fastest > 0 else T / 20000.0
    n = int(np.ceil(T / dt))
    if n > max_samples:
        n = max_samples
        notes.append(f"step-response grid clamped to {max_samples} samples over {T:.3g} s")
    n += n % 2
    t = np.linspace(0.0, T, n + 1)

    q = _step_response_modal(sys, i_out, i_in, t)
    body = float(simpson(q / q_ss - 1.0, dx=float(t[1] - t[0])))

    xT = np.linalg.solve(A, expm(A * T) @ B - B).ravel()
    tail = float(-(sys.C[i_out] @ np.linalg.solve(A, xT - x_ss)) / q_ss)
    ratio_num = body + tail

    ratio_cf = float(t_theta2_s - 2.0 * zeta_sp / wn_sp)
    db_num, db_cf = ratio_num * q_ss, ratio_cf * q_ss

    return Dropback(
        q_ss=q_ss,
        ratio_closed_form=ratio_cf,
        ratio_numerical=ratio_num,
        dropback_closed_form=db_cf,
        dropback_numerical=db_num,
        droop=float(max(0.0, -db_num)),
        q_peak_over_q_ss=float(np.max(q / q_ss)),
        n_samples=int(n + 1),
        horizon_s=float(T),
        tail_fraction=float(abs(tail) / abs(ratio_num)) if ratio_num != 0 else float("nan"),
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class Bandwidth:
    w_180_rad_s: float
    w_bw_gain_rad_s: float
    w_bw_phase_rad_s: float
    w_bw_rad_s: float
    tau_p_s: float
    tau_p_secant_s: float
    gain_at_w180_db: float
    notes: tuple[str, ...] = ()


class _Phase:
    def __init__(self, resp: Callable[[np.ndarray], np.ndarray], w: np.ndarray):
        self.resp, self.w = resp, w
        self.g = np.asarray(resp(w), complex)
        self.mag = np.abs(self.g)
        self.ph = np.unwrap(np.angle(self.g))

    def at(self, wq: float) -> float:
        j = int(np.clip(np.searchsorted(self.w, wq), 0, self.w.size - 1))
        raw = float(np.angle(np.asarray(self.resp(np.array([wq])), complex)[0]))
        k = round((self.ph[j] - raw) / (2 * np.pi))
        return raw + 2 * np.pi * k

    def mag_at(self, wq: float) -> float:
        return float(np.abs(np.asarray(self.resp(np.array([wq])), complex)[0]))


def _last_crossing(x: np.ndarray, level: float, hi: int | None = None) -> int | None:
    d = x[: hi if hi is None else hi + 1] - level
    s = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    return int(s[-1]) if s.size else None


def bandwidth_and_phase_delay(sys: StateSpace | Callable[[np.ndarray], np.ndarray],
                              index: LongitudinalIndex | None = None,
                              i_out: int | None = None, i_in: int = 0,
                              w_min: float = 1e-2, w_max: float = 1e3,
                              n_grid: int = 6001, check_sign: bool = True) -> Bandwidth:
    """sys is a StateSpace or any callable w -> G(jw).

    tau_p_s and tau_p_secant_s are two readings of the ADS-33 phase delay formula. A pure delay
    comes back unchanged from both, anything else gives two different numbers.
    """
    notes: list[str] = []
    if isinstance(sys, StateSpace):
        if i_out is None:
            i_out = _pitch_attitude_output(sys, index)
        def resp(w, o=i_out):
            return sys.freqresp(1j * np.asarray(w, float), o, i_in)
    else:
        resp = sys

    for _ in range(3):
        w = np.logspace(np.log10(w_min), np.log10(w_max), n_grid)
        p = _Phase(resp, w)
        if check_sign and abs(p.ph[0]) > 0.75 * np.pi:
            raise ValueError(
                f"low-frequency phase is {p.ph[0] * RAD2DEG:.1f} deg, so the DC gain is "
                "negative and the whole phase curve is 180 deg off what ADS-33 assumes "
                "(positive stick, positive attitude). Every number this would return is "
                "shifted by half a turn. Negate the input column or the response - an "
                "elevator input needs it, since nose-up elevator is negative - or pass "
                "check_sign=False deliberately."
            )
        j = _last_crossing(p.ph, -np.pi)
        if j is None:
            raise ValueError(f"phase does not cross -180 deg in [{w_min:g}, {w_max:g}] rad/s")
        w180 = brentq(lambda x, _p=p: _p.at(x) + np.pi, w[j], w[j + 1],
                      xtol=1e-15, rtol=8.9e-16)
        if 2 * w180 <= w[-1] / 1.01:
            break
        w_max = 6 * w180
    else:
        raise ValueError("could not bracket 2*w_180 inside the frequency grid")

    ph_2 = p.at(2 * w180)
    tau_p = float(-(ph_2 + np.pi) / w180)
    tau_p_secant = float(-ph_2 / (2 * w180))

    mag180 = p.mag_at(w180)
    gain_db = float(20 * np.log10(mag180))

    j180 = int(np.searchsorted(w, w180))
    target = 2.0 * mag180
    k = _last_crossing(p.mag, target, j180)
    if k is None:
        w_gain = float("nan")
        notes.append("magnitude never reaches 6 dB above its value at w_180 below w_180; "
                     "there is no gain-limited bandwidth for this response")
    else:
        w_gain = float(brentq(lambda x: p.mag_at(x) - target, w[k], w[k + 1],
                              xtol=1e-14, rtol=8.9e-16))

    m = _last_crossing(p.ph, -0.75 * np.pi, j180)
    if m is None:
        w_phase = float("nan")
        notes.append("phase does not cross -135 deg below w_180")
    else:
        w_phase = float(brentq(lambda x: p.at(x) + 0.75 * np.pi, w[m], w[m + 1],
                               xtol=1e-14, rtol=8.9e-16))

    both = [x for x in (w_gain, w_phase) if np.isfinite(x)]
    w_bw = float(min(both)) if both else float("nan")
    if len(both) < 2:
        notes.append("bandwidth taken from the one available criterion, not min(gain, phase)")

    return Bandwidth(float(w180), w_gain, w_phase, w_bw, tau_p, tau_p_secant, gain_db,
                     tuple(notes))


@dataclass(frozen=True)
class NealSmith:
    w_bw_rad_s: float
    pilot_gain: float
    pilot_lead_s: float
    pilot_lag_s: float
    pilot_compensation_deg: float
    resonance_db: float
    droop_db: float
    converged: bool
    notes: tuple[str, ...] = ()


def neal_smith(sys: StateSpace | Callable[[np.ndarray], np.ndarray],
               w_bw_rad_s: float = 3.0, *, experimental: bool = False,
               index: LongitudinalIndex | None = None,
               i_out: int | None = None, i_in: int = 0,
               tau_pilot_s: float = 0.3, droop_db: float = -3.0,
               w_min: float = 1e-2, w_max: float = 1e2, n_grid: int = 2001) -> NealSmith:
    """Published versions disagree on the pilot model, on what sets its gain and on where the
    -90 deg condition is read, by several dB for one aircraft. This is one of them, unchecked."""
    if not experimental:
        raise RuntimeError(
            "neal_smith is gated behind experimental=True: published implementations of the "
            "criterion disagree and there is no canonical one, so this returns one opinion "
            "rather than a verified result. Read the docstring, then pass experimental=True."
        )

    if isinstance(sys, StateSpace):
        if i_out is None:
            i_out = _pitch_attitude_output(sys, index)
        def yc(w, o=i_out):
            return sys.freqresp(1j * np.asarray(w, float), o, i_in)
    else:
        yc = sys

    w = np.logspace(np.log10(w_min), np.log10(w_max), n_grid)
    gc_grid = np.asarray(yc(w), complex)

    def lead_lag(wv: np.ndarray, T: float) -> np.ndarray:
        s = 1j * np.asarray(wv, float)
        return (1.0 + T * s) if T >= 0 else 1.0 / (1.0 - T * s)

    def closed(wv: np.ndarray, gcv: np.ndarray, k: float, T: float) -> np.ndarray:
        yp = k * lead_lag(wv, T) * np.exp(-1j * np.asarray(wv, float) * tau_pilot_s)
        ol = yp * gcv
        return ol / (1.0 + ol)

    w_bw_arr = np.array([w_bw_rad_s])
    gc_bw = np.asarray(yc(w_bw_arr), complex)
    below = w <= w_bw_rad_s
    notes = ["one implementation among several that disagree; not validated against a "
             "reference and not covered by any test in this package"]

    def _bracket(f, xs):
        v = np.array([f(x) for x in xs])
        ok = np.nonzero(np.isfinite(v[:-1]) & np.isfinite(v[1:])
                        & (np.sign(v[:-1]) * np.sign(v[1:]) < 0))[0]
        return (xs[ok[0]], xs[ok[0] + 1]) if ok.size else None

    def gain_for_bandwidth(T: float) -> float:
        def f(lk):
            return float(np.angle(closed(w_bw_arr, gc_bw, np.exp(lk), T)[0]) * RAD2DEG + 90.0)
        br = _bracket(f, np.linspace(-12.0, 12.0, 241))
        if br is None:
            return float("nan")
        return float(np.exp(brentq(f, br[0], br[1], xtol=1e-13, rtol=8.9e-16)))

    def droop_of(T: float) -> float:
        k = gain_for_bandwidth(T)
        if not np.isfinite(k):
            return float("nan")
        return float(20 * np.log10(np.min(np.abs(closed(w[below], gc_grid[below], k, T)))))

    converged = True
    br = _bracket(lambda t: droop_of(t) - droop_db, np.linspace(-2.0, 5.0, 141))
    if br is None:
        T = 0.0
        notes.append("could not bracket a pilot time constant meeting the droop limit; "
                     "fell back to a pure-gain pilot, so the droop constraint is not enforced")
        converged = False
    else:
        T = float(brentq(lambda t: droop_of(t) - droop_db, br[0], br[1],
                         xtol=1e-12, rtol=8.9e-16))
    k = gain_for_bandwidth(T)
    if not np.isfinite(k):
        raise ValueError("no pilot gain achieves -90 deg closed-loop phase at w_bw; "
                         "the requested bandwidth is not reachable for this plant")
    cl = closed(w, gc_grid, k, T)
    comp = float(np.angle(lead_lag(w_bw_arr, T)[0]) * RAD2DEG)

    return NealSmith(
        w_bw_rad_s=float(w_bw_rad_s),
        pilot_gain=k,
        pilot_lead_s=float(max(T, 0.0)),
        pilot_lag_s=float(max(-T, 0.0)),
        pilot_compensation_deg=comp,
        resonance_db=float(20 * np.log10(np.max(np.abs(cl)))),
        droop_db=float(20 * np.log10(np.min(np.abs(cl[below])))),
        converged=converged,
        notes=tuple(notes),
    )
