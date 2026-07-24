from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from ..lti import StateSpace
from ..modes import identify_longitudinal
from .contract import (
    COHERENCE_GATE,
    MIN_SEGMENTS_FOR_SIGMA,
    PHUGOID_ONLY_BELOW_HZ,
    RIGID_BODY_BAND_HZ,
    SHORT_PERIOD_FIX,
    SHORT_PERIOD_NEEDS_EXCITATION,
    Tier,
    Unavailable,
)
from .resample import ResampledLog, resample
from .synth import FlightLog

G_FPS2 = 32.174

# enough for phugoid drift, too low to follow a short period
DETREND_ORDER_Q = 2
DETREND_ORDER_THETA = 3
MIN_CYCLES_IN_SEGMENT = 2.0

ML_WEIGHT_ITERS = 3

# tuned on synthetic turbulence, 0 gave 40-50% coverage in rough air
SEGMENT_ERROR_CORRELATION = 0.25

# against a 4-state truth wn is up to 1.2% off, zeta 1.9%
MODEL_ERROR_FRACTION = 0.02

DIVERGENCE_BOUND = 1e12

DEFAULT_SEGMENT_S = 5.5
DEFAULT_LEAD_S = 0.3
MIN_SEGMENT_S = 3.0
DEFAULT_U0_FPS = 100.0

ACTIVE_FRACTION = 0.25
MIN_ELEVATOR_TRAVEL = 0.01


def _discretise_foh(A: np.ndarray, b: np.ndarray, dt: float):
    # x[k+1] = Ad x[k] + G0 u[k] + G1 (u[k+1] - u[k])/dt
    n = A.shape[0]
    M = np.zeros((n + 2, n + 2))
    M[:n, :n] = A
    M[:n, n] = b
    M[n, n + 1] = 1.0
    Md = expm(M * dt)
    return Md[:n, :n], Md[:n, n], Md[:n, n + 1]


def _sp_matrices(p: np.ndarray):
    za, ma, mq, mde = p[0], p[1], p[2], p[3]
    A = np.array([[za, 1.0, 0.0],
                  [ma, mq, 0.0],
                  [0.0, 1.0, 0.0]])
    return A, np.array([0.0, mde, 0.0])


def simulate(p: np.ndarray, de: np.ndarray, dt: float) -> np.ndarray:
    # p = [Z_alpha, M_alpha, M_q, M_de, alpha0, q0, theta0]
    A, b = _sp_matrices(p)
    Ad, G0, G1 = _discretise_foh(A, b, dt)
    n = de.size
    du = np.empty(n)
    du[:-1] = np.diff(de) / dt
    du[-1] = 0.0
    x = np.empty((n, 3))
    x[0] = p[4:7]
    for k in range(1, n):
        x[k] = Ad @ x[k - 1] + G0 * de[k - 1] + G1 * du[k - 1]
        if not np.isfinite(x[k]).all() or np.max(np.abs(x[k])) > DIVERGENCE_BOUND:
            # least_squares tries unstable parameters and cannot rank a nan
            x[k:] = np.clip(np.nan_to_num(x[k], nan=DIVERGENCE_BOUND,
                                          posinf=DIVERGENCE_BOUND, neginf=-DIVERGENCE_BOUND),
                            -DIVERGENCE_BOUND, DIVERGENCE_BOUND)
            break
    return x


def _second_order(za: float, ma: float, mq: float) -> tuple[float, float]:
    w = np.linalg.eigvals(np.array([[za, 1.0], [ma, mq]]))
    if np.max(np.abs(w.imag)) > 1e-9:
        lam = w[int(np.argmax(w.imag))]
        return float(abs(lam)), float(-lam.real / abs(lam))
    prod = float((w[0] * w[1]).real)
    if prod <= 0:
        return float("nan"), float("nan")
    wn = float(np.sqrt(prod))
    return wn, float(-(w[0] + w[1]).real / (2 * wn))


def _noise_sigma(x: np.ndarray) -> float:
    # the second difference of white noise has variance 6 sigma^2
    if x.size < 8:
        return 1e-6
    d = x[2:] - 2 * x[1:-1] + x[:-2]
    mad = float(np.median(np.abs(d - np.median(d))))
    return max(mad / 0.6745 / np.sqrt(6.0), 1e-9)


def _detrend_basis(n: int, order: int) -> np.ndarray | None:
    if order < 0 or n <= order + 1:
        return None
    tn = np.linspace(0.0, 1.0, n)
    Q, _ = np.linalg.qr(np.vander(tn, order + 1))
    return Q


def band_power_fraction(x: np.ndarray, rate_hz: float,
                        band: tuple[float, float] = RIGID_BODY_BAND_HZ) -> float:
    x = np.asarray(x, float)
    if x.size < 16:
        return 0.0
    x = x - x.mean()
    p = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    f = np.fft.rfftfreq(x.size, 1.0 / rate_hz)
    total = float(p.sum())
    if total <= 0:
        return 0.0
    return float(p[(f >= band[0]) & (f <= band[1])].sum() / total)


def excitation_coherence(rl: ResampledLog,
                         band: tuple[float, float] = RIGID_BODY_BAND_HZ) -> float:
    # whole log only, a 5 s segment reads near 1 whatever is in it
    from scipy.signal import coherence

    if not rl.has("elevator", "q_rad_s") or rl.t.size < 256:
        return 0.0
    de = rl.signals["elevator"]
    if np.std(de) < 1e-12 or np.std(rl.signals["q_rad_s"]) < 1e-12:
        return 0.0
    nper = min(256, rl.t.size // 4)
    f, cxy = coherence(de, rl.signals["q_rad_s"], fs=rl.rate_hz, nperseg=nper)
    m = (f >= band[0]) & (f <= band[1]) & np.isfinite(cxy)
    return float(np.max(cxy[m])) if np.any(m) else 0.0


def find_segments(rl: ResampledLog, segment_s: float = DEFAULT_SEGMENT_S,
                  lead_s: float = DEFAULT_LEAD_S,
                  min_segment_s: float = MIN_SEGMENT_S) -> list[tuple[int, int]]:
    if not rl.has("elevator") or rl.t.size < 32:
        return []
    de = rl.signals["elevator"]
    dt = rl.dt

    win = max(3, int(round(10.0 / dt)) | 1)
    pad = np.pad(de, win // 2, mode="edge")
    trim = np.convolve(pad, np.ones(win) / win, "valid")[: de.size]
    hp = de - trim
    peak = float(np.max(np.abs(hp)))
    if peak < MIN_ELEVATOR_TRAVEL:
        return []

    active = np.abs(hp) > ACTIVE_FRACTION * peak
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return []
    joint = int(round(1.0 / dt))
    starts = [idx[0]] + [idx[k + 1] for k in np.flatnonzero(np.diff(idx) > joint)]
    ends = [idx[k] for k in np.flatnonzero(np.diff(idx) > joint)] + [idx[-1]]

    out: list[tuple[int, int]] = []
    lead = int(round(lead_s / dt))
    want = int(round(segment_s / dt))
    for k, s in enumerate(starts):
        i0 = max(0, s - lead)
        i1 = min(rl.t.size, i0 + want)
        if k + 1 < len(starts):
            i1 = min(i1, starts[k + 1])
        if (i1 - i0) * dt >= min_segment_s and i1 > ends[k]:
            out.append((i0, i1))
    return out


@dataclass
class SegmentFit:
    t0: float
    t1: float
    n_samples: int
    wn_rad_s: float
    zeta: float
    params: dict[str, float]
    u0_fps: float
    converged: bool
    rms_q_rad_s: float
    noise_q_rad_s: float
    band_fraction: float
    used_theta: bool
    gn_sigma_wn: float
    # Gauss-Newton, far too narrow in rough air. For comparison only
    gn_sigma_zeta: float
    notes: list[str] = field(default_factory=list)

    @property
    def cycles_in_segment(self) -> float:
        if not np.isfinite(self.wn_rad_s):
            return float("nan")
        return float(self.wn_rad_s * (self.t1 - self.t0) / (2 * np.pi))

    @property
    def usable(self) -> bool:
        return (self.converged and np.isfinite(self.wn_rad_s) and np.isfinite(self.zeta)
                and self.wn_rad_s > 0 and 0.0 < self.zeta < 2.0
                and self.cycles_in_segment >= MIN_CYCLES_IN_SEGMENT)

    def __repr__(self) -> str:
        return (f"SegmentFit({self.t0:.1f}-{self.t1:.1f}s: wn={self.wn_rad_s:.3f} rad/s, "
                f"zeta={self.zeta:.3f}, "
                f"resid/noise={self.rms_q_rad_s / max(self.noise_q_rad_s, 1e-12):.1f}"
                f"{'' if self.usable else ', REJECTED'})")


@dataclass
class LogFit:
    sys: StateSpace | None
    wn_rad_s: float | Unavailable
    zeta: float | Unavailable
    sigma_wn: float | Unavailable
    sigma_zeta: float | Unavailable
    u0_fps: float
    tier: Tier
    segments: list[SegmentFit] = field(default_factory=list)
    coherence: float = 0.0
    notes: list[str] = field(default_factory=list)
    refusals: list[Unavailable] = field(default_factory=list)

    @property
    def used(self) -> list[SegmentFit]:
        return [s for s in self.segments if s.usable]

    @property
    def n_used(self) -> int:
        return len(self.used)

    @property
    def trustworthy(self) -> bool:
        return (self.sys is not None and not self.refusals
                and isinstance(self.wn_rad_s, float) and isinstance(self.sigma_wn, float)
                and isinstance(self.zeta, float) and isinstance(self.sigma_zeta, float))

    def summary(self) -> str:
        lines = [f"tier: {self.tier.name}   segments used: {self.n_used}/{len(self.segments)}"]
        if isinstance(self.wn_rad_s, float):
            sw = (f"+-{1.96*self.sigma_wn:.3f}" if isinstance(self.sigma_wn, float)
                  else "  (no interval)")
            sz = (f"+-{1.96*self.sigma_zeta:.3f}" if isinstance(self.sigma_zeta, float)
                  else "  (no interval)")
            lines.append(f"  wn_sp   = {self.wn_rad_s:.4f} {sw} rad/s (95%)")
            lines.append(f"  zeta_sp = {self.zeta:.4f} {sz} (95%)")
        lines.append(f"  elevator->q coherence in band: {self.coherence:.2f}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        for u in self.refusals:
            lines.append(f"  {u!r}")
        return "\n".join(lines)


def _seed(de: np.ndarray, q: np.ndarray, theta: np.ndarray, rate_hz: float) -> np.ndarray:
    qa = q - q.mean()
    p = np.abs(np.fft.rfft(qa * np.hanning(qa.size))) ** 2
    f = np.fft.rfftfreq(qa.size, 1.0 / rate_hz)
    m = (f >= RIGID_BODY_BAND_HZ[0]) & (f <= RIGID_BODY_BAND_HZ[1])
    wn0 = 2 * np.pi * float(f[m][np.argmax(p[m])]) if np.any(m) and p[m].max() > 0 else 4.0
    wn0 = float(np.clip(wn0, 0.5, 30.0))
    z0 = 0.5
    za0 = -z0 * wn0
    mq0 = -z0 * wn0
    ma0 = za0 * mq0 - wn0 ** 2
    d = de - de.mean()
    amp = float(np.std(d))
    gain = wn0 * float(np.std(qa)) / amp if amp > 1e-9 else wn0
    sgn = np.sign(float(np.dot(d, qa))) or 1.0
    return np.array([za0, ma0, mq0, sgn * gain, 0.0, float(q[0]), float(theta[0])])


def fit_segment(rl: ResampledLog, t0: float | None = None, t1: float | None = None,
                u0_fps: float | None = None, use_theta: bool = True,
                detrend_q: int = DETREND_ORDER_Q,
                detrend_theta: int = DETREND_ORDER_THETA,
                weight_iters: int = ML_WEIGHT_ITERS) -> SegmentFit:
    seg = rl if (t0 is None and t1 is None) else rl.slice(
        rl.t[0] if t0 is None else t0, rl.t[-1] + rl.dt if t1 is None else t1)
    notes: list[str] = []

    n = seg.t.size
    dt = seg.dt
    q = np.asarray(seg.signals["q_rad_s"], float)
    de = np.asarray(seg.signals["elevator"], float)
    de = de - de.mean()
    theta = np.asarray(seg.signals.get("theta_rad", np.zeros(n)), float)
    has_theta = use_theta and "theta_rad" in seg.signals

    if u0_fps is None:
        if "airspeed_fps" in seg.signals:
            u0_fps = float(np.mean(seg.signals["airspeed_fps"]))
        else:
            u0_fps = DEFAULT_U0_FPS
            notes.append(f"no airspeed channel; assumed U0 = {DEFAULT_U0_FPS:.0f} ft/s, which "
                         "scales M_alpha and hence the returned A matrix, though not wn/zeta")

    Qq = _detrend_basis(n, detrend_q)
    Qt = _detrend_basis(n, detrend_theta) if has_theta else None

    def errors(p):
        x = simulate(p, de, dt)
        eq = x[:, 1] - q
        if Qq is not None:
            eq = eq - Qq @ (Qq.T @ eq)
        if Qt is None:
            return eq, None
        et = x[:, 2] - theta
        et = et - Qt @ (Qt.T @ et)
        return eq, et

    w_q = _noise_sigma(q)
    w_t = _noise_sigma(theta) if has_theta else 1.0
    p = _seed(de, q, theta, seg.rate_hz)
    sol = None
    for _ in range(max(1, weight_iters)):
        def residual(pp, wq=w_q, wt=w_t):
            eq, et = errors(pp)
            return np.concatenate([eq / wq] + ([et / wt] if et is not None else []))

        sol = least_squares(residual, p, method="trf", x_scale="jac", max_nfev=4000)
        p = sol.x
        eq, et = errors(p)
        w_q = max(float(np.sqrt(np.mean(eq ** 2))), 1e-9)
        if et is not None:
            w_t = max(float(np.sqrt(np.mean(et ** 2))), 1e-9)

    wn, zeta = _second_order(p[0], p[1], p[2])
    eq, _ = errors(p)
    gn_wn, gn_z = _gn_sigma(sol, p)

    noise_q = _noise_sigma(q)
    rms_q = float(np.sqrt(np.mean(eq ** 2)))
    if rms_q > 4 * noise_q:
        notes.append(f"residual is {rms_q/max(noise_q,1e-12):.1f}x the gyro noise floor; "
                     "turbulence or un-modelled dynamics dominate this segment")
    band = band_power_fraction(de, seg.rate_hz)
    if band < 0.2:
        notes.append(f"only {100*band:.0f}% of elevator power is in the "
                     f"{RIGID_BODY_BAND_HZ[0]:g}-{RIGID_BODY_BAND_HZ[1]:g} Hz band")

    fit = SegmentFit(
        t0=float(seg.t[0]), t1=float(seg.t[-1]), n_samples=n,
        wn_rad_s=wn, zeta=zeta,
        params={"Z_alpha": float(p[0]), "M_alpha": float(p[1]), "M_q": float(p[2]),
                "M_de": float(p[3]), "alpha0": float(p[4]), "q0": float(p[5]),
                "theta0": float(p[6])},
        u0_fps=float(u0_fps), converged=bool(sol.status > 0),
        rms_q_rad_s=rms_q, noise_q_rad_s=noise_q, band_fraction=band,
        used_theta=has_theta, gn_sigma_wn=gn_wn, gn_sigma_zeta=gn_z, notes=notes,
    )
    if np.isfinite(fit.cycles_in_segment) and fit.cycles_in_segment < MIN_CYCLES_IN_SEGMENT:
        notes.append(f"only {fit.cycles_in_segment:.1f} short-period cycles fit in this "
                     f"segment; the order-{detrend_q} detrend cannot be separated from the "
                     "mode itself, so this segment is rejected")
    return fit


def _gn_sigma(sol, p: np.ndarray) -> tuple[float, float]:
    try:
        J = sol.jac
        m, k = J.shape
        if m <= k:
            return float("nan"), float("nan")
        JTJ = J.T @ J
        cov = np.linalg.inv(JTJ) * (2.0 * sol.cost / (m - k))
        g = np.zeros((2, 3))
        base = np.array(_second_order(p[0], p[1], p[2]))
        for i in range(3):
            h = 1e-6 * max(abs(p[i]), 1.0)
            pp = p.copy()
            pp[i] += h
            g[:, i] = (np.array(_second_order(pp[0], pp[1], pp[2])) - base) / h
        c = g @ cov[:3, :3] @ g.T
        return float(np.sqrt(max(c[0, 0], 0.0))), float(np.sqrt(max(c[1, 1], 0.0)))
    except (np.linalg.LinAlgError, ValueError):
        return float("nan"), float("nan")


def sigma_from_scatter(values: np.ndarray, metric: str,
                       rho: float = SEGMENT_ERROR_CORRELATION,
                       model_error: float = MODEL_ERROR_FRACTION) -> float | Unavailable:
    # segments of one flight share their air and trim, hence rho
    # the model error is a floor, more segments do not shrink it
    from scipy.stats import t as student_t

    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = v.size
    if n < MIN_SEGMENTS_FOR_SIGMA:
        return Unavailable(
            metric,
            f"only {n} usable manoeuvre{'' if n == 1 else 's'}; below {MIN_SEGMENTS_FOR_SIGMA} "
            "the across-segment scatter is noise, not an uncertainty",
            f"fly at least {MIN_SEGMENTS_FOR_SIGMA} clean doublets. The optimiser's own "
            "covariance is not a substitute: it under-covers at 44-56% against a nominal 95%.",
            Tier.DOUBLET,
        )
    s = float(np.std(v, ddof=1))
    sem = s * float(np.sqrt(1.0 / n + rho * (1.0 - 1.0 / n)))
    sem *= float(student_t.ppf(0.975, n - 1)) / 1.959963985
    floor = model_error * abs(float(np.mean(v)))
    return float(np.hypot(sem, floor))


def _assemble(wn: float, zeta: float, u0_fps: float, m_de: float,
              wn_ph: float, zeta_ph: float) -> StateSpace:
    # the speed row is made up (Lanchester), a doublet says nothing about the phugoid
    z_w = -2.0 * zeta * wn
    m_q = 0.0
    m_w = -(wn ** 2) / u0_fps
    x_u = -2.0 * zeta_ph * wn_ph
    z_u = -(wn_ph ** 2) * u0_fps / G_FPS2
    A = np.array([
        [x_u, 0.0, 0.0, -G_FPS2],
        [z_u, z_w, u0_fps, 0.0],
        [0.0, m_w, m_q, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    B = np.array([[0.0], [0.0], [m_de], [0.0]])
    return StateSpace(A, B, state_names=("u", "w", "q", "theta"),
                      input_names=("elevator",))


def fit_log(source: FlightLog | ResampledLog, rate_hz: float | None = None,
            u0_fps: float | None = None, use_theta: bool = True,
            segment_s: float = DEFAULT_SEGMENT_S,
            coherence_gate: float = COHERENCE_GATE) -> LogFit:
    rl = source if isinstance(source, ResampledLog) else resample(source, rate_hz)
    notes = list(rl.notes)
    refusals: list[Unavailable] = list(rl.refusals)
    u0_default = u0_fps or DEFAULT_U0_FPS
    coh = 0.0

    def refuse(reason: str, fix: str, fits: list[SegmentFit] | None = None) -> LogFit:
        u = Unavailable("short_period", reason, fix, Tier.DOUBLET)
        refusals.append(u)
        return LogFit(None, u, u, u, u, u0_default, Tier.PASSIVE, fits or [], coh,
                      notes, refusals)

    if refusals:
        u = refusals[0]
        return LogFit(None, u, u, u, u, u0_default, Tier.PASSIVE, [], coh, notes, refusals)
    if not rl.has("elevator", "q_rad_s"):
        return refuse("log has no elevator or pitch-rate signal",
                      "enable the AETR and IMU messages in LOG_BITMASK")
    if rl.rate_hz < PHUGOID_ONLY_BELOW_HZ:
        return refuse(
            f"the log's slowest required channel achieved only {rl.rate_hz:.1f} Hz, below the "
            f"{PHUGOID_ONLY_BELOW_HZ:.0f} Hz rigid-body threshold; at that rate the elevator "
            "edge timing alone biases omega_n by about +5%",
            "raise LOG_BITMASK / SCHED_LOOP_RATE so ATT, IMU and AETR all log at 25 Hz or "
            "better, then re-fly the doublets")

    coh = excitation_coherence(rl)
    if coh < coherence_gate:
        return refuse(
            f"{SHORT_PERIOD_NEEDS_EXCITATION} (peak elevator->q coherence {coh:.2f} in the "
            f"{RIGID_BODY_BAND_HZ[0]:g}-{RIGID_BODY_BAND_HZ[1]:g} Hz band, gate "
            f"{coherence_gate:g})", SHORT_PERIOD_FIX)

    spans = find_segments(rl, segment_s=segment_s)
    if not spans:
        return refuse("no elevator manoeuvre found in this log", SHORT_PERIOD_FIX)

    valid = rl.valid
    fits: list[SegmentFit] = []
    for i0, i1 in spans:
        if not np.all(valid[i0:i1]):
            notes.append(f"segment at {rl.t[i0]:.1f}s spans a bridged dropout, skipped")
            continue
        fits.append(fit_segment(rl, float(rl.t[i0]), float(rl.t[i1 - 1] + rl.dt),
                                u0_fps=u0_fps, use_theta=use_theta))

    used = [f for f in fits if f.usable]
    if not used:
        return refuse(f"none of the {len(fits)} manoeuvres produced a usable fit",
                      SHORT_PERIOD_FIX, fits)

    wns = np.array([f.wn_rad_s for f in used])
    zts = np.array([f.zeta for f in used])
    mdes = np.array([f.params["M_de"] for f in used])
    u0 = float(np.mean([f.u0_fps for f in used]))

    wn = float(np.mean(wns))
    zeta = float(np.mean(zts))
    sig_wn = sigma_from_scatter(wns, "short_period_wn")
    sig_z = sigma_from_scatter(zts, "short_period_zeta")

    if len(fits) > len(used):
        notes.append(f"{len(fits) - len(used)} of {len(fits)} manoeuvres rejected before "
                     "aggregation; see the per-segment notes")
    if isinstance(sig_wn, float):
        notes.append(f"sigma is the across-segment scatter of {len(used)} independent fits "
                     f"({100*np.std(wns, ddof=1)/wn:.1f}% per-segment spread on wn), t-corrected. "
                     "The optimiser's own covariance is computed per segment but never used.")
    notes.append("phugoid in the returned A matrix is a placeholder, not a measurement; a "
                 "short doublet contains no phugoid information")

    wn_ph = float(np.sqrt(2.0) * G_FPS2 / u0)
    sysid = _assemble(wn, zeta, u0, float(np.mean(mdes)), wn_ph, 0.05)
    m = identify_longitudinal(sysid)
    if m.ambiguous:
        notes.append("mode separation on the assembled system is ambiguous: " +
                     "; ".join(m.notes))

    return LogFit(sysid, wn, zeta, sig_wn, sig_z, u0, Tier.DOUBLET, fits, coh, notes,
                  refusals)


def _equation_error_omega_n(rl: ResampledLog) -> float:
    # biased, only here so a test can show it
    q = rl.signals["q_rad_s"]
    de = rl.signals["elevator"] - np.mean(rl.signals["elevator"])
    X = np.column_stack([q[1:-1], q[:-2], de[1:-1], de[:-2], np.ones(q.size - 2)])
    c = np.linalg.lstsq(X, q[2:], rcond=None)[0]
    z = np.roots([1.0, -c[0], -c[1]]).astype(complex)
    lam = np.log(z) / rl.dt
    osc = lam[np.abs(lam.imag) > 1e-9]
    return float(np.abs(osc[0])) if osc.size else float(np.max(np.abs(lam)))
