from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import hankel
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt, find_peaks, hilbert
from scipy.stats import t as student_t

from ..lti import Mode
from .contract import Tier, Unavailable
from .synth import FlightLog

# 10-40 s is typical for a small fixed wing
PHUGOID_BAND_S = (8.0, 60.0)

# faster than 0.6 s is structure
DUTCH_ROLL_BAND_S = (0.6, 8.0)

# not a mode/no-mode threshold, white noise passes 3-38% of the time
MIN_FIT_QUALITY = 0.55

COVERAGE_VERIFIED_MAX_ZETA = 0.70

DECAY_NOISE_CONSISTENT = 0.60

# on a planted phugoid 2 is biased high and 6 is mostly noise
CORRELATION_LAGS_PER_PERIOD = 4.0

# RMS of the last third over the first, above this it is still being driven
PERSISTENCE_RATIO = 0.55

BLOCK_PERIODS = 6.0
MIN_BLOCKS = 3

DR_CHANNEL_AGREEMENT = 0.25


@dataclass(frozen=True)
class Estimate:
    value: float
    sigma: float
    unit: str = ""
    n: int = 0
    method: str = ""

    @property
    def rel(self) -> float:
        return abs(self.sigma / self.value) if self.value else float("inf")

    def interval(self, k: float = 2.0) -> tuple[float, float]:
        return (self.value - k * self.sigma, self.value + k * self.sigma)

    def __repr__(self) -> str:
        u = f" {self.unit}" if self.unit else ""
        return f"{self.value:.4g} +/- {self.sigma:.3g}{u}"


@dataclass(frozen=True)
class Pole:
    s: complex
    amplitude: float

    @property
    def mode(self) -> Mode:
        return Mode(self.s)

    @property
    def period_s(self) -> float:
        return self.mode.period_s

    @property
    def zeta(self) -> float:
        return self.mode.zeta

    @property
    def wn_rad_s(self) -> float:
        return self.mode.wn_rad_s

    def __repr__(self) -> str:
        return (f"Pole(T={self.period_s:.3g}s, zeta={self.zeta:.3f}, "
                f"amp={self.amplitude:.3g})")


@dataclass
class ModalFit:
    metric: str
    period: Estimate
    wn: Estimate
    zeta: Estimate
    source: str = ""
    n_segments: int = 1
    fit_quality: float = float("nan")
    coverage_verified: bool = True

    decay_fraction: float = float("nan")
    cross_check: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return True

    @property
    def eigenvalue(self) -> complex:
        wn, z = self.wn.value, self.zeta.value
        return complex(-z * wn, wn * np.sqrt(max(0.0, 1.0 - z * z)))

    @property
    def zeta_wn(self) -> Estimate:
        z, wn = self.zeta.value, self.wn.value
        s = float(np.hypot(wn * self.zeta.sigma, z * self.wn.sigma))
        return Estimate(float(z * wn), s, "rad/s", min(self.zeta.n, self.wn.n),
                        "zeta*wn, factors propagated as independent")

    @property
    def mode(self) -> Mode:
        return Mode(self.eigenvalue, name=self.metric)

    def __repr__(self) -> str:
        return (f"ModalFit({self.metric} from {self.source}: T={self.period!r}, "
                f"zeta={self.zeta!r}, R2={self.fit_quality:.2f}, "
                f"decay={self.decay_fraction:.2f}, n={self.n_segments})")


def resample_uniform(t, y, rate_hz: float | None = None,
                     max_gap_s: float | None = None) -> tuple[np.ndarray, np.ndarray, float] | None:
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    good = np.isfinite(t) & np.isfinite(y)
    t, y = t[good], y[good]
    if len(t) < 8:
        return None
    order = np.argsort(t)
    t, y = t[order], y[order]
    d = np.diff(t)
    d = d[d > 0]
    if len(d) < 4:
        return None
    if max_gap_s is not None and float(d.max()) > max_gap_s:
        return None
    dt = float(np.median(d)) if rate_hz is None else 1.0 / rate_hz
    if dt <= 0 or (t[-1] - t[0]) / dt < 8:
        return None
    grid = np.arange(t[0], t[-1], dt)
    return grid, np.interp(grid, t, y), dt


def _lowpass(y: np.ndarray, dt: float, f_cut_hz: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 / dt
    wn = min(f_cut_hz / nyq, 0.45)
    if wn <= 0 or len(y) < 4 * (order + 1):
        return y
    b, a = butter(order, wn, btype="low")
    return filtfilt(b, a, y)


def _bandpass(y: np.ndarray, dt: float, lo_hz: float, hi_hz: float,
              order: int = 3) -> np.ndarray:
    nyq = 0.5 / dt
    lo, hi = lo_hz / nyq, min(hi_hz / nyq, 0.45)
    if not (0 < lo < hi) or len(y) < 6 * (order + 1):
        return y
    b, a = butter(order, (lo, hi), btype="band")
    return filtfilt(b, a, y)


def _dominant_period(y: np.ndarray, dt: float, band_s: tuple[float, float]) -> float | None:
    n = len(y)
    if n < 16:
        return None
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft((y - y.mean()) * w)) ** 2
    f = np.fft.rfftfreq(n, dt)
    lo, hi = 1.0 / band_s[1], 1.0 / band_s[0]
    sel = (f >= lo) & (f <= hi)
    if not np.any(sel) or not np.any(spec[sel] > 0):
        return None
    return float(1.0 / f[sel][int(np.argmax(spec[sel]))])


def log_decrement(t, y, band_s: tuple[float, float] | None = None,
                  min_peaks: int = 4) -> ModalFit | Unavailable:
    metric = "log_decrement"
    r = resample_uniform(t, y)
    if r is None:
        return Unavailable(metric, "record too short or too gappy to resample",
                           "log at least 8 usable samples spanning several cycles")
    tu, yu, dt = r
    if band_s is not None:
        yu = _bandpass(yu, dt, 1.0 / band_s[1], 1.0 / band_s[0])
    yu = yu - float(np.mean(yu))

    env = np.abs(yu)
    seed = _dominant_period(yu, dt, band_s or (4 * dt, (tu[-1] - tu[0])))
    dist = max(3, int(0.35 * (seed or 20 * dt) / dt))
    idx, _ = find_peaks(env, distance=dist)
    idx = idx[env[idx] > 0.05 * env.max()] if len(idx) else idx
    if len(idx) < min_peaks:
        return Unavailable(metric, f"only {len(idx)} usable peaks, need {min_peaks}",
                           "a longer record, or one where the mode actually rings")

    tp, ap = tu[idx], env[idx]
    A = np.vstack([tp, np.ones_like(tp)]).T
    coef, res, *_ = np.linalg.lstsq(A, np.log(ap), rcond=None)
    sigma_r = float(coef[0])

    dof = len(tp) - 2
    resid = np.log(ap) - A @ coef
    s2 = float(resid @ resid) / dof if dof > 0 else float("inf")
    cov = s2 * np.linalg.inv(A.T @ A)
    sig_sigma_r = float(np.sqrt(max(cov[0, 0], 0.0)))

    half = np.diff(tp)
    period = 2.0 * float(np.mean(half))
    sig_period = 2.0 * float(np.std(half, ddof=1) / np.sqrt(len(half))) if len(half) > 1 else 0.0

    wd = 2 * np.pi / period
    wn = float(np.hypot(sigma_r, wd))
    zeta = float(-sigma_r / wn) if wn > 0 else float("nan")
    if not np.isfinite(zeta):
        return Unavailable(metric, "degenerate fit, natural frequency came out zero",
                           "check the channel actually contains an oscillation")

    dz_dsig = -(wd ** 2) / wn ** 3
    dz_dwd = sigma_r * wd / wn ** 3
    sig_wd = 2 * np.pi * sig_period / period ** 2 if period > 0 else 0.0
    sig_zeta = float(np.hypot(dz_dsig * sig_sigma_r, dz_dwd * sig_wd))
    sig_wn = float(np.hypot(abs(sigma_r) / wn * sig_sigma_r, wd / wn * sig_wd))

    model = np.exp(np.polyval(coef, tu))
    ss = float(np.var(env)) or 1.0
    quality = 1.0 - float(np.mean((env - model) ** 2)) / ss

    return ModalFit(
        metric=metric,
        period=Estimate(period, sig_period, "s", len(tp), metric),
        wn=Estimate(wn, sig_wn, "rad/s", len(tp), metric),
        zeta=Estimate(zeta, sig_zeta, "", len(tp), metric),
        source="peak envelope",
        fit_quality=quality,
        notes=[f"{len(tp)} extrema over {tp[-1] - tp[0]:.1f} s"],
    )


def matrix_pencil(t, y, n_modes: int = 2, pencil: int | None = None) -> list[Pole] | Unavailable:
    metric = "matrix_pencil"
    r = resample_uniform(t, y)
    if r is None:
        return Unavailable(metric, "record too short or too gappy to resample",
                           "log at least 8 usable samples on a regular clock")
    tu, yu, dt = r
    n = len(yu)
    m = 2 * n_modes
    L = pencil if pencil is not None else n // 3
    L = int(np.clip(L, m + 1, n - m - 1))
    if n < 3 * m + 4 or m >= L:
        return Unavailable(metric, f"{n} samples cannot support {n_modes} modes",
                           "a longer segment, or ask for fewer modes")

    Y = hankel(yu[:n - L], yu[n - L - 1:])
    _, sv, Vh = np.linalg.svd(Y, full_matrices=False)
    m = int(min(m, np.sum(sv > sv[0] * 1e-10), Vh.shape[0] - 1))
    if m < 1:
        return Unavailable(metric, "signal is numerically constant",
                           "check the channel is actually logging")

    V = Vh[:m].conj().T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    z = z[np.abs(z) > 1e-12]
    if not len(z):
        return Unavailable(metric, "no poles recovered", "a longer or cleaner segment")
    s = np.log(z.astype(complex)) / dt

    Z = np.exp(np.outer(tu - tu[0], s))
    amps, *_ = np.linalg.lstsq(Z, yu.astype(complex), rcond=None)

    poles = [Pole(complex(si), float(abs(ai))) for si, ai in zip(s, amps, strict=False)]
    poles.sort(key=lambda p: -p.amplitude)
    return poles


def _nls_damped(tu: np.ndarray, yu: np.ndarray, s0: complex) -> tuple[np.ndarray, np.ndarray]:
    span = tu[-1] - tu[0]
    tc = tu - tu[0]

    def resid(p):
        a, b, sr, wd, c0, c1 = p
        return yu - (np.exp(sr * tc) * (a * np.cos(wd * tc) + b * np.sin(wd * tc))
                     + c0 + c1 * tc)

    amp0 = float(np.std(yu)) * np.sqrt(2) or 1.0
    p0 = np.array([amp0, 0.0, s0.real, abs(s0.imag), float(np.mean(yu)), 0.0])
    # bound from the seed frequency, -20/span would cap zeta at 0.26
    lo = np.array([-10 * amp0, -10 * amp0, -3.0 * abs(s0.imag), 0.2 * abs(s0.imag),
                   -np.inf, -np.inf])
    hi = np.array([10 * amp0, 10 * amp0, 5.0 / span, 5.0 * abs(s0.imag), np.inf, np.inf])
    p0 = np.clip(p0, lo + 1e-12, hi - 1e-12)
    out = least_squares(resid, p0, bounds=(lo, hi), max_nfev=4000)
    return out.x, resid(out.x)


def _params_to_modal(p: np.ndarray) -> tuple[float, float, float]:
    sr, wd = float(p[2]), float(p[3])
    wn = float(np.hypot(sr, wd))
    zeta = float(-sr / wn) if wn > 0 else float("nan")
    period = float(2 * np.pi / wd) if wd > 0 else float("inf")
    return period, wn, zeta


def _block_bootstrap(tu, yu, p, resid, period, n_boot, rng) -> dict[str, float]:
    n = len(yu)
    dt = float(tu[1] - tu[0])
    blk = int(np.clip(0.25 * period / dt, 4, max(4, n // 4)))
    fitted = yu - resid
    s0 = complex(p[2], p[3])
    keep = {"period": [], "wn": [], "zeta": []}
    n_blocks = int(np.ceil(n / blk))
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - blk), size=n_blocks)
        r = np.concatenate([resid[s:s + blk] for s in starts])[:n]
        try:
            pb, _ = _nls_damped(tu, fitted + r, s0)
        except Exception:
            continue
        T, wn, z = _params_to_modal(pb)
        if np.isfinite(T) and np.isfinite(z) and 0.0 <= z < 1.0:
            keep["period"].append(T)
            keep["wn"].append(wn)
            keep["zeta"].append(z)
    return {k: float(np.std(v, ddof=1)) if len(v) > 2 else float("nan")
            for k, v in keep.items()}


def correlation_decay(y: np.ndarray, dt: float, period_s: float,
                      n_periods: float = CORRELATION_LAGS_PER_PERIOD
                      ) -> tuple[np.ndarray, np.ndarray] | None:
    # the autocorrelation of a gust-driven mode decays like the free mode does (NExT)
    # divide by n - k, the usual 1/n taper would pass for damping
    x = np.asarray(y, float)
    x = x - x.mean()
    n = len(x)
    lag_n = int(n_periods * period_s / dt)
    if lag_n < 8 or n < 2 * lag_n:
        return None
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    S = np.fft.rfft(x, nfft)
    R = np.fft.irfft(S * np.conj(S), nfft)[:n]
    R = R / np.arange(n, 0, -1)
    if not np.isfinite(R[0]) or R[0] <= 0:
        return None
    R = R[:lag_n] / R[0]
    return np.arange(lag_n) * dt, R


def _prepare(t, y, band_s, target_rate):
    r0 = resample_uniform(t, y)
    if r0 is None:
        return None
    t0, y0, dt0 = r0
    if 1.0 / dt0 > 1.5 * target_rate:
        y0 = _lowpass(y0, dt0, 0.45 * target_rate)
    r = resample_uniform(t0, y0, rate_hz=target_rate)
    if r is None:
        return None
    tu, yu, dt = r
    return tu, _bandpass(yu, dt, 1.0 / band_s[1], 1.0 / band_s[0]), yu, dt


def _point_fit(tu, yb, yu, band_s, n_modes):
    # refine on the raw record, the bandpass puts wn 20% low at zeta 0.3
    poles = matrix_pencil(tu, yb, n_modes=n_modes)
    if isinstance(poles, Unavailable):
        return poles
    inband = [p for p in poles
              if band_s[0] <= p.period_s <= band_s[1] and 0.0 < p.zeta < 0.95]
    if not inband:
        return Unavailable("fit", "no damped oscillation found in the band",
                           "a segment where the mode rings and then decays")
    best = max(inband, key=lambda p: p.amplitude)
    try:
        p, resid = _nls_damped(tu, yu, best.s)
    except Exception as exc:
        return Unavailable("fit", f"refinement failed: {exc}", "a cleaner segment")
    period, wn, zeta = _params_to_modal(p)
    if not (np.isfinite(period) and 0.0 < zeta < 1.0 and band_s[0] <= period <= band_s[1]):
        return Unavailable("fit", "refined fit left the physical band",
                           "a segment with a cleaner decay")
    return p, resid, (period, wn, zeta), best


def _fit_quality(yb: np.ndarray, resid: np.ndarray, dt: float,
                 band_s: tuple[float, float]) -> float:
    rb = _bandpass(np.asarray(resid, float), dt, 1.0 / band_s[1], 1.0 / band_s[0])
    return 1.0 - float(np.var(rb)) / (float(np.var(yb)) or 1.0)


def decay_fraction(y: np.ndarray, period_seed: float, dt: float) -> float:
    # over the whole record, a window picked for decaying decays in noise too
    y = np.asarray(y, float)
    if y.size < 16 or not np.isfinite(period_seed) or period_seed <= 0 or dt <= 0:
        return float("nan")
    env = np.abs(hilbert(y))
    k = max(3, int(0.5 * period_seed / dt))
    if env.size <= k:
        return float("nan")
    env = np.convolve(env, np.ones(k) / k, mode="valid")
    return float(np.mean(np.diff(env) < 0)) if env.size >= 4 else float("nan")


def phase_randomise(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # null for a steady tone, the wrong one for a decay
    spectrum = np.fft.rfft(y)
    phase = rng.uniform(0.0, 2 * np.pi, spectrum.size)
    phase[0] = 0.0
    if y.size % 2 == 0:
        phase[-1] = 0.0
    return np.fft.irfft(np.abs(spectrum) * np.exp(1j * phase), n=y.size)


def _block_scatter(tu, yb, yu, dt, period, band_s, n_modes, ambient):
    span = tu[-1] - tu[0]
    k = int(np.clip(span / (BLOCK_PERIODS * period), 1, 8))
    if k < MIN_BLOCKS:
        return None, k
    edges = np.linspace(0, len(yb), k + 1).astype(int)
    vals = {"period": [], "wn": [], "zeta": []}
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        segb, segu, tt = yb[a:b], yu[a:b], tu[a:b]
        if ambient:
            cb = correlation_decay(segb, dt, period, BLOCK_PERIODS / 2.0)
            cu = correlation_decay(segu, dt, period, BLOCK_PERIODS / 2.0)
            if cb is None or cu is None:
                continue
            tt, segb = cb
            segu = cu[1]
        out = _point_fit(tt, segb, segu, band_s, n_modes)
        if isinstance(out, Unavailable):
            continue
        T, wn, z = out[2]
        vals["period"].append(T)
        vals["wn"].append(wn)
        vals["zeta"].append(z)
    m = len(vals["zeta"])
    if m < MIN_BLOCKS:
        return None, m
    # t factor, 2 sigma stays 95% with three or four blocks
    infl = float(student_t.ppf(0.975, m - 1) / 1.959964)
    return {kk: float(infl * np.std(v, ddof=1) / np.sqrt(m)) for kk, v in vals.items()}, m


def fit_free_mode(t, y, band_s: tuple[float, float], metric: str, source: str = "",
                  n_modes: int = 3, n_boot: int = 40, seed: int = 0,
                  min_quality: float = MIN_FIT_QUALITY,
                  excitation: str = "auto") -> ModalFit | Unavailable:
    """excitation is "auto", "ambient" (gust driven) or "transient" (a free decay)."""
    target_rate = max(8.0 / band_s[0], 2.0)
    prep = _prepare(t, y, band_s, target_rate)
    if prep is None:
        return Unavailable(metric, "record too short or too gappy to resample",
                           f"at least ~4 cycles ({4 * band_s[0]:.0f} s or more) of this channel")
    tu, yb, yu, dt = prep
    span = tu[-1] - tu[0]
    if span < 2.0 * band_s[0]:
        return Unavailable(metric, f"segment is {span:.1f} s, under two cycles of this mode",
                           f"at least ~4 cycles ({4 * band_s[0]:.0f} s) of ringing")

    seed_T = _dominant_period(yb, dt, band_s)
    if seed_T is None:
        return Unavailable(metric, "no spectral peak inside the band for this mode",
                           "a flight where the mode is actually excited")

    third = len(yb) // 3
    early = float(np.std(yb[:third])) or 1e-12
    persistence = float(np.std(yb[-third:])) / early
    ambient = (persistence > PERSISTENCE_RATIO if excitation == "auto"
               else excitation == "ambient")

    tf, yf, yfu = tu, yb, yu
    if ambient:
        cd = correlation_decay(yb, dt, seed_T)
        cdu = correlation_decay(yu, dt, seed_T)
        if cd is not None and cdu is not None:
            tf, yf = cd
            yfu = cdu[1]
        else:
            # too short to correlate, take it as a kick and fit from its peak on
            env = np.abs(hilbert(yb))
            k = max(3, int(0.25 * seed_T / dt))
            env = np.convolve(env, np.ones(k) / k, mode="same")
            i_pk = int(np.argmax(env))
            below = np.flatnonzero(env[i_pk:] < 0.1 * env[i_pk])
            i_end = i_pk + int(below[0]) if len(below) else len(yb)
            if i_end - i_pk > 8:
                tu, yb, yu = tu[:i_end], yb[:i_end], yu[:i_end]
            if i_pk == 0 or (tu[-1] - tu[i_pk]) < 2.0 * seed_T:
                return Unavailable(
                    metric,
                    f"mode is still being driven at the end of the record (persistence "
                    f"{persistence:.2f}) and the record is too short to correlate",
                    f"at least ~10 cycles ({10 * seed_T:.0f} s) of level flight, or a "
                    "segment where the mode is kicked once and then left alone")
            tu, yb, yu = tu[i_pk:], yb[i_pk:], yu[i_pk:]
            tf, yf, yfu = tu, yb, yu
            ambient = False
            persistence = float(np.std(yb[-len(yb) // 3:])) / (
                float(np.std(yb[:len(yb) // 3])) or 1e-12)

    out = _point_fit(tf, yf, yfu, band_s, n_modes)
    if isinstance(out, Unavailable):
        return Unavailable(metric, out.reason, out.what_would_fix_it)
    p, resid, (period, wn, zeta), _ = out

    quality = _fit_quality(yf, resid, dt, band_s)
    if quality < min_quality:
        return Unavailable(metric,
                           f"fit explains only {quality * 100:.0f}% of the in-band variance, "
                           "consistent with filtered noise rather than a mode",
                           "a segment where the mode rings clearly above the noise floor")

    decay = decay_fraction(yf, period_seed=seed_T, dt=dt)

    scatter, n_blocks = _block_scatter(tu, yb, yu, dt, period, band_s, n_modes, ambient)
    if scatter is None:
        if ambient:
            need = MIN_BLOCKS * BLOCK_PERIODS * period
            return Unavailable(
                metric,
                f"only {n_blocks} independent block(s) of this mode in {span:.0f} s of "
                f"ambient record, so the spread of the estimate cannot be measured and any "
                "interval would be guesswork",
                f"about {need:.0f} s of level flight with the mode left to run, or one clean "
                "excitation followed by a hands-off decay",
                Tier.PASSIVE)
        rng = np.random.default_rng(seed)
        scatter = _block_bootstrap(tf, yfu, p, resid, period, n_boot, rng)
        sigma_method = "block bootstrap"
    else:
        sigma_method = f"{n_blocks}-block split"

    ld = log_decrement(tf, yf, band_s=band_s)
    cross: dict[str, float] = {"persistence": persistence}
    if isinstance(ld, ModalFit):
        cross.update({
            "period_logdec": ld.period.value,
            "zeta_logdec": ld.zeta.value,
            "wn_logdec": ld.wn.value,
            "d_period_rel": abs(ld.period.value - period) / period,
            "d_zeta_rel": abs(ld.zeta.value - zeta) / max(zeta, 1e-6),
        })

    def merge(val: float, key: str, other: float | None, unit: str) -> Estimate:
        sb = scatter.get(key, float("nan"))
        sb = 0.0 if not np.isfinite(sb) else sb
        sm = abs(other - val) / 2.0 if other is not None and np.isfinite(other) else 0.0
        floor = 0.02 * abs(val)
        return Estimate(val, float(max(np.hypot(sb, sm), floor)), unit, len(tu),
                        f"pencil+NLS, sigma from {sigma_method}")

    covered = zeta <= COVERAGE_VERIFIED_MAX_ZETA
    notes = [f"{'ambient (correlation fit)' if ambient else 'transient (direct decay fit)'}, "
             f"persistence {persistence:.2f}"]
    if not covered:
        notes.append(
            f"fitted zeta {zeta:.3f} is above {COVERAGE_VERIFIED_MAX_ZETA:g}, the highest "
            "planted damping at which the interval was measured to cover: 10 of 10 at 0.70, "
            "and a planted 0.85 was refused rather than answered, so there is no measurement "
            "above it either way. Treat this frequency and damping as indicative, not as a "
            "measurement with an error bar")
    if np.isfinite(decay) and decay < DECAY_NOISE_CONSISTENT:
        notes.append(
            f"envelope is falling over only {decay:.2f} of the record, which is what "
            "stationary noise gives (0.50, 5-95 pct 0.44-0.59); there may be no mode here")
    if not isinstance(ld, ModalFit):
        notes.append(f"log-decrement unavailable ({ld.reason}); sigma from scatter only")

    return ModalFit(
        metric=metric,
        period=merge(period, "period", cross.get("period_logdec"), "s"),
        wn=merge(wn, "wn", cross.get("wn_logdec"), "rad/s"),
        zeta=merge(zeta, "zeta", cross.get("zeta_logdec"), ""),
        source=source,
        n_segments=n_blocks if scatter else 1,
        fit_quality=quality,
        decay_fraction=decay,
        coverage_verified=covered,
        cross_check=cross,
        notes=notes,
    )


def forced_line_near(log: FlightLog, freq_hz: float, band_s: tuple[float, float],
                     tol: float = 0.15, line_ratio: float = 20.0) -> float | None:
    # an autopilot wandering at one frequency fits like a lightly damped mode
    best: float | None = None
    for chan, fieldname in (("AETR", "Elev"), ("AETR", "Thr")):
        ch = _channel(log, chan, fieldname)
        if ch is None:
            continue
        raw_std = float(np.std(np.asarray(ch[1], float)))
        if raw_std <= 0:
            continue
        r = _prepare(ch[0], ch[1], band_s, max(8.0 / band_s[0], 2.0))
        if r is None:
            continue
        tu, yb, _, dt = r
        n = len(yb)
        # a control that never moved still has a spectrum, all filter round-off
        if n < 32 or float(np.std(yb)) < 1e-6 * raw_std:
            continue
        spec = np.abs(np.fft.rfft((yb - yb.mean()) * np.hanning(n))) ** 2
        f = np.fft.rfftfreq(n, dt)
        sel = (f >= 1.0 / band_s[1]) & (f <= 1.0 / band_s[0])
        if sel.sum() < 8:
            continue
        med = float(np.median(spec[sel]))
        if med <= 0:
            continue
        near = sel & (np.abs(f - freq_hz) <= tol * freq_hz)
        if not np.any(near):
            continue
        ratio = float(spec[near].max()) / med
        if ratio >= line_ratio and (best is None or ratio > best):
            best = ratio
    return best


def _channel(log: FlightLog, chan: str, fieldname: str):
    c = log.channels.get(chan)
    if c is None or fieldname not in c.data or len(c) < 8:
        return None
    return np.asarray(c.t, float), np.asarray(c.data[fieldname], float)


def fit_phugoid(log: FlightLog, band_s: tuple[float, float] = PHUGOID_BAND_S,
                n_boot: int = 40, seed: int = 0,
                check_forced: bool = True) -> ModalFit | Unavailable:
    metric = "phugoid"
    candidates = [("CTUN.As", _channel(log, "CTUN", "As")),
                  ("ATT.Pitch", _channel(log, "ATT", "Pitch"))]
    have = [(n, c) for n, c in candidates if c is not None]
    if not have:
        return Unavailable(metric, "neither CTUN.As nor ATT.Pitch present in this log",
                           "enable CTUN and ATT logging (LOG_BITMASK default covers both)",
                           Tier.PASSIVE)

    fits: list[tuple[str, ModalFit]] = []
    fails: list[tuple[str, Unavailable]] = []
    for name, (t, y) in have:
        f = fit_free_mode(t, y, band_s, metric, source=name, n_modes=3,
                          n_boot=n_boot, seed=seed)
        (fits if isinstance(f, ModalFit) else fails).append((name, f))

    if not fits:
        primary = fails[0][1]
        return Unavailable(metric, primary.reason, primary.what_would_fix_it, Tier.PASSIVE)

    fits.sort(key=lambda kv: (kv[0] != "CTUN.As", -kv[1].fit_quality))
    name, best = fits[0][0], fits[0][1]

    if len(fits) > 1:
        other = fits[1][1]
        gap_T = abs(other.period.value - best.period.value)
        gap_z = abs(other.zeta.value - best.zeta.value)
        best.cross_check[f"period_{fits[1][0]}"] = other.period.value
        best.cross_check[f"zeta_{fits[1][0]}"] = other.zeta.value
        if gap_T / best.period.value > 0.3:
            best.notes.append(
                f"{fits[1][0]} disagrees on period by {100 * gap_T / best.period.value:.0f}%")
        best.period = Estimate(best.period.value, float(np.hypot(best.period.sigma, gap_T / 2)),
                               "s", best.period.n, best.period.method)
        best.zeta = Estimate(best.zeta.value, float(np.hypot(best.zeta.sigma, gap_z / 2)),
                             "", best.zeta.n, best.zeta.method)
        best.wn = Estimate(best.wn.value,
                           float(np.hypot(best.wn.sigma, abs(other.wn.value - best.wn.value) / 2)),
                           "rad/s", best.wn.n, best.wn.method)
        best.cross_check["channels_agreeing"] = float(len(fits))

    best.source = name
    for n, f in fails:
        best.notes.append(f"{n}: {f.reason}")

    if check_forced:
        ratio = forced_line_near(log, 1.0 / best.period.value, band_s)
        if ratio is not None:
            return Unavailable(
                metric,
                f"a discrete control line stands {ratio:.0f}x above the local control "
                f"spectrum within 15% of the fitted {best.period.value:.1f} s oscillation, so "
                "this is forced response and not the free phugoid",
                "identify the phugoid from a segment with the controls steady - trim, hands "
                "off, let the speed oscillation run for 3-4 cycles",
                Tier.PASSIVE)
    return best


@dataclass(frozen=True)
class RingSegment:
    t0: float
    t1: float
    stick_rms: float
    ring_rms: float

    @property
    def duration_s(self) -> float:
        return self.t1 - self.t0

    def __repr__(self) -> str:
        return f"RingSegment({self.t0:.1f}-{self.t1:.1f}s, ring={self.ring_rms:.3g})"


def quiet_ringing_segments(log: FlightLog, band_s: tuple[float, float] = DUTCH_ROLL_BAND_S,
                           min_duration_s: float = 6.0,
                           stick_quiet_frac: float = 0.15) -> list[RingSegment]:
    r_ch = _channel(log, "IMU", "GyrZ")
    if r_ch is None:
        return []
    ail = _channel(log, "AETR", "Ail")
    rud = _channel(log, "AETR", "Rudd")
    rr = resample_uniform(*r_ch)
    if rr is None:
        return []
    tu, rz, dt = rr

    band = _bandpass(rz, dt, 1.0 / band_s[1], 1.0 / band_s[0])
    win = max(4, int(0.5 * band_s[1] / dt))
    ring = np.sqrt(np.convolve(band ** 2, np.ones(win) / win, mode="same"))

    quiet = np.ones_like(tu, dtype=bool)
    stick_level = np.zeros_like(tu)
    for ch in (ail, rud):
        if ch is None:
            continue
        rs = resample_uniform(ch[0], ch[1], rate_hz=1.0 / dt)
        if rs is None:
            continue
        s = np.interp(tu, rs[0], rs[1])
        d = np.abs(s - np.median(s))
        span = float(np.percentile(d, 95))
        if span <= 0:
            continue
        act = np.sqrt(np.convolve(d ** 2, np.ones(win) / win, mode="same"))
        quiet &= act < stick_quiet_frac * span
        stick_level = np.maximum(stick_level, act)

    floor = float(np.percentile(ring, 40))
    active = quiet & (ring > 2.0 * max(floor, 1e-12))

    segs: list[RingSegment] = []
    edges = np.flatnonzero(np.diff(active.astype(int)))
    bounds = np.concatenate(([0], edges + 1, [len(active)]))
    for a, b in zip(bounds[:-1], bounds[1:], strict=False):
        if not active[a] or (tu[b - 1] - tu[a]) < min_duration_s:
            continue
        segs.append(RingSegment(float(tu[a]), float(tu[b - 1]),
                                float(np.mean(stick_level[a:b])),
                                float(np.mean(ring[a:b]))))
    segs.sort(key=lambda s: -s.ring_rms * s.duration_s)
    return segs


def fit_dutch_roll(log: FlightLog, band_s: tuple[float, float] = DUTCH_ROLL_BAND_S,
                   n_boot: int = 40, seed: int = 0) -> ModalFit | Unavailable:
    metric = "dutch_roll"
    fix = ("fly one rudder doublet at cruise and leave the sticks alone for about 20 s "
           "afterwards, or find a gusty leg with the sticks centred. 8-10 s does not work and "
           "this text used to ask for it: `quiet_ringing_segments` smooths stick activity over "
           "a 4 s window before deciding the sticks are still, then needs 6 s of continuous "
           "ringing on top of that, so a 14 s hold yields ~5 s of usable window and nothing "
           "survives")
    if _channel(log, "IMU", "GyrZ") is None:
        return Unavailable(metric, "IMU.GyrZ (yaw rate) not present in this log",
                           "enable IMU logging", Tier.PASSIVE)

    segs = quiet_ringing_segments(log, band_s=band_s)
    if not segs:
        return Unavailable(metric,
                           "no segment found with quiet sticks and a ringing yaw rate",
                           fix, Tier.PASSIVE)

    reasons: list[str] = []
    for seg in segs[:5]:
        fits: list[ModalFit] = []
        for chan, fieldname in (("IMU", "GyrZ"), ("IMU", "GyrX")):
            ch = _channel(log, chan, fieldname)
            if ch is None:
                continue
            t, y = ch
            m = (t >= seg.t0) & (t <= seg.t1)
            if m.sum() < 16:
                continue
            f = fit_free_mode(t[m], y[m], band_s, metric, source=f"{chan}.{fieldname}",
                              n_modes=3, n_boot=n_boot, seed=seed)
            if isinstance(f, ModalFit):
                fits.append(f)
            else:
                reasons.append(f"{fieldname}: {f.reason}")
        if len(fits) < 2:
            continue
        Tp, Tq = fits[0].period.value, fits[1].period.value
        if abs(Tp - Tq) / max(Tp, Tq) > DR_CHANNEL_AGREEMENT:
            reasons.append(f"p and r disagree on period ({Tp:.2f}s vs {Tq:.2f}s)")
            continue
        best = max(fits, key=lambda f: f.fit_quality)
        gap_T, gap_z = abs(Tp - Tq), abs(fits[0].zeta.value - fits[1].zeta.value)
        best.period = Estimate(best.period.value, float(np.hypot(best.period.sigma, gap_T / 2)),
                               "s", best.period.n, best.period.method)
        best.zeta = Estimate(best.zeta.value, float(np.hypot(best.zeta.sigma, gap_z / 2)),
                             "", best.zeta.n, best.zeta.method)
        best.n_segments = 1
        best.notes.append(f"segment {seg.t0:.1f}-{seg.t1:.1f}s, p/r cross-checked")
        return best

    why = "; ".join(dict.fromkeys(reasons)) or "no segment survived the fit-quality gate"
    return Unavailable(metric, f"{len(segs)} candidate segment(s) but none held a mode: {why}",
                       fix, Tier.PASSIVE)
