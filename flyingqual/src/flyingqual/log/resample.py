from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contract import (
    MAX_BRIDGED_GAP_S,
    PHUGOID_ONLY_BELOW_HZ,
    RATE_FLOOR_HZ,
    RIGID_BODY_BAND_HZ,
    ChannelQuality,
    Unavailable,
)
from .synth import Channel, FlightLog

M_TO_FT = 1.0 / 0.3048

SIGNAL_MAP: dict[str, tuple[str, str, str]] = {
    "q_rad_s": ("IMU", "GyrY", "none"),
    "p_rad_s": ("IMU", "GyrX", "none"),
    "r_rad_s": ("IMU", "GyrZ", "none"),
    "theta_rad": ("ATT", "Pitch", "deg_to_rad"),
    "phi_rad": ("ATT", "Roll", "deg_to_rad"),
    "elevator": ("AETR", "Elev", "stick"),
    "aileron": ("AETR", "Ail", "stick"),
    "rudder": ("AETR", "Rudd", "stick"),
    "throttle": ("AETR", "Thr", "none"),
    "airspeed_fps": ("CTUN", "As", "m_to_ft"),
}

REQUIRED_CHANNELS = ("ATT", "IMU", "AETR")

# ArduPlane's AETR runs to +-4500
STICK_FULL_SCALE = 4500.0
STICK_NORMALISED_MAX = 10.0
NORMALISED_LIMIT = 1.0
PWM_RANGE = (1000.0, 2000.0)
STUCK_CHANNEL_TRAVEL = 1e-6


def stick_units(values: np.ndarray) -> tuple[str, tuple[float, float]] | None:
    # a stuck channel looks like either scale
    finite = values[np.isfinite(values)]
    if len(finite) < 2:
        return None
    lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi - lo < STUCK_CHANNEL_TRAVEL * max(1.0, abs(hi)):
        return None
    if lo >= 700.0 and hi <= 2300.0 and hi > 100.0:
        return "pwm_us", PWM_RANGE
    peak = max(abs(lo), abs(hi))
    if peak <= 1.5:
        return "normalised", (-NORMALISED_LIMIT, NORMALISED_LIMIT)
    # PWM is never negative or above 2300
    if 100.0 < peak <= 1.02 * STICK_FULL_SCALE and (lo < 0.0 or hi > 2300.0):
        return "centideg", (-STICK_FULL_SCALE, STICK_FULL_SCALE)
    return None


def _convert(x: np.ndarray, how: str) -> tuple[np.ndarray, str]:
    if how == "deg_to_rad":
        return np.radians(x), ""
    if how == "m_to_ft":
        return x * M_TO_FT, ""
    if how == "stick":
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > STICK_NORMALISED_MAX:
            units = stick_units(x)
            return x / STICK_FULL_SCALE, "" if units and units[0] == "centideg" else (
                f"stick column peaks at {peak:.0f}, read as centi-degrees and divided by "
                f"{STICK_FULL_SCALE:.0f}; check this if the log is not from ArduPlane"
            )
        return x, ""
    return x, ""


def measure_channel(ch: Channel) -> ChannelQuality:
    t = np.asarray(ch.t, float)
    if t.size < 2:
        return ChannelQuality(ch.name, int(t.size), 0.0, ch.nominal_rate_hz, float("inf"), 1.0)

    dt = np.diff(t)
    med = float(np.median(dt))
    span = float(t[-1] - t[0])
    big = dt[dt > 1.5 * med]
    lost = float(np.sum(big - med)) if big.size else 0.0
    return ChannelQuality(
        name=ch.name,
        n_samples=int(t.size),
        achieved_rate_hz=1.0 / med if med > 0 else float("inf"),
        nominal_rate_hz=ch.nominal_rate_hz,
        worst_gap_s=float(np.max(dt)),
        dropout_fraction=lost / span if span > 0 else 1.0,
    )


TONAL_PROMINENCE = 10.0


def aliasing_risk(ch: Channel, field_name: str, target_hz: float) -> float:
    # tones only, white noise folds down to the same white noise
    x = np.asarray(ch.data[field_name], float)
    if x.size < 64:
        return 0.0
    x = x - x.mean()
    fs = measure_channel(ch).achieved_rate_hz
    if not np.isfinite(fs) or fs <= target_hz:
        return 0.0
    p = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    f = np.fft.rfftfreq(x.size, 1.0 / fs)
    hi = p[f > target_hz / 2.0]
    total = float(p.sum())
    if hi.size < 8 or total <= 0:
        return 0.0
    med = float(np.median(hi))
    tonal = float(hi[hi > TONAL_PROMINENCE * med].sum()) if med > 0 else float(hi.sum())
    return tonal / total


@dataclass
class ResampledLog:
    t: np.ndarray
    rate_hz: float
    signals: dict[str, np.ndarray] = field(default_factory=dict)
    bridged: dict[str, np.ndarray] = field(default_factory=dict)
    quality: dict[str, ChannelQuality] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    refusals: list[Unavailable] = field(default_factory=list)
    source: str = ""
    truth: dict | None = None

    @property
    def dt(self) -> float:
        return 1.0 / self.rate_hz

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.t.size else 0.0

    @property
    def valid(self) -> np.ndarray:
        if not self.bridged:
            return np.ones(self.t.size, bool)
        return ~np.any(np.vstack(list(self.bridged.values())), axis=0)

    @property
    def trustworthy(self) -> bool:
        return (not self.refusals
                and all(q.ok for n, q in self.quality.items() if n in REQUIRED_CHANNELS)
                and float(np.mean(~self.valid)) < 0.05)

    def has(self, *names: str) -> bool:
        return all(n in self.signals for n in names)

    def slice(self, t0: float, t1: float) -> ResampledLog:
        m = (self.t >= t0) & (self.t < t1)
        return ResampledLog(
            t=self.t[m], rate_hz=self.rate_hz,
            signals={k: v[m] for k, v in self.signals.items()},
            bridged={k: v[m] for k, v in self.bridged.items()},
            quality=self.quality, notes=self.notes, refusals=self.refusals,
            source=self.source, truth=self.truth,
        )

    def __repr__(self) -> str:
        return (f"ResampledLog({self.rate_hz:.3g} Hz, {self.duration_s:.0f}s, "
                f"{len(self.signals)} signals, "
                f"{100*float(np.mean(~self.valid)):.1f}% bridged, "
                f"{'ok' if self.trustworthy else 'SUSPECT'})")


def default_rate(quality: dict[str, ChannelQuality],
                 channels: tuple[str, ...] = REQUIRED_CHANNELS) -> float:
    have = [quality[c].achieved_rate_hz for c in channels if c in quality]
    if not have:
        have = [q.achieved_rate_hz for q in quality.values()]
    return float(min(have)) if have else 0.0


def _interp(t_new: np.ndarray, t_old: np.ndarray, x: np.ndarray,
            max_gap_s: float) -> tuple[np.ndarray, np.ndarray]:
    # linear has no phase shift, holding the last sample delays by dt/2
    y = np.interp(t_new, t_old, x)
    j = np.clip(np.searchsorted(t_old, t_new, side="right"), 1, t_old.size - 1)
    gap = t_old[j] - t_old[j - 1]
    return y, gap > max_gap_s


def resample(log: FlightLog, rate_hz: float | None = None,
             max_gap_s: float = MAX_BRIDGED_GAP_S,
             channels: tuple[str, ...] = REQUIRED_CHANNELS) -> ResampledLog:
    quality = {name: measure_channel(ch) for name, ch in log.channels.items()}
    notes: list[str] = []
    refusals: list[Unavailable] = []

    missing = [c for c in channels if c not in log.channels]
    if missing:
        refusals.append(Unavailable(
            "resample",
            f"log has no {', '.join(missing)} message",
            "record with these messages enabled (LOG_BITMASK) and re-fly",
        ))

    for name, q in quality.items():
        floor = RATE_FLOOR_HZ.get(name)
        if floor and q.achieved_rate_hz < floor:
            notes.append(f"{name} achieved {q.achieved_rate_hz:.1f} Hz against a "
                         f"{floor:.0f} Hz floor (nominal {q.nominal_rate_hz:.0f} Hz)")
        if q.dropout_fraction > 0.02:
            notes.append(f"{name} lost {100*q.dropout_fraction:.1f}% of the record to "
                         f"dropouts, worst gap {1000*q.worst_gap_s:.0f} ms")

    present = [c for c in channels if c in log.channels] or list(log.channels)
    if not present:
        return ResampledLog(np.zeros(0), 0.0, quality=quality, notes=notes,
                            refusals=refusals, source=log.source, truth=log.truth)

    rate = float(rate_hz) if rate_hz else default_rate(quality, tuple(present))
    if not np.isfinite(rate) or rate <= 0:
        refusals.append(Unavailable("resample", "could not measure a usable rate",
                                    "check the log's timestamps"))
        return ResampledLog(np.zeros(0), 0.0, quality=quality, notes=notes,
                            refusals=refusals, source=log.source, truth=log.truth)

    if rate < 2.5 * RIGID_BODY_BAND_HZ[1]:
        notes.append(f"grid is {rate:.1f} Hz, under 2.5x the {RIGID_BODY_BAND_HZ[1]:.0f} Hz "
                     "top of the rigid-body band; short-period phase is marginal here")
    if rate < PHUGOID_ONLY_BELOW_HZ:
        notes.append(f"grid is {rate:.1f} Hz, below the {PHUGOID_ONLY_BELOW_HZ:.0f} Hz "
                     "rigid-body threshold; treat anything faster than the phugoid as suspect")

    t0 = max(float(log.channels[c].t[0]) for c in present)
    t1 = min(float(log.channels[c].t[-1]) for c in present)
    if t1 <= t0:
        refusals.append(Unavailable("resample", "channels do not overlap in time",
                                    "check for a clock reset mid-log"))
        return ResampledLog(np.zeros(0), rate, quality=quality, notes=notes,
                            refusals=refusals, source=log.source, truth=log.truth)

    grid = np.arange(t0, t1, 1.0 / rate)
    signals: dict[str, np.ndarray] = {}
    bridged: dict[str, np.ndarray] = {}
    for sig, (cname, fname, how) in SIGNAL_MAP.items():
        ch = log.channels.get(cname)
        if ch is None or fname not in ch.data or len(ch) < 2:
            continue
        raw, why = _convert(np.asarray(ch.data[fname], float), how)
        if why and why not in notes:
            notes.append(why)
        y, bad = _interp(grid, np.asarray(ch.t, float), raw, max_gap_s)
        signals[sig] = y
        bridged[sig] = bad

    for cname in present:
        risk = 0.0
        for sig, (c, f, _) in SIGNAL_MAP.items():
            if c == cname and sig in signals:
                risk = max(risk, aliasing_risk(log.channels[c], f, rate))
        if risk > 0.02:
            notes.append(f"{cname} carries {100*risk:.1f}% of its power in discrete tones "
                         f"above the {rate:.0f} Hz grid's Nyquist; decimation folds those "
                         "down onto the rigid-body band, look for vibration")

    rl = ResampledLog(grid, rate, signals, bridged, quality, notes, refusals,
                      log.source, log.truth)
    frac = float(np.mean(~rl.valid))
    if frac > 0:
        notes.append(f"{100*frac:.2f}% of grid samples were bridged across gaps wider than "
                     f"{1000*max_gap_s:.0f} ms and are excluded from fits")
    return rl


@dataclass(frozen=True)
class TimeOffset:
    """Positive offset_s means b is stamped late, correct with t_b -= offset_s."""

    a: str
    b: str
    offset_s: float
    correlation: float
    search_limit_s: float
    grid_hz: float
    trustworthy: bool
    note: str = ""

    def __repr__(self) -> str:
        return (f"TimeOffset({self.a}->{self.b}: {1000*self.offset_s:+.1f} ms, "
                f"r={self.correlation:.3f}"
                f"{'' if self.trustworthy else ', SUSPECT'})")


def _savgol_derivative(t: np.ndarray, x: np.ndarray, window_s: float) -> np.ndarray:
    # symmetric, a causal filter would fake the offset being measured
    from scipy.signal import savgol_filter

    dt = float(np.median(np.diff(t)))
    w = int(round(window_s / dt))
    w = max(5, w + 1 - w % 2)
    w = min(w, x.size - 1 if x.size % 2 == 0 else x.size)
    if w < 5:
        return np.gradient(x, dt)
    return savgol_filter(x, w, 2, deriv=1, delta=dt)


def cross_correlation_lag(t: np.ndarray, xa: np.ndarray, xb: np.ndarray,
                          max_lag_s: float = 0.4) -> tuple[float, float]:
    # the lag that maximises corr(xa(t), xb(t + tau))
    from scipy.optimize import minimize_scalar

    dt = float(np.median(np.diff(t)))
    a = xa - xa.mean()
    b = xb - xb.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0, 0.0

    def score(tau: float) -> float:
        bs = np.interp(t + tau, t, xb)
        m = (t + tau >= t[0]) & (t + tau <= t[-1])
        if m.sum() < 16:
            return 0.0
        u = a[m] - a[m].mean()
        v = bs[m] - bs[m].mean()
        d = np.linalg.norm(u) * np.linalg.norm(v)
        return float(u @ v / d) if d > 1e-12 else 0.0

    lags = np.arange(-max_lag_s, max_lag_s + dt / 2, dt)
    vals = np.array([score(l) for l in lags])
    k = int(np.argmax(vals))
    lo, hi = lags[max(k - 1, 0)], lags[min(k + 1, lags.size - 1)]
    if hi <= lo:
        return float(lags[k]), float(vals[k])
    r = minimize_scalar(lambda tau: -score(tau), bounds=(lo, hi), method="bounded",
                        options={"xatol": dt / 500})
    return (float(r.x), float(-r.fun)) if -r.fun >= vals[k] else (float(lags[k]), float(vals[k]))


# q is theta_dot at zero bank. Elevator to q is the aircraft's own lag, never trusted
_OFFSET_PAIRS = {
    ("ATT", "IMU"): ("theta_rad", "q_rad_s", True),
    ("IMU", "ATT"): ("q_rad_s", "theta_rad", True),
    ("AETR", "IMU"): ("elevator", "q_rad_s", False),
    ("AETR", "ATT"): ("elevator", "theta_rad", False),
}


def estimate_time_offset(log: FlightLog, a: str = "ATT", b: str = "IMU",
                         max_lag_s: float = 0.4, rate_hz: float | None = None,
                         smooth_window_s: float = 0.2) -> TimeOffset:
    for name in (a, b):
        if name not in log.channels:
            return TimeOffset(a, b, float("nan"), 0.0, max_lag_s, 0.0, False,
                              f"log has no {name} message")

    key = (a, b)
    if key not in _OFFSET_PAIRS:
        return TimeOffset(a, b, float("nan"), 0.0, max_lag_s, 0.0, False,
                          f"no physical relation defined between {a} and {b}")
    sa, sb, kinematic = _OFFSET_PAIRS[key]

    fine = rate_hz or 4.0 * max(measure_channel(log.channels[c]).achieved_rate_hz
                                for c in (a, b))
    rl = resample(log, rate_hz=fine, channels=(a, b))
    if not rl.has(sa, sb) or rl.t.size < 64:
        return TimeOffset(a, b, float("nan"), 0.0, max_lag_s, fine, False,
                          "not enough overlapping data to time against")

    xa, xb = rl.signals[sa], rl.signals[sb]
    if sa == "theta_rad":
        xa = _savgol_derivative(rl.t, xa, smooth_window_s)
    if sb == "theta_rad":
        xb = _savgol_derivative(rl.t, xb, smooth_window_s)

    tau, corr = cross_correlation_lag(rl.t, xa, xb, max_lag_s)
    note = ""
    ok = kinematic and corr > 0.5
    if not kinematic:
        note = (f"{a}->{b} lag is dominated by the aircraft's own phase response, not by "
                "clock error; use ATT->IMU for timing")
    elif corr <= 0.5:
        note = (f"correlation only {corr:.2f}; the aircraft was too quiet in pitch for this "
                "to time anything. Needs a manoeuvre.")
    native = min(rl.quality[c].achieved_rate_hz for c in (a, b))
    if ok and abs(tau) > 0.25 / native:
        note = (f"residual bias of {1000*tau:+.0f} ms AFTER using each channel's own "
                f"timestamps, over a quarter of a {1000/native:.0f} ms sample; one of the "
                "two clocks is wrong and every phase-sensitive number is shifted by it")
    return TimeOffset(a, b, tau, corr, max_lag_s, fine, ok, note)
