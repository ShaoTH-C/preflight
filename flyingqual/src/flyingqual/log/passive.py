from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .contract import MIN_SEGMENTS_FOR_SIGMA, Tier, Unavailable
from .freefit import Estimate, resample_uniform
from .resample import PWM_RANGE, STUCK_CHANNEL_TRAVEL, stick_units
from .synth import FlightLog

THROTTLE_RANGE = {"pwm_us": PWM_RANGE, "normalised": (0.0, 1.0), "centideg": (0.0, 100.0)}

# share of the log's top airspeed. parked, three ArduPilot SITL logs hold the
# elevator on its stop 41-47% of the time, against 0.4% in the air
AIRBORNE_SHARE = 0.4

SATURATION_MARGIN = 0.02

TRIM_MAX_Q_DEG_S = 2.0
TRIM_MAX_ROLL_DEG = 8.0
TRIM_MAX_ACCEL_MS2 = 0.35

TRIM_BLOCK_S = 2.0

TURN_STEP_FRACTION = 0.35

# a first-order fit reads 9.5-28% low, more with a lightly damped Dutch roll
ROLL_MODEL_ERROR = 0.15

GRAVITY_MS2 = 9.80665

# |AccZ| in level flight, about 1 for a log in g and 9.8 in m/s2
ACCEL_G_BAND = (0.4, 2.5)
ACCEL_MS2_BAND = (4.0, 3.0 * GRAVITY_MS2)


@dataclass
class TrimCurve:
    slope: Estimate
    intercept: Estimate
    scatter: float
    airspeed_range: tuple[float, float]
    n_points: int
    r_squared: float
    units: str
    notes: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return True

    def elevator_at(self, airspeed_ms: float) -> Estimate:
        v = airspeed_ms - self._v0
        val = self.intercept.value + self.slope.value * v
        sig = float(np.hypot(self.intercept.sigma, self.slope.sigma * v))
        return Estimate(val, sig, self.units, self.n_points, "trim curve")

    _v0: float = 0.0

    def __repr__(self) -> str:
        return (f"TrimCurve(d(elev)/dV = {self.slope!r}, scatter={self.scatter:.4g}, "
                f"V {self.airspeed_range[0]:.1f}-{self.airspeed_range[1]:.1f} m/s, "
                f"R2={self.r_squared:.2f}, n={self.n_points})")


@dataclass
class SaturationStats:
    per_surface: dict[str, Estimate]
    limits: dict[str, tuple[float, float]]
    units: str
    n_samples: dict[str, int]
    notes: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.per_surface)

    def worst(self) -> tuple[str, Estimate] | None:
        if not self.per_surface:
            return None
        return max(self.per_surface.items(), key=lambda kv: kv[1].value)

    def __repr__(self) -> str:
        body = ", ".join(f"{k}={v.value * 100:.1f}%" for k, v in self.per_surface.items())
        return f"SaturationStats({body}; units={self.units})"


@dataclass
class TrackingError:
    axis: str
    rms: Estimate
    bias: Estimate
    bins: dict[str, Estimate]
    bin_by: str
    n_samples: int
    notes: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return (f"TrackingError({self.axis}: rms={self.rms!r}, bias={self.bias!r}, "
                f"{len(self.bins)} bins by {self.bin_by})")


@dataclass(frozen=True)
class TurnEntry:
    t0: float
    t1: float
    step: float
    peak_rate_deg_s: float

    @property
    def duration_s(self) -> float:
        return self.t1 - self.t0

    def __repr__(self) -> str:
        return (f"TurnEntry({self.t0:.1f}-{self.t1:.1f}s, step={self.step:.3g}, "
                f"p_peak={self.peak_rate_deg_s:.1f} deg/s)")


def _channel(log: FlightLog, chan: str, fieldname: str):
    c = log.channels.get(chan)
    if c is None or fieldname not in c.data or len(c) < 8:
        return None
    return np.asarray(c.t, float), np.asarray(c.data[fieldname], float)


def _surface_units(log: FlightLog) -> tuple[str, tuple[float, float]] | None:
    # one scale for all surfaces, a surface stuck on its stop has none of its own
    data = log.channels["AETR"].data
    cols = [np.asarray(data[n], float) for n in ("Ail", "Elev", "Rudd") if n in data]
    return stick_units(np.concatenate(cols)) if cols else None


def _airborne(log: FlightLog, t: np.ndarray) -> np.ndarray:
    v = _channel(log, "CTUN", "As")
    if v is None or not np.any(np.isfinite(v[1])):
        return np.ones(len(t), dtype=bool)
    slow = AIRBORNE_SHARE * float(np.nanpercentile(v[1], 98))
    return ~(np.interp(t, *v) < slow)


def _accel_scale(log: FlightLog) -> tuple[float, str] | None:
    ch = _channel(log, "IMU", "AccZ")
    if ch is None:
        return None
    z = ch[1][np.isfinite(ch[1])]
    if len(z) < 10:
        return None
    mag = float(np.median(np.abs(z)))
    if ACCEL_MS2_BAND[0] <= mag <= ACCEL_MS2_BAND[1]:
        return GRAVITY_MS2, "m/s2"
    if ACCEL_G_BAND[0] <= mag <= ACCEL_G_BAND[1]:
        return 1.0, "g"
    return None


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _block_average(t: np.ndarray, cols: dict[str, np.ndarray], block_s: float):
    if len(t) < 2:
        return None
    idx = ((t - t[0]) / block_s).astype(int)
    keys = np.unique(idx)
    if len(keys) < 3:
        return None
    out = {k: np.empty(len(keys)) for k in cols}
    for j, key in enumerate(keys):
        m = idx == key
        for k, v in cols.items():
            out[k][j] = float(np.mean(v[m]))
    return out


def _on_grid(log: FlightLog, grid: np.ndarray, chan: str, fieldname: str):
    ch = _channel(log, chan, fieldname)
    if ch is None:
        return None
    return np.interp(grid, ch[0], ch[1], left=np.nan, right=np.nan)


def _common_grid(log: FlightLog, rate_hz: float = 5.0) -> np.ndarray | None:
    spans = [(c.t[0], c.t[-1]) for c in log.channels.values() if len(c) > 2]
    if not spans:
        return None
    t0 = max(s[0] for s in spans)
    t1 = min(s[1] for s in spans)
    if t1 - t0 < 5.0:
        return None
    return np.arange(t0, t1, 1.0 / rate_hz)


def trim_vs_airspeed(log: FlightLog, min_span_ms: float = 3.0,
                     rate_hz: float = 5.0) -> TrimCurve | Unavailable:
    metric = "trim_vs_airspeed"
    fix = ("fly two or three steady legs at different speeds - slow, cruise, fast - holding "
           "each for 10-15 s, so the elevator has a real speed range to regress against")

    grid = _common_grid(log, rate_hz)
    if grid is None:
        return Unavailable(metric, "channels do not overlap for long enough to compare",
                           fix, Tier.PASSIVE)
    v = _on_grid(log, grid, "CTUN", "As")
    e = _on_grid(log, grid, "AETR", "Elev")
    if v is None or e is None:
        return Unavailable(metric, "need CTUN.As (airspeed) and AETR.Elev, one is missing",
                           "enable CTUN and AETR logging", Tier.PASSIVE)
    units = _surface_units(log)
    unit_name = units[0] if units else "unknown"

    q = _on_grid(log, grid, "IMU", "GyrY")
    roll = _on_grid(log, grid, "ATT", "Roll")
    ok = np.isfinite(v) & np.isfinite(e) & _airborne(log, grid)
    if q is not None:
        ok &= np.isfinite(q) & (np.abs(np.degrees(q)) < TRIM_MAX_Q_DEG_S)
    if roll is not None:
        ok &= np.isfinite(roll) & (np.abs(roll) < TRIM_MAX_ROLL_DEG)
    dv = np.gradient(np.where(np.isfinite(v), v, 0.0), 1.0 / rate_hz)
    ok &= np.abs(dv) < TRIM_MAX_ACCEL_MS2

    if ok.sum() < 20:
        return Unavailable(metric,
                           f"only {int(ok.sum())} quasi-steady samples "
                           "(pitch rate, bank and acceleration all small enough)",
                           fix, Tier.PASSIVE)
    tq, vq, eq = grid[ok], v[ok], e[ok]
    span = float(vq.max() - vq.min())
    if span < min_span_ms:
        return Unavailable(metric,
                           f"airspeed only varied {span:.2f} m/s over the steady points, "
                           "which cannot separate a trim slope from a constant offset",
                           fix, Tier.PASSIVE)

    blocks = _block_average(tq, {"v": vq, "e": eq}, TRIM_BLOCK_S)
    if blocks is None or len(blocks["v"]) < 5:
        return Unavailable(metric, "fewer than 5 independent trim blocks after averaging",
                           fix, Tier.PASSIVE)
    vb, eb = blocks["v"], blocks["e"]
    if float(np.std(eb)) <= 0:
        return Unavailable(metric,
                           "the elevator never moved over the steady points, so a zero slope "
                           "here would be a property of the log, not of the aircraft",
                           fix, Tier.PASSIVE)
    v0 = float(np.mean(vb))
    A = np.vstack([vb - v0, np.ones_like(vb)]).T
    coef, *_ = np.linalg.lstsq(A, eb, rcond=None)
    resid = eb - A @ coef
    dof = len(vb) - 2
    if dof < 1:
        return Unavailable(metric, "not enough blocks to estimate a slope and its error",
                           fix, Tier.PASSIVE)
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    ss_tot = float(np.sum((eb - eb.mean()) ** 2))
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0

    notes = []
    if units is None:
        notes.append("could not identify elevator units; slope is in raw log units per m/s")
    if r2 < 0.3:
        notes.append(f"R2 is only {r2:.2f}: the trim relation is weak over this speed range")

    return TrimCurve(
        slope=Estimate(float(coef[0]), float(np.sqrt(max(cov[0, 0], 0.0))),
                       f"{unit_name}/(m/s)", len(vb), "OLS on time-averaged blocks"),
        intercept=Estimate(float(coef[1]), float(np.sqrt(max(cov[1, 1], 0.0))),
                           unit_name, len(vb), "OLS on time-averaged blocks"),
        scatter=float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0,
        airspeed_range=(float(vq.min()), float(vq.max())),
        n_points=len(vb),
        r_squared=r2,
        units=unit_name,
        notes=notes,
        _v0=v0,
    )


def saturation_stats(log: FlightLog,
                     margin: float = SATURATION_MARGIN) -> SaturationStats | Unavailable:
    metric = "saturation"
    ch = log.channels.get("AETR")
    if ch is None:
        return Unavailable(metric, "no AETR channel, so no surface commands to check",
                           "enable AETR logging", Tier.PASSIVE)

    surfaces = [n for n in ("Ail", "Elev", "Rudd", "Thr") if n in ch.data]
    shared = _surface_units(log)
    if shared is None:
        return Unavailable(
            metric,
            "the AETR surface columns have no recognisable scale: they are not +-4500, PWM "
            "microseconds or -1..1, or nothing on them ever moved",
            "check the log's control channels are being written and that at least one "
            "surface moved during the flight", Tier.PASSIVE)

    per: dict[str, Estimate] = {}
    lims: dict[str, tuple[float, float]] = {}
    counts: dict[str, int] = {}
    notes: list[str] = []
    unit_name = shared[0]
    air = _airborne(log, np.asarray(ch.t, float))
    if not air.all():
        notes.append(f"{100 * np.mean(~air):.0f}% of the log is on the ground and left out")
    for name in surfaces:
        vals = np.asarray(ch.data[name], float)[air]
        vals = vals[np.isfinite(vals)]
        if len(vals) < 10:
            notes.append(f"{name}: fewer than 10 finite samples, skipped")
            continue
        lo, hi = THROTTLE_RANGE[unit_name] if name == "Thr" else shared[1]
        if name == "Thr" and np.max(vals) > 1.5 * hi:
            notes.append("Thr: not on the same scale as the surfaces, skipped")
            continue
        if float(np.max(vals) - np.min(vals)) < STUCK_CHANNEL_TRAVEL * max(1.0, abs(hi)):
            notes.append(f"{name}: never moved ({vals[0]:.4g} throughout), unused or stuck")
        band = (hi - lo) * margin
        k = int(np.count_nonzero((vals <= lo + band) | (vals >= hi - band)))
        n = len(vals)
        a, b = _wilson(k, n)
        per[name] = Estimate(k / n, (b - a) / 3.92, "fraction", n, "Wilson 95%")
        lims[name] = (lo, hi)
        counts[name] = n

    if not per:
        return Unavailable(metric, "no surface channel had enough finite samples",
                           "check the log's control channels are being written", Tier.PASSIVE)
    return SaturationStats(per, lims, unit_name, counts, notes)


def tracking_error(log: FlightLog, axis: str = "pitch",
                   rate_hz: float = 5.0, n_bins: int = 4) -> TrackingError | Unavailable:
    metric = f"tracking_error_{axis}"
    if axis not in ("pitch", "roll"):
        raise ValueError(f"axis must be 'pitch' or 'roll', got {axis!r}")
    fix = ("enable the autopilot demand fields (CTUN.NavPitch / NavRoll or ATT.DesPitch / "
           "DesRoll) and fly a leg under autopilot control")

    grid = _common_grid(log, rate_hz)
    if grid is None:
        return Unavailable(metric, "channels do not overlap for long enough", fix, Tier.PASSIVE)

    actual_field = "Pitch" if axis == "pitch" else "Roll"
    demand_sources = ([("CTUN", "NavPitch"), ("ATT", "DesPitch")] if axis == "pitch"
                      else [("CTUN", "NavRoll"), ("ATT", "DesRoll")])
    actual = _on_grid(log, grid, "ATT", actual_field)
    if actual is None:
        return Unavailable(metric, f"ATT.{actual_field} not present", "enable ATT logging",
                           Tier.PASSIVE)

    demand = None
    used = ""
    for chan, f in demand_sources:
        d = _on_grid(log, grid, chan, f)
        if d is None:
            continue
        dv = d[np.isfinite(d)]
        if len(dv) > 8 and float(np.std(dv)) > 0.1:
            demand, used = d, f"{chan}.{f}"
            break
    if demand is None:
        return Unavailable(metric,
                           "no autopilot demand channel varied during this log, so there is "
                           "no commanded attitude to compare against",
                           fix, Tier.PASSIVE)

    ok = np.isfinite(actual) & np.isfinite(demand) & _airborne(log, grid)
    if ok.sum() < 20:
        return Unavailable(metric, f"only {int(ok.sum())} overlapping samples", fix,
                           Tier.PASSIVE)
    err = demand[ok] - actual[ok]

    bin_by = "airspeed" if axis == "pitch" else "bank"
    binner = (_on_grid(log, grid, "CTUN", "As") if axis == "pitch"
              else _on_grid(log, grid, "ATT", "Roll"))
    bins: dict[str, Estimate] = {}
    notes: list[str] = []
    if binner is None or not np.any(np.isfinite(binner[ok])):
        notes.append(f"no {bin_by} channel to bin by; reporting the pooled RMS only")
        bin_by = "none"
    else:
        b = binner[ok]
        if axis == "roll":
            b = np.abs(b)
        edges = np.nanpercentile(b, np.linspace(0, 100, n_bins + 1))
        edges = np.unique(edges)
        for lo, hi in zip(edges[:-1], edges[1:], strict=False):
            m = (b >= lo) & (b <= hi) & np.isfinite(b)
            if m.sum() < 10:
                continue
            e = err[m]
            r = float(np.sqrt(np.mean(e ** 2)))
            bins[f"{lo:.1f}-{hi:.1f}"] = Estimate(r, r / np.sqrt(2 * m.sum()), "deg",
                                                  int(m.sum()), "RMS")

    n = int(ok.sum())
    rms = float(np.sqrt(np.mean(err ** 2)))
    return TrackingError(
        axis=axis,
        rms=Estimate(rms, rms / np.sqrt(2 * n), "deg", n, f"RMS vs {used}"),
        bias=Estimate(float(np.mean(err)), float(np.std(err, ddof=1) / np.sqrt(n)), "deg", n,
                      f"mean vs {used}"),
        bins=bins,
        bin_by=bin_by,
        n_samples=n,
        notes=notes,
    )


def turn_coordination(log: FlightLog, min_bank_deg: float = 12.0,
                      rate_hz: float = 10.0) -> Estimate | Unavailable:
    metric = "turn_coordination"
    fix = ("enable IMU accelerometer logging (IMU.AccY) and fly a few banked turns of 15 deg "
           "or more")
    ay_ch = _channel(log, "IMU", "AccY")
    if ay_ch is None:
        return Unavailable(metric,
                           "IMU.AccY (lateral acceleration) is not present in this log, so "
                           "sideslip cannot be estimated at all",
                           fix, Tier.PASSIVE)
    grid = _common_grid(log, rate_hz)
    if grid is None:
        return Unavailable(metric, "channels do not overlap for long enough", fix, Tier.PASSIVE)
    roll = _on_grid(log, grid, "ATT", "Roll")
    if roll is None:
        return Unavailable(metric, "ATT.Roll not present, cannot tell when the aircraft turned",
                           "enable ATT logging", Tier.PASSIVE)
    ay = np.interp(grid, ay_ch[0], ay_ch[1], left=np.nan, right=np.nan)

    turning = np.isfinite(ay) & np.isfinite(roll) & (np.abs(roll) >= min_bank_deg)
    if turning.sum() < 20:
        return Unavailable(metric,
                           f"only {int(turning.sum())} samples above {min_bank_deg:.0f} deg "
                           "of bank, which is not enough banked flight to judge coordination",
                           fix, Tier.PASSIVE)
    scale = _accel_scale(log)
    if scale is None:
        return Unavailable(
            metric,
            "IMU.AccY is present but nothing in the log establishes its units: a lateral "
            "reading of 1.2 is a mild 0.12 g slip in m/s^2 and a violent 1.2 g one if the "
            "log is g-scaled, and AccY cannot tell you which it is",
            "enable IMU.AccZ (ArduPilot writes it by default) - gravity on the vertical axis "
            "is what fixes the scale", Tier.PASSIVE)
    a = ay[turning] / scale[0]
    n = int(turning.sum())
    rms = float(np.sqrt(np.mean(a ** 2)))
    return Estimate(rms, float(np.std(np.abs(a), ddof=1) / np.sqrt(n)), "g lateral", n,
                    f"RMS |AccY| over {n} banked samples, scale from AccZ ({scale[1]})")


def detect_turn_entries(log: FlightLog, rate_hz: float = 25.0,
                        min_gap_s: float = 3.0,
                        settle_s: float = 4.0) -> list[TurnEntry]:
    ail = _channel(log, "AETR", "Ail")
    p_ch = _channel(log, "IMU", "GyrX")
    if ail is None or p_ch is None:
        return []
    r = resample_uniform(ail[0], ail[1], rate_hz=rate_hz)
    if r is None:
        return []
    tu, a, dt = r
    p = np.degrees(np.interp(tu, p_ch[0], p_ch[1]))

    a0 = a - np.median(a)
    activity = float(np.percentile(np.abs(a0), 98))
    if activity <= 0:
        return []
    thresh = TURN_STEP_FRACTION * activity

    w = max(1, int(0.3 / dt))
    step = np.convolve(a0, np.ones(w) / w, mode="same")
    d = np.zeros_like(step)
    d[w:] = step[w:] - step[:-w]

    entries: list[TurnEntry] = []
    last_end = -np.inf
    for i in np.flatnonzero(np.abs(d) > thresh):
        t0 = tu[i] - 0.3
        if t0 < last_end + min_gap_s:
            continue
        t1 = t0 + settle_s
        if t1 > tu[-1]:
            break
        m = (tu >= t0) & (tu <= t1)
        if m.sum() < 8:
            continue
        # d trips halfway up the ramp, so measure the step again
        pre = a0[(tu >= t0 - 1.2) & (tu <= t0)]
        post = a0[(tu >= t0 + 1.0) & (tu <= t1)]
        if not len(pre) or not len(post):
            continue
        step = float(np.median(post) - np.median(pre))
        entries.append(TurnEntry(float(t0), float(t1), step, float(np.max(np.abs(p[m])))))
        last_end = t1
    return entries


def fit_spiral(log: FlightLog) -> Unavailable:
    return Unavailable(
        "T2_s",
        "no spiral estimator exists in this package: a time to double needs a hands-off "
        "stretch longer than the divergence, over which a trim offset and a wind gradient "
        "are not separable from a spiral by anything shipped here",
        "linearize a model instead - `flyingqual model --axis lat` classifies the spiral "
        "against Table VIII",
        Tier.PASSIVE)


@dataclass
class RollMode:
    tau: Estimate
    gain: Estimate
    n_segments: int
    per_segment_tau: list[float] = field(default_factory=list)
    coverage_verified: bool = False
    notes: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"RollMode(tau={self.tau!r}, n={self.n_segments})"


def fit_roll_mode(log: FlightLog,
                  min_segments: int = MIN_SEGMENTS_FOR_SIGMA) -> RollMode | Unavailable:
    metric = "roll_mode_tau"
    fix = ("fly at least five distinct turn entries - roll in briskly, hold the bank, roll "
           "out - which any normal circuit already contains")
    entries = detect_turn_entries(log)
    if not entries:
        return Unavailable(metric,
                           "no aileron steps found, so the roll mode was never excited",
                           fix, Tier.PASSIVE)
    p_ch = _channel(log, "IMU", "GyrX")
    if p_ch is None:
        return Unavailable(metric, "IMU.GyrX (roll rate) not present", "enable IMU logging",
                           Tier.PASSIVE)

    taus: list[float] = []
    gains: list[float] = []
    for e in entries:
        m = (p_ch[0] >= e.t0) & (p_ch[0] <= e.t1)
        if m.sum() < 12:
            continue
        t = p_ch[0][m] - e.t0
        p = np.degrees(p_ch[1][m])

        # ts is fitted too, a flat lead-in would end up in tau
        def resid(par, t=t, p=p):
            pss, tau, p0, ts = par
            te = np.maximum(t - ts, 0.0)
            return p - (p0 + (pss - p0) * (1.0 - np.exp(-te / max(tau, 1e-3))))

        p_end = float(np.mean(p[-max(3, len(p) // 5):]))
        t_max = 0.5 * float(t[-1])
        try:
            out = least_squares(resid, [p_end, 0.3, float(p[0]), min(0.3, t_max * 0.5)],
                                bounds=([-500.0, 0.02, -500.0, 0.0],
                                        [500.0, 5.0, 500.0, max(t_max, 1e-3)]),
                                max_nfev=4000)
        except Exception:
            continue
        pss, tau, p0, _ = out.x
        r = resid(out.x)
        denom = float(np.var(p)) or 1.0
        if 1.0 - float(np.var(r)) / denom < 0.5 or abs(pss - p0) < 1.0:
            continue
        taus.append(float(tau))
        if e.step:
            gains.append(float((pss - p0) / e.step))

    if len(taus) < min_segments:
        return Unavailable(metric,
                           f"only {len(taus)} of {len(entries)} turn entries produced a usable "
                           f"first-order fit, need {min_segments} for a spread that means "
                           "anything",
                           fix, Tier.PASSIVE)
    n = len(taus)
    tau_m = float(np.mean(taus))
    tau_s = float(max(np.std(taus, ddof=1) / np.sqrt(n), ROLL_MODEL_ERROR * tau_m))
    g_m = float(np.mean(gains)) if gains else float("nan")
    g_s = float(np.std(gains, ddof=1) / np.sqrt(len(gains))) if len(gains) > 1 else 0.0

    notes = [
        "a first-order fit to a coupled lateral response returns tau LOW by a measured "
        "13.7-26.5%, worst when the Dutch roll is lightly damped, so treat this as a lower "
        "bound on the roll time constant rather than as a measurement with an error bar"
    ]
    if float(np.std(taus, ddof=1)) > 0.5 * tau_m:
        notes.append("across-entry spread exceeds half the mean; entries were not consistent")
    return RollMode(
        tau=Estimate(tau_m, tau_s, "s", n, f"{n}-segment scatter"),
        gain=Estimate(g_m, g_s, "deg/s per unit aileron", len(gains), "across-entry mean"),
        n_segments=n,
        per_segment_tau=taus,
        coverage_verified=False,
        notes=notes,
    )
