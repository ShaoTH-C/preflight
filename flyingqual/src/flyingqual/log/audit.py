from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import coherence, welch

from .contract import (
    COHERENCE_GATE,
    PHUGOID_ONLY_BELOW_HZ,
    RATE_FLOOR_HZ,
    RIGID_BODY_BAND_HZ,
    SHORT_PERIOD_FIX,
    SHORT_PERIOD_NEEDS_EXCITATION,
    ChannelQuality,
    LogVerdict,
    Tier,
)

# synthetic doublets give 0.898, autopilot cruise 0.0004
IN_BAND_POWER_GATE = 0.05


@dataclass
class AxisAudit:
    axis: str
    f_hz: np.ndarray
    input_psd: np.ndarray
    coherence: np.ndarray
    in_band_power_fraction: float
    median_in_band_coherence: float
    band_hz: tuple[float, float] = RIGID_BODY_BAND_HZ

    @property
    def excited(self) -> bool:
        return (self.in_band_power_fraction >= IN_BAND_POWER_GATE
                and self.median_in_band_coherence >= COHERENCE_GATE)

    def __repr__(self) -> str:
        return (f"AxisAudit({self.axis}: in-band power "
                f"{100*self.in_band_power_fraction:.1f}%, coherence "
                f"{self.median_in_band_coherence:.2f}, "
                f"{'EXCITED' if self.excited else 'not excited'})")


@dataclass
class ExcitationAudit:
    axes: dict[str, AxisAudit] = field(default_factory=dict)
    verdict: LogVerdict | None = None

    def summary(self) -> str:
        lines = [repr(a) for a in self.axes.values()]
        if self.verdict:
            lines.append(self.verdict.summary())
        return "\n".join(lines)


def _achieved(t: np.ndarray) -> tuple[float, float, float]:
    if len(t) < 2:
        return 0.0, float("inf"), 1.0
    dt = np.diff(t)
    med = float(np.median(dt))
    rate = 1.0 / med if med > 0 else 0.0
    worst = float(dt.max())
    dropped = float(np.mean(dt > 2.5 * med))
    return rate, worst, dropped


def channel_quality(log) -> dict[str, ChannelQuality]:
    out = {}
    for name, ch in log.channels.items():
        rate, worst, drop = _achieved(ch.t)
        out[name] = ChannelQuality(name, len(ch), rate, ch.nominal_rate_hz, worst, drop)
    return out


def audit_axis(u: np.ndarray, y: np.ndarray, fs: float, axis: str,
               band=RIGID_BODY_BAND_HZ) -> AxisAudit:
    n = len(u)
    nper = int(min(max(256, n // 8), n))
    f, pu = welch(u - np.mean(u), fs=fs, nperseg=nper)
    fc, cxy = coherence(u - np.mean(u), y - np.mean(y), fs=fs, nperseg=nper)

    inband = (f >= band[0]) & (f <= band[1])
    total = f > 0.01
    frac = float(pu[inband].sum() / pu[total].sum()) if pu[total].sum() > 0 else 0.0

    cin = (fc >= band[0]) & (fc <= band[1])
    med = float(np.median(cxy[cin])) if cin.any() else 0.0
    return AxisAudit(axis, f, pu, np.interp(f, fc, cxy), frac, med, band)


def audit(log, resampled=None) -> ExcitationAudit:
    quality = channel_quality(log)
    verdict = LogVerdict(tier=Tier.PASSIVE, channels=quality)

    for name, floor in RATE_FLOOR_HZ.items():
        q = quality.get(name)
        if q is None:
            verdict.notes.append(f"{name} absent from this log")
        elif q.achieved_rate_hz < floor:
            verdict.notes.append(
                f"{name} achieved {q.achieved_rate_hz:.1f} Hz, below the {floor:g} Hz floor"
            )

    att = quality.get("ATT")
    if att and att.achieved_rate_hz < PHUGOID_ONLY_BELOW_HZ:
        verdict.notes.append(
            f"ATT at {att.achieved_rate_hz:.1f} Hz is below {PHUGOID_ONLY_BELOW_HZ:g} Hz; "
            "only the phugoid survives at this rate"
        )

    out = ExcitationAudit(verdict=verdict)
    if "AETR" not in log.channels or "IMU" not in log.channels:
        verdict.refuse("zeta_sp", "no command or rate channel in this log",
                       "log AETR (LOG_BITMASK bit 13, on by default) and IMU",
                       Tier.DOUBLET)
        return out

    ae, imu = log.channels["AETR"], log.channels["IMU"]
    fs = min(_achieved(ae.t)[0], _achieved(imu.t)[0])
    if fs == 0.0:
        verdict.refuse("zeta_sp", "AETR or IMU has too few distinct timestamps to have a rate",
                       "check the log is complete, or raise LOG_BITMASK", Tier.DOUBLET)
        return out
    grid = np.arange(ae.t[0], min(ae.t[-1], imu.t[-1]), 1.0 / fs)

    pairs = [("elevator", "Elev", "GyrY"), ("aileron", "Ail", "GyrX"),
             ("rudder", "Rudd", "GyrZ")]
    for axis, ucol, ycol in pairs:
        if ucol not in ae.data or ycol not in imu.data:
            continue
        u = np.interp(grid, ae.t, ae.data[ucol])
        y = np.interp(grid, imu.t, imu.data[ycol])
        if np.std(u) < 1e-9 or np.std(y) < 1e-9:
            continue
        out.axes[axis] = audit_axis(u, y, fs, axis)

    elev = out.axes.get("elevator")
    if elev is None or not elev.excited:
        detail = SHORT_PERIOD_NEEDS_EXCITATION
        if elev is not None:
            detail += (f" (in-band power {100*elev.in_band_power_fraction:.2f}%, "
                       f"coherence {elev.median_in_band_coherence:.2f})")
        for metric in ("zeta_sp", "wn_sp", "CAP", "dropback", "bandwidth"):
            verdict.refuse(metric, detail, SHORT_PERIOD_FIX, Tier.DOUBLET)
    else:
        verdict.tier = Tier.DOUBLET

    return out
