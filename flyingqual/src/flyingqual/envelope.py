from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .adapters.jsbsim_adapter import LinearizationResult, linearize
from .lti import Mode, pair_eigenvalues


@dataclass
class EnvelopePoint:
    altitude_ft: float
    kcas: float
    ok: bool
    reason: str = ""
    result: LinearizationResult | None = None
    short_period: Mode | None = None
    phugoid: Mode | None = None

    @property
    def trustworthy(self) -> bool:
        return bool(self.ok and self.result is not None and self.result.trustworthy)


@dataclass
class EnvelopeSweep:
    model: str
    altitudes_ft: np.ndarray
    speeds_kcas: np.ndarray
    points: list[EnvelopePoint] = field(default_factory=list)

    @property
    def n_ok(self) -> int:
        return sum(p.ok for p in self.points)

    @property
    def n_trustworthy(self) -> int:
        return sum(p.trustworthy for p in self.points)

    def grid(self, extract, fill=np.nan) -> np.ndarray:
        out = np.full((len(self.altitudes_ft), len(self.speeds_kcas)), fill, dtype=float)
        ia = {a: i for i, a in enumerate(self.altitudes_ft)}
        iv = {v: j for j, v in enumerate(self.speeds_kcas)}
        for p in self.points:
            if not p.trustworthy:
                continue
            try:
                val = extract(p)
            except Exception:
                continue
            if val is not None and np.isfinite(val):
                out[ia[p.altitude_ft], iv[p.kcas]] = val
        return out

    def summary(self) -> str:
        n = len(self.points)
        return (f"{self.model}: {n} points, {self.n_ok} linearized, "
                f"{self.n_trustworthy} trustworthy, "
                f"{n - self.n_trustworthy} unusable")


def _classify_modes(sys) -> tuple[Mode | None, Mode | None]:
    osc = [m for m in pair_eigenvalues(sys.eig()) if m.is_oscillatory]
    if not osc:
        return None, None
    osc.sort(key=lambda m: -m.wn_rad_s)
    return osc[0], (osc[-1] if len(osc) > 1 else None)


def sweep(model: str, altitudes_ft, speeds_kcas, gamma_deg: float = 0.0,
          verbose: bool = False) -> EnvelopeSweep:
    alts = np.asarray(altitudes_ft, float)
    spds = np.asarray(speeds_kcas, float)
    out = EnvelopeSweep(model, alts, spds)
    for a in alts:
        for v in spds:
            try:
                r = linearize(model, float(a), float(v), gamma_deg=gamma_deg)
            except Exception as exc:
                out.points.append(EnvelopePoint(float(a), float(v), False,
                                                f"{type(exc).__name__}: {exc}"))
                continue
            sp, ph = _classify_modes(r.sys)
            out.points.append(EnvelopePoint(float(a), float(v), True, "", r, sp, ph))
        if verbose:
            done = sum(p.altitude_ft == a for p in out.points)
            print(f"  {a:7.0f} ft: {done} points")
    return out


def default_grid(model: str, n_alt: int = 12, n_speed: int = 14):
    presets = {
        "B747": (np.linspace(5000, 40000, n_alt), np.linspace(220, 380, n_speed)),
        "f16": (np.linspace(5000, 40000, n_alt), np.linspace(200, 500, n_speed)),
        "A320": (np.linspace(5000, 39000, n_alt), np.linspace(200, 350, n_speed)),
    }
    return presets.get(model, (np.linspace(5000, 30000, n_alt),
                               np.linspace(150, 350, n_speed)))
