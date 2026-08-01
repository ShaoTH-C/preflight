from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Tier(Enum):
    PASSIVE = 0

    DOUBLET = 1

    SWEEP = 2


RATE_FLOOR_HZ = {
    "ATT": 10.0,
    "IMU": 25.0,
    "AETR": 25.0,
    "CTUN": 5.0,
}

PHUGOID_ONLY_BELOW_HZ = 25.0

# short period is 0.5-1.3 Hz on a 1-3 kg model
RIGID_BODY_BAND_HZ = (0.3, 5.0)

COHERENCE_GATE = 0.6

MIN_SEGMENTS_FOR_SIGMA = 5

MAX_BRIDGED_GAP_S = 0.12


@dataclass(frozen=True)
class Unavailable:
    metric: str
    reason: str
    what_would_fix_it: str
    tier_required: Tier | None = None

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        fix = f" -> {self.what_would_fix_it}" if self.what_would_fix_it else ""
        return f"Unavailable({self.metric}: {self.reason}{fix})"


@dataclass
class ChannelQuality:
    name: str
    n_samples: int
    achieved_rate_hz: float
    nominal_rate_hz: float
    worst_gap_s: float
    dropout_fraction: float

    @property
    def ok(self) -> bool:
        floor = RATE_FLOOR_HZ.get(self.name, 0.0)
        return self.achieved_rate_hz >= floor and self.dropout_fraction < 0.2

    def __repr__(self) -> str:
        return (f"ChannelQuality({self.name}: {self.achieved_rate_hz:.1f} Hz achieved, "
                f"{self.n_samples} samples, worst gap {self.worst_gap_s*1000:.0f} ms, "
                f"{'ok' if self.ok else 'BELOW FLOOR'})")


@dataclass
class LogVerdict:
    tier: Tier
    channels: dict[str, ChannelQuality] = field(default_factory=dict)
    refusals: list[Unavailable] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def refuse(self, metric: str, reason: str, fix: str, tier: Tier | None = None) -> Unavailable:
        u = Unavailable(metric, reason, fix, tier)
        self.refusals.append(u)
        return u

    def refused(self, metric: str) -> Unavailable | None:
        return next((u for u in self.refusals if u.metric == metric), None)

    def summary(self) -> str:
        lines = [f"tier: {self.tier.name}"]
        for c in self.channels.values():
            lines.append(f"  {c!r}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        for u in self.refusals:
            lines.append(f"  {u!r}")
        return "\n".join(lines)


SHORT_PERIOD_NEEDS_EXCITATION = (
    "the elevator has essentially no power in the 0.3-5 Hz band, so this flight contains no "
    "information about the short period"
)
SHORT_PERIOD_FIX = (
    "fly 6-8 elevator doublets in calm air: sharp up, sharp down, centre, then HOLD 4-5 s "
    "and let it ring. About 90 seconds total, no parameter changes needed."
)
