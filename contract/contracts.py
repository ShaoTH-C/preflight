# mirrored in contract.ts, change both and bump SCHEMA_VERSION

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Literal

SCHEMA_VERSION = 3

# order matters, the verdict is the max
STATUS_ORDER = ("OK", "MARGINAL", "UNVALIDATED", "INVALID")

BodyKind = Literal["circle", "square", "naca", "polygon", "ellipse", "rect"]
Status = Literal["OK", "MARGINAL", "UNVALIDATED", "INVALID"]


@dataclass
class Domain:
    lx: float  # in units of body scale d
    ly: float
    nx: int
    ny: int

    @property
    def h(self) -> float:
        return self.lx / self.nx

    def __post_init__(self):
        if abs(self.lx / self.nx - self.ly / self.ny) > 1e-9 * self.lx / self.nx:
            raise ValueError("cells must be square: lx/nx != ly/ny")


@dataclass
class Body:
    kind: BodyKind
    x: float
    y: float
    d: float = 1.0  # diameter, side or chord
    angle_deg: float = 0.0  # positive is nose up
    naca: str | None = None
    points: list[list[float]] | None = None  # closed polygon, unit scale, centered
    # None picks the chord for naca, the projected height for the rest
    ref: Literal["frontal", "chord"] | None = None
    # cross-stream extent over d, only ellipse and rect read it
    aspect: float = 1.0

    def ref_kind(self) -> str:
        return self.ref or ("chord" if self.kind == "naca" else "frontal")


@dataclass
class Flow:
    re: float
    u_inf: float = 1.0
    inlet: Literal["uniform", "parabolic"] = "uniform"
    walls: Literal["slip", "noslip"] = "slip"


@dataclass
class Time:
    t_end: float
    t_stats_start: float
    dt: float | None = None  # None -> pick from cfl_target
    cfl_target: float = 0.4


@dataclass
class Numerics:
    convection: Literal["central", "upwind", "blend"] = "blend"
    blend: float = 0.1
    ib: Literal["brinkman", "none"] = "brinkman"
    eta: float = 1e-4  # brinkman permeability
    penalty_iters: int = 4
    poisson_tol: float = 1e-9
    poisson_max_iter: int = 2000
    # a symmetric case never sheds without this push
    trigger_t: float = 2.0
    trigger_amp: float = 0.1


@dataclass
class Disk:
    """Actuator disc. ct is the 2D value, from_momentum_ct converts the momentum-theory one"""

    x: float
    y: float
    span: float
    angle_deg: float = 0.0  # 0 pushes along +x
    ct: float = 0.0
    thickness: float = 0.1

    @staticmethod
    def momentum_to_2d(ct_m: float) -> float:
        """ct_m / (1 - a_m), Madsen, Wind Energy Science 8:1853 (2023)"""
        if not 0.0 <= ct_m < 1.0:
            raise ValueError(f"momentum theory needs 0 <= ct < 1, got {ct_m}")
        a_m = (1.0 - math.sqrt(1.0 - ct_m)) / 2.0
        return ct_m / (1.0 - a_m)

    @classmethod
    def from_momentum_ct(cls, ct_m: float, **kw) -> "Disk":
        return cls(ct=cls.momentum_to_2d(ct_m), **kw)

    def force_density(self, u_inf: float) -> float:
        return 0.5 * u_inf**2 * self.ct / self.thickness


@dataclass
class CaseSpec:
    name: str
    domain: Domain
    flow: Flow
    time: Time
    kind: Literal["external", "cavity"] = "external"
    view: Literal["side", "top"] = "side"
    body: Body | None = None
    extra: list[Body] | None = None
    disks: list[Disk] | None = None
    numerics: Numerics = field(default_factory=Numerics)
    version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.kind == "external" and self.body is None and not self.disks:
            raise ValueError("external case needs a body or a disc")
        # [] and None are the same case and have to hash the same
        if not self.extra:
            self.extra = None
        if not self.disks:
            self.disks = None

    @property
    def bodies(self) -> list[Body]:
        return ([self.body] if self.body else []) + list(self.extra or [])

    @property
    def l_ref(self) -> float:
        if self.kind == "cavity":
            return self.domain.lx
        return self.body.d if self.body else self.disks[0].span

    @property
    def nu(self) -> float:
        return self.flow.u_inf * self.l_ref / self.flow.re

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> CaseSpec:
        if d.get("version", SCHEMA_VERSION) != SCHEMA_VERSION:
            raise ValueError(f"spec version {d.get('version')} != {SCHEMA_VERSION}")
        body = d.get("body")
        extra = d.get("extra")
        return CaseSpec(
            name=d["name"],
            kind=d.get("kind", "external"),
            view=d.get("view", "side"),
            domain=Domain(**d["domain"]),
            body=Body(**body) if body else None,
            extra=[Body(**b) for b in extra] if extra else None,
            disks=[Disk(**k) for k in d["disks"]] if d.get("disks") else None,
            flow=Flow(**d["flow"]),
            time=Time(**d["time"]),
            numerics=Numerics(**d.get("numerics", {})),
        )

    @staticmethod
    def load(path) -> CaseSpec:
        with open(path, encoding="utf-8") as f:
            return CaseSpec.from_dict(json.load(f))

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass
class Check:
    id: str
    status: Status
    measured: float | None
    threshold: str
    note: str
    ref: str = ""


@dataclass
class Validity:
    verdict: Status
    checks: list[Check]

    @staticmethod
    def of(checks: list[Check]) -> Validity:
        worst = max((c.status for c in checks), key=STATUS_ORDER.index, default="OK")
        return Validity(verdict=worst, checks=checks)


@dataclass
class BodyScalars:
    cd_mean: float | None = None
    cd_rms: float | None = None
    cl_mean: float | None = None
    cl_rms: float | None = None
    cl_max: float | None = None
    ref: str = "frontal"
    h_ref: float = 1.0


@dataclass
class Scalars:
    cd_mean: float | None = None
    cd_rms: float | None = None
    cd_max: float | None = None
    cl_mean: float | None = None
    cl_rms: float | None = None
    cl_max: float | None = None
    st: float | None = None
    recirc_len: float | None = None
    sep_angle_deg: float | None = None
    # same order as CaseSpec.bodies, None for a single body
    per_body: list[BodyScalars] | None = None


@dataclass
class Series:
    t: list[float] = field(default_factory=list)
    cd: list[float] = field(default_factory=list)
    cl: list[float] = field(default_factory=list)
    div_max: list[float] = field(default_factory=list)
    cd_body: list[list[float]] | None = None
    cl_body: list[list[float]] | None = None


@dataclass
class SolverInfo:
    name: str
    version: str
    backend: str


@dataclass
class Result:
    spec_hash: str
    solver: SolverInfo
    scalars: Scalars
    series: Series
    validity: Validity
    perf: dict[str, float] = field(default_factory=dict)
    version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def dump(self, path, spec: CaseSpec | None = None) -> None:
        """Pass the spec too, the hash alone cannot rebuild the case"""
        out = self.to_dict()
        if spec is not None:
            if spec.hash() != self.spec_hash:
                raise ValueError("spec does not match the result's spec_hash")
            out["spec"] = spec.to_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


COMPARE_TOL = {
    "cd_mean": 0.02,  # relative
    "st": 0.03,
    "cl_rms": 0.05,
}
