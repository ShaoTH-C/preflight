# same colour maps and ranges as web/src/solver/render.wgsl

from __future__ import annotations

import numpy as np

FIELDS = ("vorticity", "speed", "pressure")

BODY = np.array([51.0, 51.0, 51.0])

_DIVERGING = np.array([
    [26.0, 71.0, 148.0],
    [106.0, 158.0, 220.0],
    [247.0, 247.0, 249.0],
    [226.0, 128.0, 88.0],
    [152.0, 26.0, 22.0],
])
_DIVERGING_STOPS = np.array([-1.0, -0.45, 0.0, 0.45, 1.0])

_SEQUENTIAL = np.array([
    [250.0, 250.0, 252.0],
    [152.0, 194.0, 232.0],
    [46.0, 104.0, 178.0],
    [16.0, 28.0, 66.0],
])
_SEQUENTIAL_STOPS = np.array([0.0, 0.3, 0.62, 1.0])


def corner_curl(u: np.ndarray, v: np.ndarray, h: float) -> np.ndarray:
    nx = v.shape[0]
    ny = u.shape[1]
    c = np.full((nx + 1, ny + 1), np.nan)
    if nx > 1 and ny > 1:
        c[1:nx, 1:ny] = (
            (v[1:nx, 1:ny] - v[0:nx - 1, 1:ny]) / h
            - (u[1:nx, 1:ny] - u[1:nx, 0:ny - 1]) / h
        )
    return c


def vorticity(u: np.ndarray, v: np.ndarray, h: float) -> np.ndarray:
    c = corner_curl(u, v, h)
    nx, ny = c.shape[0] - 1, c.shape[1] - 1
    corners = np.stack([
        c[0:nx, 0:ny], c[1:nx + 1, 0:ny], c[0:nx, 1:ny + 1], c[1:nx + 1, 1:ny + 1],
    ])
    ok = np.isfinite(corners)
    n = ok.sum(axis=0)
    total = np.where(ok, corners, 0.0).sum(axis=0)
    return np.divide(total, n, out=np.zeros_like(total), where=n > 0)


def speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    uc = 0.5 * (u[:-1, :] + u[1:, :])
    vc = 0.5 * (v[:, :-1] + v[:, 1:])
    return np.hypot(uc, vc)


def sample(solver, field: str) -> np.ndarray:
    if field == "pressure":
        return solver.p
    if field == "speed":
        return speed(solver.u, solver.v)
    if field == "vorticity":
        return vorticity(solver.u, solver.v, solver.h)
    raise ValueError(f"unknown field {field!r}; expected one of {FIELDS}")


def is_diverging(field: str) -> bool:
    return field != "speed"


class Range:
    EASE = 0.15

    def __init__(self):
        self.value = 0.0

    def update(self, field: np.ndarray, solid: np.ndarray | None) -> float:
        fluid = field if solid is None else field[solid <= 0.5]
        raw = float(np.abs(fluid).max()) if fluid.size else 0.0
        self.value = raw if self.value <= 0.0 else self.value + self.EASE * (raw - self.value)
        self.value = max(self.value, 1e-9)
        return self.value

    def reset(self):
        self.value = 0.0


def _ramp(t: np.ndarray, stops: np.ndarray, colours: np.ndarray) -> np.ndarray:
    out = np.empty(t.shape + (3,))
    for k in range(3):
        out[..., k] = np.interp(t, stops, colours[:, k])
    return out


def colourise(field: np.ndarray, rng: float, diverging: bool) -> np.ndarray:
    if diverging:
        return _ramp(np.clip(field / rng, -1.0, 1.0), _DIVERGING_STOPS, _DIVERGING)
    return _ramp(np.clip(field / rng, 0.0, 1.0), _SEQUENTIAL_STOPS, _SEQUENTIAL)


def image(solver, field: str, rng: Range) -> tuple[np.ndarray, float]:
    f = sample(solver, field)
    solid = getattr(solver, "chi_c", None)
    span = rng.update(f, solid)
    rgb = colourise(f, span, is_diverging(field))
    if solid is not None:
        a = np.clip(solid, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - a) + BODY * a
    return np.ascontiguousarray(rgb.transpose(1, 0, 2)[::-1].astype(np.uint8)), span
