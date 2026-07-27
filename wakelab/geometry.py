from __future__ import annotations

import numpy as np

from contract.contracts import Body


def _rotate(dx, dy, angle_deg: float):
    # world to body frame, a positive angle pitches the nose up
    if angle_deg == 0.0:
        return dx, dy
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return c * dx - s * dy, s * dx + c * dy


def naca4(code: str, n: int = 200) -> np.ndarray:
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"not a 4-digit NACA code: {code!r}")
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0

    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))

    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)
    yt[-1] = 0.0  # close the trailing edge

    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p, 2 * m / p**2 * (p - x),
                       2 * m / (1 - p) ** 2 * (p - x))

    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)

    return np.concatenate([
        np.stack([xu[::-1], yu[::-1]], axis=1),
        np.stack([xl[1:], yl[1:]], axis=1),
    ])


def _polygon_sdf(px, py, poly):
    # polygon distance by Inigo Quilez, https://iquilezles.org/articles/distfunctions2d/
    vx, vy = poly[:, 0], poly[:, 1]
    d2 = (px - vx[0]) ** 2 + (py - vy[0]) ** 2
    sign = np.ones_like(px)

    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        ex, ey = vx[j] - vx[i], vy[j] - vy[i]
        wx, wy = px - vx[i], py - vy[i]
        ee = ex * ex + ey * ey
        t = np.clip((wx * ex + wy * ey) / ee, 0.0, 1.0) if ee > 0 else 0.0
        bx, by = wx - ex * t, wy - ey * t
        d2 = np.minimum(d2, bx * bx + by * by)

        c1 = py >= vy[i]
        c2 = py < vy[j]
        c3 = ex * wy > ey * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        sign = np.where(flip, -sign, sign)

    return sign * np.sqrt(d2)


def contour(body: Body) -> np.ndarray | None:
    if body.kind == "naca":
        return naca4(body.naca or "0012") - np.array([0.5, 0.0])
    if body.kind == "polygon":
        if not body.points:
            raise ValueError("polygon body needs points")
        return np.asarray(body.points, dtype=float)
    return None


def sdf(body: Body, X, Y):
    # world units, negative inside
    dx, dy = _rotate(X - body.x, Y - body.y, body.angle_deg)
    dx, dy = dx / body.d, dy / body.d

    if body.kind == "circle":
        phi = np.hypot(dx, dy) - 0.5
    elif body.kind == "square":
        qx, qy = np.abs(dx) - 0.5, np.abs(dy) - 0.5
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        phi = outside + inside
    else:
        poly = contour(body)
        phi = _polygon_sdf(dx.ravel(), dy.ravel(), poly).reshape(dx.shape)

    return phi * body.d


def volume_fraction(body: Body, x: np.ndarray, y: np.ndarray, h: float) -> np.ndarray:
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.clip(0.5 - sdf(body, X, Y) / h, 0.0, 1.0)


def nominal_area(body: Body) -> float:
    if body.kind == "circle":
        return float(np.pi * (body.d / 2) ** 2)
    if body.kind == "square":
        return float(body.d**2)
    poly = contour(body)
    x, y = poly[:, 0], poly[:, 1]
    shoelace = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return float(shoelace * body.d**2)


def frontal_height(body: Body) -> float:
    if body.kind == "circle":
        return body.d
    if body.kind == "square":
        a = np.deg2rad(body.angle_deg)
        return body.d * (abs(np.cos(a)) + abs(np.sin(a)))
    poly = contour(body)
    _, wy = _rotate(poly[:, 0], poly[:, 1], -body.angle_deg)
    return float(wy.max() - wy.min()) * body.d
