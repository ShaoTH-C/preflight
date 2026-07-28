from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np

from contract.contracts import Body


def _rotate(dx, dy, angle_deg: float):
    # world to body frame, a positive angle pitches the nose up
    if angle_deg == 0.0:
        return dx, dy
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return c * dx - s * dy, s * dx + c * dy


def _stations(n: int) -> np.ndarray:
    beta = np.linspace(0.0, np.pi, n)
    return 0.5 * (1.0 - np.cos(beta))


def _thickness(x: np.ndarray, t: float) -> np.ndarray:
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)
    yt[-1] = 0.0  # close the trailing edge
    return yt


def _surfaces(x, yt, yc, dyc) -> np.ndarray:
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.concatenate([
        np.stack([xu[::-1], yu[::-1]], axis=1),
        np.stack([xl[1:], yl[1:]], axis=1),
    ])


def naca4(code: str, n: int = 200) -> np.ndarray:
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"not a 4-digit NACA code: {code!r}")
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0
    if t == 0.0:
        raise ValueError(f"NACA {code} has no thickness: the two surfaces "
                         f"coincide and the outline encloses nothing")

    x = _stations(n)
    yt = _thickness(x, t)

    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p, 2 * m / p**2 * (p - x),
                       2 * m / (1 - p) ** 2 * (p - x))

    return _surfaces(x, yt, yc, dyc)


# (max-camber station, r, k1) by first three digits, NASA TM-4741 p.8
_MEAN_LINES = {
    "210": (0.05, 0.0580, 361.400),
    "220": (0.10, 0.1260, 51.640),
    "230": (0.15, 0.2025, 15.957),
    "240": (0.20, 0.2900, 6.643),
    "250": (0.25, 0.3910, 3.230),
    "221": (0.10, 0.1300, 51.990),
    "231": (0.15, 0.2170, 15.793),
    "241": (0.20, 0.3180, 6.520),
    "251": (0.25, 0.4410, 3.191),
}


def naca5(code: str, n: int = 200) -> np.ndarray:
    if len(code) != 5 or not code.isdigit():
        raise ValueError(f"not a 5-digit NACA code: {code!r}")
    line = _MEAN_LINES.get(code[:3])
    if line is None:
        raise ValueError(f"no published mean line {code[:3]}; "
                         f"have {' '.join(sorted(_MEAN_LINES))}")
    p, r, k1 = line
    t = int(code[3:]) / 100.0
    if t == 0.0:
        raise ValueError(f"NACA {code} has no thickness: the two surfaces "
                         f"coincide and the outline encloses nothing")

    x = _stations(n)
    yt = _thickness(x, t)
    fore = x < r

    if code[2] == "1":
        k = (3 * (r - p) ** 2 - r**3) / (1 - r) ** 3
        tail = -k * (1 - r) ** 3 * x - r**3 * x + r**3
        yc = np.where(fore, (x - r) ** 3 + tail, k * (x - r) ** 3 + tail)
        slope = -k * (1 - r) ** 3 - r**3
        dyc = np.where(fore, 3 * (x - r) ** 2 + slope,
                       3 * k * (x - r) ** 2 + slope)
    else:
        yc = np.where(fore, x**3 - 3 * r * x**2 + r**2 * (3 - r) * x,
                      r**3 * (1 - x))
        dyc = np.where(fore, 3 * x**2 - 6 * r * x + r**2 * (3 - r), -r**3)

    return _surfaces(x, yt, yc * (k1 / 6), dyc * (k1 / 6))


def _aspect(body: Body) -> float:
    if not body.aspect > 0.0:  # also catches NaN
        raise ValueError(f"{body.kind} needs aspect > 0, got {body.aspect}")
    return body.aspect


# Newton steps, enough for aspects 0.01 to 2
_ELLIPSE_STEPS = 12


def _ellipse_sdf(dx, dy, a: float, b: float):
    u, v = np.abs(dx), np.abs(dy)
    if a < b:
        u, v, a, b = v, u, b, a
    r0 = (a / b) ** 2
    k = r0 - 1.0
    n0 = r0 * u / a
    # v == 0 is handled below, the 1 only avoids 0/0
    z1 = np.where(v > 0.0, v / b, 1.0)

    w = np.maximum(z1, n0 - k)
    for _ in range(_ELLIPSE_STEPS):
        p = w + k
        cu, cv = n0 / p, z1 / w
        g = cu * cu + cv * cv - 1.0
        w = w + g / (2.0 * (cu * cu / p + cv * cv / w))
    dist = np.hypot(r0 * u / (w + k) - u, v / w - v)

    # inside the evolute the nearest point is off the major axis
    span = a * a - b * b
    xde = np.clip(a * u / span, 0.0, 1.0)
    off = np.hypot(a * xde - u, b * np.sqrt(1.0 - xde * xde))
    dist = np.where(v > 0.0, dist, np.where(a * u < span, off, np.abs(u - a)))

    return np.where((u / a) ** 2 + (v / b) ** 2 < 1.0, -dist, dist)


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


# multiple of 4, so both axes get their extremes
_ELLIPSE_POINTS = 128


def _checked_polygon(points) -> np.ndarray:
    if not points:
        raise ValueError("polygon body needs points")
    poly = np.asarray(points, dtype=float)
    if poly.ndim != 2 or poly.shape[1] != 2:
        raise ValueError(f"polygon points must be pairs, got shape {poly.shape}")
    if len(poly) < 3:
        raise ValueError(f"a polygon needs 3 points, got {len(poly)}")
    if not np.isfinite(poly).all():
        bad = int(np.argmin(np.isfinite(poly).all(axis=1)))
        raise ValueError(f"polygon point {bad} is not finite: "
                         f"({poly[bad, 0]}, {poly[bad, 1]})")
    return poly


def contour(body: Body) -> np.ndarray | None:
    if body.kind == "naca":
        code = body.naca or "0012"
        gen = naca5 if len(code) == 5 else naca4
        return gen(code) - np.array([0.5, 0.0])
    if body.kind == "polygon":
        return _checked_polygon(body.points)
    if body.kind == "rect":
        hy = 0.5 * _aspect(body)
        return np.array([[-0.5, -hy], [0.5, -hy], [0.5, hy], [-0.5, hy]])
    if body.kind == "ellipse":
        th = 2.0 * np.pi * np.arange(_ELLIPSE_POINTS) / _ELLIPSE_POINTS
        return np.stack([0.5 * np.cos(th), 0.5 * _aspect(body) * np.sin(th)], axis=1)
    return None


def sdf(body: Body, X, Y):
    # world units, negative inside
    dx, dy = _rotate(X - body.x, Y - body.y, body.angle_deg)
    dx, dy = dx / body.d, dy / body.d

    if body.kind == "circle":
        phi = np.hypot(dx, dy) - 0.5
    elif body.kind == "ellipse":
        b = 0.5 * _aspect(body)
        # aspect 1 is a circle, the solve divides by a^2 - b^2
        phi = np.hypot(dx, dy) - 0.5 if b == 0.5 else _ellipse_sdf(dx, dy, 0.5, b)
    elif body.kind in ("square", "rect"):
        hy = 0.5 * _aspect(body) if body.kind == "rect" else 0.5
        qx, qy = np.abs(dx) - 0.5, np.abs(dy) - hy
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        phi = outside + inside
    else:
        poly = contour(body)
        phi = _polygon_sdf(dx.ravel(), dy.ravel(), poly).reshape(dx.shape)

    return phi * body.d


def volume_fraction(body, x: np.ndarray, y: np.ndarray, h: float) -> np.ndarray:
    X, Y = np.meshgrid(x, y, indexing="ij")
    bodies = body if isinstance(body, (list, tuple)) else [body]
    phi = sdf(bodies[0], X, Y)
    for b in bodies[1:]:
        phi = np.minimum(phi, sdf(b, X, Y))
    return np.clip(0.5 - phi / h, 0.0, 1.0)


def nominal_area(body: Body) -> float:
    if body.kind == "circle":
        return float(np.pi * (body.d / 2) ** 2)
    if body.kind == "square":
        return float(body.d**2)
    if body.kind == "ellipse":
        return float(np.pi / 4 * _aspect(body) * body.d**2)
    if body.kind == "rect":
        return float(_aspect(body) * body.d**2)
    poly = contour(body)
    x, y = poly[:, 0], poly[:, 1]
    shoelace = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return float(shoelace * body.d**2)


def reference_length(body: Body) -> float:
    return body.d if body.ref_kind() == "chord" else frontal_height(body)


def frontal_height(body: Body) -> float:
    if body.kind == "circle":
        return body.d
    a = np.deg2rad(body.angle_deg)
    if body.kind == "square":
        return body.d * (abs(np.cos(a)) + abs(np.sin(a)))
    if body.kind == "rect":
        return body.d * (abs(np.sin(a)) + _aspect(body) * abs(np.cos(a)))
    if body.kind == "ellipse":
        return body.d * float(np.hypot(np.sin(a), _aspect(body) * np.cos(a)))
    poly = contour(body)
    _, wy = _rotate(poly[:, 0], poly[:, 1], -body.angle_deg)
    return float(wy.max() - wy.min()) * body.d


class Airfoil(NamedTuple):
    name: str
    points: np.ndarray
    fixes: tuple[str, ...]  # scaled / deduped / reversed / te_closed


# narrower than float(), which takes "nan", "inf" and "1_0"
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_DESIGNATION = re.compile(r"\s*(?:naca[\s\-_]*)?(\d{4,5})\s*", re.IGNORECASE)

_SAME_POINT = 1e-6

_COORDINATE_LINES = 5


def _pair(line: str) -> tuple[float, float] | None:
    parts = line.split()
    if len(parts) != 2 or not all(_NUMBER.fullmatch(v) for v in parts):
        return None
    x, y = float(parts[0]), float(parts[1])
    return (x, y) if np.isfinite(x) and np.isfinite(y) else None


def _coordinates(lines: list[tuple[int, str]]) -> list[tuple[float, float]]:
    out = []
    for lineno, text in lines:
        xy = _pair(text)
        if xy is None:
            raise ValueError(f"line {lineno}: not a coordinate pair: {text!r}")
        out.append(xy)
    return out


def _is_lednicer(head: tuple[float, float], rest: int) -> bool:
    # Lednicer files start with two point counts
    if not all(abs(v - round(v)) < 1e-6 and v >= 3 for v in head):
        return False
    if round(head[0]) + round(head[1]) != rest:
        raise ValueError(f"header reads as {head[0]:g} + {head[1]:g} surface points "
                         f"but the file has {rest} coordinate lines")
    return True


def parse_airfoil(text: str) -> Airfoil:
    # centred on x=0 like Body.points, naca4 and naca5 start at x=0
    # splitlines() also breaks on form feed and U+2028, javascript does not
    lines = [(i + 1, ln.strip()) for i, ln in enumerate(re.split(r"\r\n|\n|\r", text))]
    lines = [(i, ln) for i, ln in lines if ln]
    if not lines:
        raise ValueError("no data in airfoil file")

    name = ""
    if _pair(lines[0][1]) is None:
        name, lines = lines[0][1], lines[1:]

    head = _pair(lines[0][1]) if lines else None
    if head is not None and _is_lednicer(head, len(lines) - 1):
        rows = _coordinates(lines[1:])
        nu = round(head[0])
        rows = rows[:nu][::-1] + rows[nu:]  # both surfaces run nose to tail
    else:
        rows = _coordinates(lines)

    if len(rows) < 20:
        raise ValueError(f"{len(rows)} points is too few to resolve a section")

    pts = np.asarray(rows, dtype=float)
    fixes = []

    x0 = pts[:, 0].min()
    chord = pts[:, 0].max() - x0
    if chord <= 0.0:
        raise ValueError("all points share one x; this is not an airfoil")
    if abs(chord - 1.0) > _SAME_POINT or abs(x0) > _SAME_POINT:
        pts = np.column_stack([(pts[:, 0] - x0) / chord, pts[:, 1] / chord])
        fixes.append("scaled")

    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.hypot(*(pts[1:] - pts[:-1]).T) > _SAME_POINT
    closed = np.hypot(*(pts[0] - pts[-1])) <= _SAME_POINT
    if closed:
        keep[-1] = False
    if not keep.all():
        pts = pts[keep]
        fixes.append("deduped")
    if not closed:
        fixes.append("te_closed")

    twice_area = np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) \
        - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
    if twice_area < 0.0:  # naca4 runs anticlockwise
        pts = pts[::-1]
        fixes.append("reversed")

    return Airfoil(name, pts - np.array([0.5, 0.0]), tuple(fixes))


def parse_designation(s: str) -> dict[str, str] | None:
    m = _DESIGNATION.fullmatch(s)
    if m is None:
        return None
    code = m.group(1)
    if code.endswith("00"):
        return None  # zero thickness
    if len(code) == 5:
        return {"kind": "naca5", "code": code} if code[:3] in _MEAN_LINES else None
    return {"kind": "naca4", "code": code}


def looks_like_coordinates(text: str) -> bool:
    return sum(1 for ln in re.split(r"\r\n|\n|\r", text)
               if ln.strip()) > _COORDINATE_LINES


def section_points(text: str, n: int = 200) -> Airfoil | None:
    if looks_like_coordinates(text):
        return parse_airfoil(text)
    d = parse_designation(text)
    if d is None:
        return None
    gen = naca5 if d["kind"] == "naca5" else naca4
    return Airfoil(f"NACA {d['code']}", gen(d["code"], n) - np.array([0.5, 0.0]), ())
