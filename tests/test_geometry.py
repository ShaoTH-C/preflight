import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from contract.contracts import Body
from wakelab import geometry


def _grid(n, extent=2.0):
    h = extent / n
    x = (np.arange(n) + 0.5) * h
    return x, x, h


def _area_error(body, n, exact):
    x, y, h = _grid(n)
    return abs(geometry.volume_fraction(body, x, y, h).sum() * h**2 - exact) / exact


@pytest.mark.parametrize("n,tol", [(32, 1.0e-3), (64, 6.0e-4), (128, 1.0e-4)])
def test_circle_area_converges(n, tol):
    body = Body(kind="circle", x=1.0, y=1.0, d=1.0)
    assert _area_error(body, n, np.pi / 4) <= tol


@pytest.mark.parametrize("n,tol", [(32, 7.0e-3), (128, 1.0e-4)])
def test_square_area_converges(n, tol):
    body = Body(kind="square", x=1.0, y=1.0, d=0.6)
    assert _area_error(body, n, 0.36) <= tol


def test_square_and_polygon_agree():
    x, y, h = _grid(96)
    sq = Body(kind="square", x=1.0, y=1.0, d=0.6, angle_deg=17.0)
    poly = Body(kind="polygon", x=1.0, y=1.0, d=0.6, angle_deg=17.0,
                points=[[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    a = geometry.volume_fraction(sq, x, y, h)
    b = geometry.volume_fraction(poly, x, y, h)
    assert np.abs(a - b).max() < 1e-12


@pytest.mark.parametrize("angle", [5.0, 10.0, 20.0])
def test_positive_angle_of_attack_pitches_the_nose_up(angle):
    body = Body(kind="naca", x=0.0, y=0.0, d=1.0, naca="0012", angle_deg=angle)
    poly = geometry.contour(body)
    le = poly[np.argmin(poly[:, 0])]
    te = poly[np.argmax(poly[:, 0])]
    _, le_y = geometry._rotate(le[0], le[1], -angle)
    _, te_y = geometry._rotate(te[0], te[1], -angle)
    assert le_y > te_y, f"leading edge must sit above the trailing edge at +{angle} deg"


def test_the_rasterised_body_agrees_with_the_contour():
    h = 1.0 / 48
    x = (np.arange(96) + 0.5) * h - 1.0
    body = Body(kind="naca", x=0.0, y=0.0, d=1.0, naca="0012", angle_deg=10.0)
    chi = geometry.volume_fraction(body, x, x, h)
    nose = np.average(x, weights=chi[: len(x) // 2].sum(0))
    tail = np.average(x, weights=chi[len(x) // 2:].sum(0))
    assert nose > tail, f"upstream half should sit higher: {nose:.4f} vs {tail:.4f}"


def test_reference_length_follows_the_body_kind():
    foil = Body(kind="naca", x=0, y=0, d=1.0, naca="0012")
    assert geometry.reference_length(foil) == pytest.approx(1.0)
    assert geometry.frontal_height(foil) < 0.13

    cyl = Body(kind="circle", x=0, y=0, d=1.0)
    assert geometry.reference_length(cyl) == pytest.approx(1.0)

    sq = Body(kind="square", x=0, y=0, d=1.0, angle_deg=45.0)
    assert geometry.reference_length(sq) == pytest.approx(np.sqrt(2.0))

    forced = Body(kind="naca", x=0, y=0, d=1.0, naca="0012", ref="frontal")
    assert geometry.reference_length(forced) == geometry.frontal_height(forced)


def test_rotated_square_frontal_height():
    body = Body(kind="square", x=0, y=0, d=1.0, angle_deg=45.0)
    assert geometry.frontal_height(body) == pytest.approx(np.sqrt(2.0), rel=1e-12)


def test_naca_contour_is_closed_and_symmetric():
    pts = geometry.naca4("0012")
    assert np.allclose(pts[0], pts[-1], atol=1e-12), "contour must close"
    upper = pts[: len(pts) // 2 + 1]
    lower = pts[len(pts) // 2:][::-1]
    assert np.allclose(upper[:, 1], -lower[:, 1], atol=1e-9)


def test_naca_thickness_matches_the_code():
    for code, t in [("0012", 0.12), ("0018", 0.18), ("2412", 0.12)]:
        pts = geometry.naca4(code)
        n = len(pts) // 2
        upper, lower = pts[: n + 1][::-1], pts[n:]
        thick = np.interp(upper[:, 0], lower[:, 0], lower[:, 1])
        got = (upper[:, 1] - thick).max()
        assert abs(got - t) < 0.005, f"{code}: {got:.4f} vs {t}"


def test_polygon_area_matches_shoelace():
    square = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
    body = Body(kind="polygon", x=1.0, y=1.0, d=0.6, points=square)
    assert geometry.nominal_area(body) == pytest.approx(0.36, rel=1e-12)

    x, y, h = _grid(96)
    chi = geometry.volume_fraction(body, x, y, h)
    assert abs(chi.sum() * h**2 - 0.36) < 0.01 * 0.36


def test_volume_fraction_is_bounded():
    x, y, h = _grid(48)
    body = Body(kind="naca", x=1.0, y=1.0, d=1.0, naca="2412", angle_deg=8.0)
    chi = geometry.volume_fraction(body, x, y, h)
    assert chi.min() >= 0.0 and chi.max() <= 1.0
    assert chi.sum() * h**2 > 0.0


def _scaled_distance(body, X, Y):
    dx, dy = X - body.x, Y - body.y
    a, b = 0.5 * body.d, 0.5 * body.aspect * body.d
    f = (dx / a) ** 2 + (dy / b) ** 2 - 1.0
    g = np.hypot(2 * dx / a**2, 2 * dy / b**2)
    return np.where(g > 0.0, f / np.where(g > 0.0, g, 1.0), -b)


@pytest.mark.parametrize("aspect,n,tol", [
    (0.1, 32, 7.0e-3), (0.1, 64, 2.0e-3), (0.1, 128, 3.0e-4), (0.1, 256, 5.0e-5),
    (0.2, 32, 4.0e-3), (0.2, 64, 2.0e-5), (0.2, 256, 5.0e-5),
    (0.5, 32, 3.0e-3), (0.5, 128, 6.0e-4),
    (1.0, 32, 1.0e-3), (1.0, 128, 1.0e-4),
])
def test_ellipse_area_converges(aspect, n, tol):
    body = Body(kind="ellipse", x=1.0, y=1.0, d=1.0, aspect=aspect)
    assert _area_error(body, n, np.pi / 4 * aspect) <= tol


def _band(aspect, h, n_theta=1001, n_off=41):
    a, b = 0.5, 0.5 * aspect
    th = np.linspace(0.0, 2 * np.pi, n_theta)[:, None]
    gx, gy = np.cos(th) / a, np.sin(th) / b
    norm = np.hypot(gx, gy)
    t = np.linspace(-0.5 * h, 0.5 * h, n_off)[None, :]
    return ((a * np.cos(th) + gx / norm * t).ravel(),
            (b * np.sin(th) + gy / norm * t).ravel())


def test_the_exact_ellipse_beats_the_scaled_distance():
    body = Body(kind="ellipse", x=0.0, y=0.0, d=1.0, aspect=0.1)
    for h, want in ((1 / 16, 0.1029), (1 / 32, 0.0167)):
        X, Y = _band(0.1, h)
        phi = geometry.sdf(body, X, Y)
        err = np.abs(_scaled_distance(body, X, Y) - phi)
        assert err[np.abs(phi) <= 0.5 * h].max() == pytest.approx(want, rel=0.02)

    x, y, h = _grid(32)
    body = Body(kind="ellipse", x=1.0, y=1.0, d=1.0, aspect=0.1)
    exact = np.pi / 4 * 0.1
    X, Y = np.meshgrid(x, y, indexing="ij")
    approx = np.clip(0.5 - _scaled_distance(body, X, Y) / h, 0.0, 1.0)
    assert float(approx.sum() * h**2) / exact - 1.0 == pytest.approx(0.1125, abs=2e-3)
    assert _area_error(body, 32, exact) == pytest.approx(0.0061, abs=5e-4)


def _nearest_on_ellipse(px, py, a, b, n=2001, rounds=4):
    th = np.linspace(0.0, 2 * np.pi, n)
    for _ in range(rounds):
        d = np.hypot(a * np.cos(th) - px, b * np.sin(th) - py)
        i = int(d.argmin())
        th = np.linspace(th[max(i - 1, 0)], th[min(i + 1, n - 1)], n)
    return float(d.min())


@pytest.mark.parametrize("aspect", [0.1, 0.3, 0.7, 1.3])
def test_the_ellipse_distance_is_the_distance(aspect):
    a, b = 0.5, 0.5 * aspect
    rng = np.random.default_rng(3)
    pts = np.vstack([rng.uniform(-1.2, 1.2, size=(60, 2)),
                     [[0, 0], [0.2, 0], [0.49, 0], [0.6, 0], [0, b / 2], [0.5, 0],
                      [0, b], [(a * a - b * b) / a, 0]]])
    body = Body(kind="ellipse", x=0.0, y=0.0, d=1.0, aspect=aspect)
    got = np.abs(geometry.sdf(body, pts[:, 0], pts[:, 1]))
    want = np.array([_nearest_on_ellipse(px, py, a, b) for px, py in pts])
    assert np.abs(got - want).max() < 1e-15


@pytest.mark.parametrize("aspect", [0.01, 0.1, 0.5, 2.0])
def test_twelve_newton_steps_is_where_the_solve_stops_moving(aspect):
    ax = np.concatenate([np.linspace(-1.5, 1.5, 201),
                         np.linspace(-30.0, 30.0, 81)])
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    saved = geometry._ELLIPSE_STEPS

    def solve(steps):
        geometry._ELLIPSE_STEPS = steps
        try:
            return geometry._ellipse_sdf(X, Y, 0.5, 0.5 * aspect)
        finally:
            geometry._ELLIPSE_STEPS = saved

    ref = solve(40)
    at12 = np.abs(solve(12) - ref).max()
    assert at12 < 1e-14
    assert np.abs(solve(4) - ref).max() > 1e-4
    if aspect <= 0.1:
        assert np.abs(solve(6) - ref).max() > 1e-6
        assert np.abs(solve(8) - ref).max() > 100 * at12


@pytest.mark.parametrize("angle", [0.0, 23.0, 90.0])
def test_the_two_kinds_reduce_to_the_ones_they_generalise(angle):
    x, y, h = _grid(96)

    def chi(kind, aspect):
        return geometry.volume_fraction(
            Body(kind=kind, x=1.0, y=1.0, d=0.6, angle_deg=angle, aspect=aspect),
            x, y, h)

    assert np.array_equal(chi("ellipse", 1.0), chi("circle", 1.0))
    assert np.array_equal(chi("rect", 1.0), chi("square", 1.0))


@pytest.mark.parametrize("aspect,n,tol", [
    (0.15, 32, 3.0e-3), (0.15, 128, 1.0e-3), (0.5, 32, 6.0e-3),
    (1.0, 32, 5.0e-3), (2.0, 128, 5.0e-4),
])
def test_rect_area_converges(aspect, n, tol):
    body = Body(kind="rect", x=1.0, y=1.0, d=0.8, aspect=aspect)
    assert _area_error(body, n, aspect * 0.64) <= tol


def test_supersampling_would_quantise_the_rect_the_way_it_did_the_square():
    body = Body(kind="rect", x=1.0, y=1.0, d=0.8, aspect=0.15)
    exact = 0.15 * 0.64

    def supersampled(n, k=4):
        x, y, h = _grid(n)
        off = (np.arange(k) + 0.5) / k * h - 0.5 * h
        total = np.zeros((n, n))
        for ox in off:
            for oy in off:
                X, Y = np.meshgrid(x + ox, y + oy, indexing="ij")
                total += geometry.sdf(body, X, Y) < 0.0
        return float(total.sum() * h**2 / (k * k)) / exact - 1.0

    assert supersampled(32) == pytest.approx(+0.058, abs=5e-3)
    assert supersampled(128) == pytest.approx(-0.027, abs=5e-3)
    assert _area_error(body, 32, exact) < 3.0e-3
    assert _area_error(body, 128, exact) < 1.0e-3


@pytest.mark.parametrize("aspect,angle", [(0.4, 17.0), (0.15, 0.0), (2.0, 33.0)])
def test_rect_and_polygon_agree(aspect, angle):
    x, y, h = _grid(96)
    hy = 0.5 * aspect
    rect = Body(kind="rect", x=1.0, y=1.0, d=0.6, angle_deg=angle, aspect=aspect)
    poly = Body(kind="polygon", x=1.0, y=1.0, d=0.6, angle_deg=angle,
                points=[[-0.5, -hy], [0.5, -hy], [0.5, hy], [-0.5, hy]])
    a = geometry.volume_fraction(rect, x, y, h)
    b = geometry.volume_fraction(poly, x, y, h)
    assert np.abs(a - b).max() < 1e-15


@pytest.mark.parametrize("kind", ["ellipse", "rect"])
def test_frontal_height_is_the_support_function(kind):
    worst = 0.0
    for aspect in (0.1, 0.2, 0.5, 1.0, 2.0):
        for angle in np.linspace(0.0, 180.0, 37):
            body = Body(kind=kind, x=0, y=0, d=1.0, aspect=aspect,
                        angle_deg=float(angle))
            poly = geometry.contour(body)
            _, wy = geometry._rotate(poly[:, 0], poly[:, 1], -angle)
            worst = max(worst, abs(float(np.ptp(wy)) - geometry.frontal_height(body)))
    assert worst < (5.0e-4 if kind == "ellipse" else 1e-15)


def test_frontal_height_turns_the_body_the_right_way_round():
    for kind in ("ellipse", "rect"):
        flat = Body(kind=kind, x=0, y=0, d=2.0, aspect=0.15)
        assert geometry.frontal_height(flat) == pytest.approx(0.3, rel=1e-12)
        edge = Body(kind=kind, x=0, y=0, d=2.0, aspect=0.15, angle_deg=90.0)
        assert geometry.frontal_height(edge) == pytest.approx(2.0, rel=1e-12)
        assert geometry.reference_length(flat) == geometry.frontal_height(flat)

    at45 = Body(kind="rect", x=0, y=0, d=1.0, aspect=1.0, angle_deg=45.0)
    assert geometry.frontal_height(at45) == pytest.approx(np.sqrt(2.0), rel=1e-12)


@pytest.mark.parametrize("aspect", [0.15, 0.5, 1.0, 2.0])
def test_nominal_area_of_the_new_kinds(aspect):
    d = 0.8
    ell = Body(kind="ellipse", x=1.0, y=1.0, d=d, aspect=aspect)
    rect = Body(kind="rect", x=1.0, y=1.0, d=d, aspect=aspect)
    assert geometry.nominal_area(ell) == pytest.approx(np.pi / 4 * aspect * d**2, rel=1e-15)
    assert geometry.nominal_area(rect) == pytest.approx(aspect * d**2, rel=1e-15)
    x, y, h = _grid(256)
    for body in (ell, rect):
        got = geometry.volume_fraction(body, x, y, h).sum() * h**2
        assert abs(got - geometry.nominal_area(body)) < 2e-3 * geometry.nominal_area(body)


@pytest.mark.parametrize("kind,kw", [
    ("circle", {}), ("square", {}), ("naca", {"naca": "2412"}),
    ("polygon", {"points": [[-0.5, -0.2], [0.5, -0.3], [0.4, 0.25]]}),
])
def test_aspect_is_ignored_by_the_kinds_that_carry_their_own_width(kind, kw):
    x, y, h = _grid(96)
    one = Body(kind=kind, x=1.0, y=1.0, d=0.7, angle_deg=11.0, aspect=1.0, **kw)
    other = Body(kind=kind, x=1.0, y=1.0, d=0.7, angle_deg=11.0, aspect=0.37, **kw)
    assert np.array_equal(geometry.volume_fraction(one, x, y, h),
                          geometry.volume_fraction(other, x, y, h))
    assert geometry.nominal_area(one) == geometry.nominal_area(other)
    assert geometry.frontal_height(one) == geometry.frontal_height(other)


@pytest.mark.parametrize("kind", ["ellipse", "rect"])
@pytest.mark.parametrize("aspect", [0.0, -0.2, float("nan")])
def test_a_body_with_no_width_is_an_error(kind, aspect):
    body = Body(kind=kind, x=1.0, y=1.0, d=1.0, aspect=aspect)
    with pytest.raises(ValueError, match="aspect"):
        geometry.volume_fraction(body, *_grid(16))
    with pytest.raises(ValueError, match="aspect"):
        geometry.nominal_area(body)
    with pytest.raises(ValueError, match="aspect"):
        geometry.frontal_height(body)


@pytest.mark.parametrize("kind", ["ellipse", "rect"])
def test_the_outline_reports_how_narrow_the_body_is(kind):
    body = Body(kind=kind, x=1.0, y=1.0, d=2.0, aspect=0.15)
    poly = geometry.contour(body)
    assert np.ptp(poly[:, 0]) == pytest.approx(1.0, rel=1e-15)
    assert np.ptp(poly[:, 1]) == pytest.approx(0.15, rel=1e-15)


def _crossings(poly):
    p = np.asarray(poly, dtype=float)
    if np.hypot(*(p[0] - p[-1])) < 1e-12:
        p = p[:-1]
    n = len(p)
    a, b = p, np.roll(p, -1, axis=0)
    i, j = np.triu_indices(n, k=2)
    keep = ~((i == 0) & (j == n - 1))
    i, j = i[keep], j[keep]

    def side(o, e, q):
        return (e[:, 0] - o[:, 0]) * (q[:, 1] - o[:, 1]) \
            - (e[:, 1] - o[:, 1]) * (q[:, 0] - o[:, 0])

    d1, d2 = side(a[j], b[j], a[i]), side(a[j], b[j], b[i])
    d3, d4 = side(a[i], b[i], a[j]), side(a[i], b[i], b[j])
    return int((((d1 > 0) != (d2 > 0)) & ((d3 > 0) != (d4 > 0))).sum())


def test_the_crossing_detector_detects_crossings():
    assert _crossings([[-1, -1], [1, 1], [1, -1], [-1, 1]]) == 1
    assert _crossings([[np.cos(t), np.sin(t)]
                       for t in np.arange(5) * 4 * np.pi / 5]) == 5
    assert _crossings([[-1, -1], [1, -1], [1, 1], [-1, 1]]) == 0
    assert _crossings(geometry.naca4("2412")) == 0

    punched = geometry.naca4("0020", 60).copy()
    punched[70:80, 1] *= -3.0
    assert _crossings(punched) == 2


@pytest.mark.parametrize("code", ["9999", "4499", "0099", "9199", "5599"])
def test_a_preposterous_section_is_still_a_simple_curve(code):
    assert _crossings(geometry.naca4(code)) == 0

    centred = geometry.naca4(code, 60) - np.array([0.5, 0.0])
    shoelace = abs(np.dot(centred[:, 0], np.roll(centred[:, 1], -1))
                   - np.dot(centred[:, 1], np.roll(centred[:, 0], -1))) / 2
    n, h = 200, 2.0 / 200
    ax = (np.arange(n) + 0.5) * h - 1.0
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    raster = (geometry._polygon_sdf(X.ravel(), Y.ravel(), centred) < 0).sum() * h**2
    assert raster == pytest.approx(shoelace, rel=5e-3)


def test_the_thickest_section_still_does_not_fold_at_finer_stations():
    assert _crossings(geometry.naca4("9999", 400)) == 0


def test_the_four_digit_space_holds_no_self_intersection():
    for m in range(0, 10, 3):
        for p in range(0, 10, 3):
            for t in range(5, 100, 7):
                code = f"{m}{p}{t:02d}"
                assert _crossings(geometry.naca4(code, 60)) == 0, code
    for key in ("230", "251", "221"):
        for t in (12, 40, 80, 99):
            assert _crossings(geometry.naca5(f"{key}{t:02d}", 60)) == 0, key


@pytest.mark.parametrize("code", ["0000", "2400", "9900"])
def test_a_section_with_no_thickness_is_refused(code):
    with pytest.raises(ValueError, match="no thickness"):
        geometry.naca4(code)
    assert geometry.parse_designation(code) is None


def test_a_five_digit_section_with_no_thickness_is_refused():
    with pytest.raises(ValueError, match="no thickness"):
        geometry.naca5("23000")


# JSON has no NaN, so the tokens travel as strings
BROKEN_POLYGONS = {
    "nan": [[-0.5, 0.0], [0.5, 0.0], [0.0, "nan"]],
    "inf": [[-0.5, 0.0], [0.5, 0.0], [0.0, "Infinity"]],
    "-inf": [[-0.5, "-Infinity"], [0.5, 0.0], [0.0, 0.3]],
    "two points": [[-0.5, 0.0], [0.5, 0.0]],
    "triples": [[-0.5, 0.0, 1.0], [0.5, 0.0, 1.0], [0.0, 0.3, 1.0]],
    "empty": [],
}


def _decode(points):
    return [[float(v) for v in p] for p in points]


@pytest.mark.parametrize("why", sorted(BROKEN_POLYGONS))
def test_a_polygon_that_is_not_a_polygon_is_refused(why):
    body = Body(kind="polygon", x=1.0, y=1.0, d=1.0,
                points=_decode(BROKEN_POLYGONS[why]))
    x, y, h = _grid(16)
    for call in (lambda: geometry.volume_fraction(body, x, y, h),
                 lambda: geometry.nominal_area(body),
                 lambda: geometry.frontal_height(body),
                 lambda: geometry.contour(body)):
        with pytest.raises(ValueError):
            call()


def test_a_body_that_survives_the_check_never_yields_a_nan_fraction():
    x, y, h = _grid(48)
    for body in (Body(kind="polygon", x=1.0, y=1.0, d=0.6,
                      points=[[-0.5, -0.2], [0.5, -0.3], [0.4, 0.25]]),
                 Body(kind="naca", x=1.0, y=1.0, d=0.6, naca="9999"),
                 Body(kind="ellipse", x=1.0, y=1.0, d=0.6, aspect=0.05),
                 Body(kind="rect", x=1.0, y=1.0, d=0.6, aspect=0.05)):
        chi = geometry.volume_fraction(body, x, y, h)
        assert np.isfinite(chi).all(), body.kind
        assert np.isfinite(geometry.nominal_area(body))
        assert np.isfinite(geometry.frontal_height(body))


NOT_A_NUMBER = ["nan", "NaN", "-nan", "inf", "-inf", "Infinity", "1e999", "0x1p3",
                "1_0", "1,5", "--1"]


@pytest.mark.parametrize("token", NOT_A_NUMBER)
def test_the_parser_refuses_every_spelling_of_not_a_number(token):
    head, rows = _rows(NACA0021_SELIG)
    text = "\n".join([head, *rows[:10], f"  0.5  {token}", *rows[10:]])
    with pytest.raises(ValueError, match="not a coordinate pair"):
        geometry.parse_airfoil(text)


def test_a_coordinate_that_merely_underflows_is_a_number():
    head, rows = _rows(NACA0021_SELIG)
    text = "\n".join([head, *rows[:10], "  0.5  1e-999", *rows[10:]])
    got = geometry.parse_airfoil(text)
    assert np.isfinite(got.points).all()
    assert (got.points[:, 1] == 0.0).any()


# NASA TM-4741 p.8
PUBLISHED_K2_OVER_K1 = {"221": 0.000764, "231": 0.00677, "241": 0.0303, "251": 0.1355}


def _mean_line(key, x):
    p, r, k1 = geometry._MEAN_LINES[key]
    fore = x < r
    if key[2] == "1":
        k = (3 * (r - p) ** 2 - r**3) / (1 - r) ** 3
        slope = -k * (1 - r) ** 3 - r**3
        dyc = np.where(fore, 3 * (x - r) ** 2 + slope, 3 * k * (x - r) ** 2 + slope)
    else:
        dyc = np.where(fore, 3 * x**2 - 6 * r * x + r**2 * (3 - r), -r**3)
    return dyc * (k1 / 6)


def _thin_airfoil(key):
    th = np.linspace(0.0, np.pi, 200001)
    dyc = _mean_line(key, 0.5 * (1 - np.cos(th)))
    a1 = (2 / np.pi) * np.trapezoid(dyc * np.cos(th), th)
    a2 = (2 / np.pi) * np.trapezoid(dyc * np.cos(2 * th), th)
    return np.pi * a1, (np.pi / 4) * (a2 - a1)


def test_the_reflex_ratio_reproduces_the_published_column():
    for key, want in PUBLISHED_K2_OVER_K1.items():
        p, r, _ = geometry._MEAN_LINES[key]
        got = (3 * (r - p) ** 2 - r**3) / (1 - r) ** 3
        assert abs(got - want) / want < 5e-4, f"{key}: {got:.6g} vs {want:g}"


@pytest.mark.parametrize("key", ["210", "220", "230", "240", "250"])
def test_the_tabulated_r_puts_max_camber_where_the_designation_says(key):
    p = geometry._MEAN_LINES[key][0]
    assert abs(_mean_line(key, np.array([p]))[0]) < 3e-4


@pytest.mark.parametrize("key", sorted(geometry._MEAN_LINES))
def test_k1_delivers_the_design_lift_it_was_tuned_for(key):
    cl, _ = _thin_airfoil(key)
    assert abs(cl - 0.3) < (0.009 if key == "210" else 0.005), f"{key}: {cl:.5f}"


@pytest.mark.parametrize("plain,reflex", [("220", "221"), ("230", "231"),
                                          ("240", "241"), ("250", "251")])
def test_the_reflexed_lines_cancel_the_pitching_moment(plain, reflex):
    _, cm_plain = _thin_airfoil(plain)
    _, cm_reflex = _thin_airfoil(reflex)
    assert abs(cm_reflex) < 0.0014
    assert abs(cm_reflex) < 0.2 * abs(cm_plain)


@pytest.mark.parametrize("code", ["26012", "21112", "20012", "13012", "0012", "230125"])
def test_naca5_will_not_invent_a_mean_line(code):
    with pytest.raises(ValueError):
        geometry.naca5(code)


@pytest.mark.parametrize("code,t", [("23012", 0.12), ("23021", 0.21), ("23112", 0.12)])
def test_naca5_thickness_matches_the_code(code, t):
    pts = geometry.naca5(code)
    n = len(pts) // 2
    upper, lower = pts[: n + 1][::-1], pts[n:]
    thick = np.interp(upper[:, 0], lower[:, 0], lower[:, 1])
    got = (upper[:, 1] - thick).max()
    assert abs(got - t) < 0.005, f"{code}: {got:.4f} vs {t}"


def test_naca5_contour_is_closed():
    pts = geometry.naca5("23012")
    assert np.allclose(pts[0], pts[-1], atol=1e-12)
    assert pts[:, 0].max() == pytest.approx(1.0, abs=1e-12)
    # thickness is normal to the camber line, so the nose passes x=0
    assert -1e-3 < pts[:, 0].min() < 0.0
    assert geometry.naca4("2412")[:, 0].min() < 0.0


def _point_to_polyline(pts, poly):
    a, b = poly[:-1], poly[1:]
    e = b - a
    w = pts[:, None, :] - a[None, :, :]
    t = np.clip((w * e[None]).sum(2) / (e * e).sum(1)[None], 0.0, 1.0)
    d = w - t[:, :, None] * e[None]
    return np.hypot(d[:, :, 0], d[:, :, 1]).min(1)


def test_naca5_matches_the_published_23012_ordinates():
    # the coordinate files are from airfoiltools.com, where a4 is -0.1015
    ref = geometry.parse_airfoil(NACA23012_SELIG).points + np.array([0.5, 0.0])
    assert _point_to_polyline(ref, geometry.naca5("23012", 2001)).max() < 1.3e-3

    x = geometry._stations(2001)
    yt = 5 * 0.12 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                     + 0.2843 * x**3 - 0.1015 * x**4)
    p, r, k1 = geometry._MEAN_LINES["230"]
    yc = np.where(x < r, x**3 - 3 * r * x**2 + r**2 * (3 - r) * x, r**3 * (1 - x))
    published = geometry._surfaces(x, yt, yc * (k1 / 6), _mean_line("230", x))
    d = _point_to_polyline(ref, published)
    assert d.max() < 1.2e-5, f"max {d.max():.3e}"
    assert np.sqrt((d**2).mean()) < 6e-6


def test_selig_and_lednicer_describe_the_same_section():
    a = geometry.parse_airfoil(NACA23012_SELIG)
    b = geometry.parse_airfoil(NACA23012_LEDNICER)
    assert a.name == b.name == "NACA 23012  12%"
    assert a.points.shape == b.points.shape == (61, 2)
    assert np.abs(a.points - b.points).max() == 0.0
    assert a.fixes == ("scaled", "te_closed")
    assert b.fixes == ("scaled", "deduped", "te_closed")


def test_the_parsed_section_arrives_centred_and_ready_for_a_body():
    pts = geometry.parse_airfoil(NACA0021_SELIG).points
    assert pts[:, 0].min() == -0.5
    assert pts[:, 0].max() == pytest.approx(0.5, abs=1e-15)
    assert pts[np.argmax(pts[:, 0]), 1] > 0.0, "starts on the upper trailing edge"
    twice_area = (np.dot(pts[:, 0], np.roll(pts[:, 1], -1))
                  - np.dot(pts[:, 1], np.roll(pts[:, 0], -1)))
    naca = geometry.naca4("0021")
    assert np.sign(twice_area) == np.sign(
        np.dot(naca[:, 0], np.roll(naca[:, 1], -1))
        - np.dot(naca[:, 1], np.roll(naca[:, 0], -1)))


def _rows(text):
    head, *rest = text.strip().splitlines()
    return head, rest


def test_whitespace_damage_does_not_change_the_answer():
    want = geometry.parse_airfoil(NACA0021_SELIG)
    head, rows = _rows(NACA0021_SELIG)
    mangled = "\r\n".join(["", "", head, *[r + "   \t" for r in rows], "", ""])
    got = geometry.parse_airfoil(mangled)
    assert got.name == want.name
    assert np.abs(got.points - want.points).max() == 0.0


def test_a_percent_chord_file_is_scaled_and_says_so():
    head, rows = _rows(NACA0021_SELIG)
    scaled = [f"  {float(a) * 100:.4f}  {float(b) * 100:.4f}" for a, b in
              (r.split() for r in rows)]
    got = geometry.parse_airfoil("\n".join([head, *scaled]))
    assert "scaled" in got.fixes
    want = geometry.parse_airfoil(NACA0021_SELIG).points
    assert np.abs(got.points - want).max() < 1e-12


def test_a_file_wound_the_other_way_is_turned_round():
    head, rows = _rows(NACA0021_SELIG)
    got = geometry.parse_airfoil("\n".join([head, *reversed(rows)]))
    assert "reversed" in got.fixes
    want = geometry.parse_airfoil(NACA0021_SELIG).points
    assert np.abs(got.points - want).max() == 0.0


def test_a_file_that_closes_itself_is_not_left_with_a_repeated_point():
    head, rows = _rows(NACA0021_SELIG)
    got = geometry.parse_airfoil("\n".join([head, *rows, rows[0]]))
    assert "deduped" in got.fixes
    assert "te_closed" not in got.fixes
    assert np.hypot(*(got.points[0] - got.points[-1])) > 1e-6


def test_a_file_with_no_name_still_parses():
    _, rows = _rows(NACA0021_SELIG)
    got = geometry.parse_airfoil("\n".join(rows))
    assert got.name == ""
    assert len(got.points) == 35


@pytest.mark.parametrize("bad,why", [
    ("  0.5  nan", "a coordinate that is not a number"),
    ("  0.5  -", "a coordinate that is not a number"),
    ("  0.5  0.1  0.2", "three columns"),
    ("  0.5", "one column"),
])
def test_a_broken_line_is_an_error_rather_than_a_dropped_point(bad, why):
    head, rows = _rows(NACA0021_SELIG)
    with pytest.raises(ValueError):
        geometry.parse_airfoil("\n".join([head, *rows[:10], bad, *rows[10:]])), why


def test_too_few_points_is_an_error():
    head, rows = _rows(NACA0021_SELIG)
    with pytest.raises(ValueError, match="too few"):
        geometry.parse_airfoil("\n".join([head, *rows[:19]]))


def test_an_empty_file_is_an_error():
    with pytest.raises(ValueError, match="no data"):
        geometry.parse_airfoil("\n  \n\t\n")


def test_a_name_with_nothing_after_it_is_an_error():
    with pytest.raises(ValueError, match="too few"):
        geometry.parse_airfoil("NACA 0021\n")


def test_a_lednicer_header_that_does_not_add_up_is_an_error():
    head, rows = _rows(NACA23012_LEDNICER)
    bad = "\n".join([head, "      31.       31.", *rows[1:-1]])
    with pytest.raises(ValueError, match="coordinate lines"):
        geometry.parse_airfoil(bad)


def test_a_selig_trailing_edge_is_not_mistaken_for_a_lednicer_header():
    head, rows = _rows(NACA0021_SELIG)
    assert rows[0].split()[0] == "1.000000"
    assert geometry.parse_airfoil("\n".join([head, *rows])).points.shape == (35, 2)


@pytest.mark.parametrize("text,want", [
    ("naca0021", {"kind": "naca4", "code": "0021"}),
    ("NACA 0021", {"kind": "naca4", "code": "0021"}),
    ("  naca-0012 ", {"kind": "naca4", "code": "0012"}),
    ("0021", {"kind": "naca4", "code": "0021"}),
    ("naca 23012", {"kind": "naca5", "code": "23012"}),
    ("23012", {"kind": "naca5", "code": "23012"}),
    ("NACA_23112", {"kind": "naca5", "code": "23112"}),
    ("", None),
    ("naca", None),
    ("n0012", None),
    ("012", None),
    ("230120", None),
    ("0012 0012", None),
    ("2400", None),      # zero thickness
    ("26012", None),
    ("naca 2412 modified", None),
])
def test_parse_designation(text, want):
    assert geometry.parse_designation(text) == want


def test_a_parsed_section_rasterises_to_its_own_area():
    pts = geometry.parse_airfoil(NACA23012_SELIG).points
    body = Body(kind="polygon", x=1.5, y=1.5, d=1.0, points=pts.tolist())
    exact = geometry.nominal_area(body)
    assert exact == pytest.approx(0.0822, abs=5e-4)

    err = []
    for n in (48, 96, 384):
        h = 3.0 / n
        axis = (np.arange(n) + 0.5) * h
        got = geometry.volume_fraction(body, axis, axis, h).sum() * h**2
        err.append(abs(got - exact) / exact)
    assert err[0] < 5.0e-3 and err[2] < 1.0e-4, err
    assert err[0] > 10 * err[2], err


SECTION_INPUTS = ["naca0021", "NACA 23012", " naca-2412 ", "23012", "26012", "spam", "",
                  "0.1 0.2\n0.3 0.4\n0.5 0.6"]


@pytest.mark.parametrize("text,code", [("naca0021", "0021"), ("NACA 23012", "23012"),
                                       (" naca-2412 ", "2412"), ("23012", "23012")])
def test_section_points_takes_a_designation(text, code):
    got = geometry.section_points(text)
    gen = geometry.naca5 if len(code) == 5 else geometry.naca4
    assert got.name == f"NACA {code}"
    assert got.fixes == ()
    assert np.abs(got.points - (gen(code) - np.array([0.5, 0.0]))).max() == 0.0


def test_section_points_takes_a_coordinate_file():
    got = geometry.section_points(NACA23012_SELIG)
    want = geometry.parse_airfoil(NACA23012_SELIG)
    assert got.name == want.name
    assert got.fixes == want.fixes
    assert np.abs(got.points - want.points).max() == 0.0


def test_section_points_lands_where_body_points_wants_it():
    for text in ("naca0021", "23012", NACA23012_SELIG, NACA0021_SELIG):
        pts = geometry.section_points(text).points
        assert pts[:, 0].max() == pytest.approx(0.5, abs=1e-12)
        assert pts[:, 0].min() == pytest.approx(-0.5, abs=1e-3)


def test_section_points_says_no_rather_than_guessing():
    for text in ("spam", "", "26012", "2400", "naca"):
        assert geometry.section_points(text) is None


def test_a_broken_coordinate_file_raises_instead_of_returning_none():
    head, rows = _rows(NACA0021_SELIG)
    with pytest.raises(ValueError, match="line 5"):
        geometry.section_points("\n".join([head, *rows[:3], "  0.5  wat", *rows[3:]]))


@pytest.mark.parametrize("text,coords", [
    ("naca0021", False),
    ("0.1 0.2\n0.3 0.4\n0.5 0.6", False),
    ("a\nb\nc\nd\ne\nf", True),
    ("a\n\n\n\nb\n\n\nc\n\n\nd\n\ne", False),
])
def test_the_routing_rule(text, coords):
    assert geometry.looks_like_coordinates(text) is coords


NACA5_CODES = ["23012", "23015", "21012", "22012", "24012", "25012",
               "22112", "23112", "24112", "25112"]
DESIGNATIONS = ["naca0021", "NACA 23012", " naca-2412 ", "0012", "26012", "n0012", ""]

XCHECK_BODIES = (
    [Body(kind=k, x=1.0, y=1.0, d=1.0, aspect=a, angle_deg=ang)
     for k in ("ellipse", "rect")
     for a in (0.12, 0.2, 0.5, 1.0, 2.0)
     for ang in (0.0, 33.0, 90.0)]
    + [Body(kind="circle", x=1.0, y=1.0, d=1.0),
       Body(kind="square", x=1.0, y=1.0, d=1.0, angle_deg=17.0),
       Body(kind="naca", x=1.0, y=1.0, d=1.0, naca="2412", angle_deg=8.0),
       Body(kind="polygon", x=1.0, y=1.0, d=1.0, angle_deg=-12.0,
            points=[[-0.5, -0.2], [0.5, -0.3], [0.4, 0.25]])]
)

XCHECK_AXIS = [1.0 + k * 0.06 for k in range(-12, 13)]

XCHECK = """
import {{ readFileSync }} from 'node:fs';
import {{
  contour, frontalHeight, looksLikeCoordinates, naca4, naca5, nominalArea, parseAirfoil,
  parseDesignation, referenceLength, sdf, sectionPoints, volumeFraction,
}} from {mod};

const job = JSON.parse(readFileSync(0, 'utf8'));
const parsed = {{}};
for (const [k, text] of Object.entries(job.files)) {{
  try {{
    const a = parseAirfoil(text);
    parsed[k] = {{ name: a.name, points: a.points, fixes: a.fixes }};
  }} catch (e) {{
    parsed[k] = {{ error: e.message }};
  }}
}}
const sections = job.sections.map((s) => {{
  try {{
    const a = sectionPoints(s);
    return {{ routed: looksLikeCoordinates(s), got: a }};
  }} catch (e) {{
    return {{ routed: looksLikeCoordinates(s), error: e.message }};
  }}
}});
const num = (v) => (typeof v === 'string' ? Number(v) : v);
const refused = (fn) => {{
  try {{
    fn();
    return null;
  }} catch (e) {{
    return e.message;
  }}
}};
const refusals = {{
  polygons: Object.entries(job.refuse.polygons).map(([why, points]) => [why, refused(
    () => contour({{ kind: 'polygon', x: 1, y: 1, d: 1, angle_deg: 0, aspect: 1,
                    points: points.map((p) => p.map(num)) }}))]),
  codes: job.refuse.codes.map((c) => refused(
    () => (c.length === 5 ? naca5 : naca4)(c))),
  aspects: job.refuse.aspects.map(([kind, a]) => refused(
    () => nominalArea({{ kind, x: 1, y: 1, d: 1, angle_deg: 0, aspect: num(a) }}))),
}};

const {{ bodies, axis, h }} = job.shapes;
const shapes = bodies.map((b) => {{
  const poly = contour(b);
  const phi = [];
  for (const x of axis) for (const y of axis) phi.push(sdf(b, x, y, poly));
  return {{
    frontal: frontalHeight(b),
    ref: referenceLength(b),
    area: nominalArea(b),
    contour: poly,
    sdf: phi,
    chi: Array.from(volumeFraction(b, axis, axis, h)),
  }};
}});
process.stdout.write(JSON.stringify({{
  naca4: job.naca4.map((c) => naca4(c, job.n)),
  naca5: job.naca5.map((c) => naca5(c, job.n)),
  parsed,
  designations: job.designations.map((s) => parseDesignation(s)),
  sections,
  shapes,
  refusals,
}}));
"""


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node on PATH")
    root = Path(__file__).resolve().parents[1]
    tmp = tmp_path_factory.mktemp("xcheck")
    shim = tmp / "shapes.ts"
    shim.write_text(
        (root / "web/src/geometry/shapes.ts").read_text(encoding="utf-8")
        .replace("'@contract'", f"'{(root / 'contract/contract.ts').as_uri()}'"),
        encoding="utf-8")
    driver = tmp / "xcheck.mjs"
    driver.write_text(XCHECK.format(mod=json.dumps(shim.as_uri())), encoding="utf-8")

    head, rows = _rows(NACA0021_SELIG)
    job = {
        "n": 200,
        "naca4": ["0012", "2412", "0021", "6409"],
        "naca5": NACA5_CODES,
        "designations": DESIGNATIONS,
        "sections": [*SECTION_INPUTS, NACA23012_SELIG, NACA23012_LEDNICER],
        "files": {
            "selig": NACA23012_SELIG,
            "lednicer": NACA23012_LEDNICER,
            "reversed": "\n".join([head, *reversed(rows)]),
            "crlf": "\r\n".join(["", head, *rows, ""]),
            **{f"not a number {tok}": "\n".join([head, *rows[:10],
                                                 f"  0.5  {tok}", *rows[10:]])
               for tok in NOT_A_NUMBER},
            "underflow": "\n".join([head, *rows[:10], "  0.5  1e-999", *rows[10:]]),
            "short": "\n".join([head, *rows[:19]]),
            "miscounted": "\n".join([NACA23012_LEDNICER.splitlines()[0],
                                     "      31.       31.",
                                     *NACA23012_LEDNICER.strip().splitlines()[2:-1]]),
        },
        "shapes": {
            "bodies": [asdict(b) for b in XCHECK_BODIES],
            "axis": XCHECK_AXIS,
            "h": 0.06,
        },
        "refuse": {
            "polygons": BROKEN_POLYGONS,
            "codes": ["0000", "2400", "9900", "23000", "22100"],
            "aspects": [["ellipse", 0.0], ["ellipse", -0.3], ["ellipse", "nan"],
                        ["rect", 0.0], ["rect", -0.3], ["rect", "nan"]],
        },
    }
    out = subprocess.run([node, str(driver)], input=json.dumps(job),
                         capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        pytest.fail(f"node driver failed:\n{out.stderr}")
    return json.loads(out.stdout), job


def test_the_two_naca_generators_agree(web):
    got, job = web
    for kind in ("naca4", "naca5"):
        gen = geometry.naca4 if kind == "naca4" else geometry.naca5
        for code, theirs in zip(job[kind], got[kind]):
            mine = gen(code, job["n"])
            assert np.abs(mine - np.asarray(theirs)).max() < 1e-15, code


def test_the_two_parsers_agree(web):
    got, job = web
    for key, text in job["files"].items():
        theirs = got["parsed"][key]
        if "error" in theirs:
            with pytest.raises(ValueError):
                geometry.parse_airfoil(text)
            continue
        mine = geometry.parse_airfoil(text)
        assert mine.name == theirs["name"], key
        assert list(mine.fixes) == theirs["fixes"], key
        assert np.abs(mine.points - np.asarray(theirs["points"])).max() < 1e-15, key


def _shapes(web):
    got, job = web
    for spec, theirs in zip(job["shapes"]["bodies"], got["shapes"]):
        yield (Body(**spec), theirs,
               f"{spec['kind']} aspect {spec['aspect']} at {spec['angle_deg']} deg")


def test_the_two_sdfs_agree(web):
    _, job = web
    axis = np.asarray(job["shapes"]["axis"])
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    for body, theirs, label in _shapes(web):
        mine = geometry.sdf(body, X, Y)
        got = np.asarray(theirs["sdf"]).reshape(mine.shape)
        assert np.abs(mine - got).max() < 5e-16, label


def test_the_two_volume_fractions_agree(web):
    _, job = web
    axis = np.asarray(job["shapes"]["axis"])
    for body, theirs, label in _shapes(web):
        mine = geometry.volume_fraction(body, axis, axis, job["shapes"]["h"])
        assert np.abs(mine.ravel() - np.asarray(theirs["chi"])).max() < 1e-7, label


def test_the_two_sides_measure_the_body_the_same_way(web):
    for body, theirs, label in _shapes(web):
        for fn, key in ((geometry.frontal_height, "frontal"),
                        (geometry.reference_length, "ref"),
                        (geometry.nominal_area, "area")):
            assert fn(body) == pytest.approx(theirs[key], abs=5e-16), f"{key}, {label}"
        mine = geometry.contour(body)
        if mine is None:
            assert theirs["contour"] is None, label
        else:
            assert np.abs(mine - np.asarray(theirs["contour"])).max() < 5e-16, label


def test_the_two_sides_refuse_the_same_bodies(web):
    got, job = web
    for why, theirs in got["refusals"]["polygons"]:
        assert theirs is not None, f"the browser accepted a {why} polygon"
        body = Body(kind="polygon", x=1.0, y=1.0, d=1.0,
                    points=_decode(job["refuse"]["polygons"][why]))
        with pytest.raises(ValueError):
            geometry.contour(body)

    for code, theirs in zip(job["refuse"]["codes"], got["refusals"]["codes"]):
        assert theirs is not None, f"the browser built NACA {code}"
        gen = geometry.naca5 if len(code) == 5 else geometry.naca4
        with pytest.raises(ValueError, match="no thickness"):
            gen(code)

    for (kind, aspect), theirs in zip(job["refuse"]["aspects"],
                                      got["refusals"]["aspects"]):
        assert theirs is not None, f"the browser accepted {kind} aspect {aspect}"
        body = Body(kind=kind, x=1.0, y=1.0, d=1.0, aspect=float(aspect))
        with pytest.raises(ValueError, match="aspect"):
            geometry.nominal_area(body)


def test_the_two_designation_parsers_agree(web):
    got, _ = web
    for text, theirs in zip(DESIGNATIONS, got["designations"]):
        assert geometry.parse_designation(text) == theirs, text


def test_the_two_section_entry_points_agree(web):
    got, job = web
    for text, theirs in zip(job["sections"], got["sections"]):
        label = text[:20]
        assert geometry.looks_like_coordinates(text) is theirs["routed"], label
        if "error" in theirs:
            with pytest.raises(ValueError):
                geometry.section_points(text)
            continue
        mine = geometry.section_points(text)
        if theirs["got"] is None:
            assert mine is None, label
            continue
        assert mine is not None, label
        assert mine.name == theirs["got"]["name"], label
        assert list(mine.fixes) == theirs["got"]["fixes"], label
        assert np.abs(mine.points - np.asarray(theirs["got"]["points"])).max() < 1e-15


NACA23012_SELIG = """NACA 23012  12%
  1.000030  0.001260
  0.997300  0.001700
  0.989140  0.003020
  0.975630  0.005180
  0.956930  0.008120
  0.933240  0.011760
  0.904820  0.016020
  0.871970  0.020790
  0.835060  0.025970
  0.794490  0.031450
  0.750700  0.037120
  0.704170  0.042850
  0.655410  0.048540
  0.604960  0.054050
  0.553350  0.059240
  0.501170  0.063970
  0.448970  0.068110
  0.397330  0.071500
  0.346810  0.074020
  0.297960  0.075540
  0.251310  0.075970
  0.207380  0.075240
  0.166040  0.073200
  0.127320  0.069150
  0.092300  0.062650
  0.062030  0.053820
  0.037300  0.043240
  0.018650  0.031760
  0.006280  0.020300
  0.000150  0.009560
  0.000000  0.000000
  0.005330 -0.007920
  0.015570 -0.014010
  0.030290 -0.018700
  0.049150 -0.022480
  0.071950 -0.025860
  0.098680 -0.029220
  0.129540 -0.032820
  0.164830 -0.036600
  0.204830 -0.040160
  0.248690 -0.042830
  0.295310 -0.044460
  0.344180 -0.045100
  0.394760 -0.044820
  0.446500 -0.043710
  0.498830 -0.041880
  0.551170 -0.039450
  0.602960 -0.036550
  0.653600 -0.033270
  0.702570 -0.029750
  0.749300 -0.026070
  0.793300 -0.022350
  0.834070 -0.018660
  0.871180 -0.015120
  0.904200 -0.011800
  0.932790 -0.008800
  0.956610 -0.006210
  0.975430 -0.004100
  0.989010 -0.002540
  0.997220 -0.001580
  0.999970 -0.001260
"""

NACA23012_LEDNICER = """NACA 23012  12%
       31.       31.

  0.000000  0.000000
  0.000150  0.009560
  0.006280  0.020300
  0.018650  0.031760
  0.037300  0.043240
  0.062030  0.053820
  0.092300  0.062650
  0.127320  0.069150
  0.166040  0.073200
  0.207380  0.075240
  0.251310  0.075970
  0.297960  0.075540
  0.346810  0.074020
  0.397330  0.071500
  0.448970  0.068110
  0.501170  0.063970
  0.553350  0.059240
  0.604960  0.054050
  0.655410  0.048540
  0.704170  0.042850
  0.750700  0.037120
  0.794490  0.031450
  0.835060  0.025970
  0.871970  0.020790
  0.904820  0.016020
  0.933240  0.011760
  0.956930  0.008120
  0.975630  0.005180
  0.989140  0.003020
  0.997300  0.001700
  1.000030  0.001260

  0.000000  0.000000
  0.005330 -0.007920
  0.015570 -0.014010
  0.030290 -0.018700
  0.049150 -0.022480
  0.071950 -0.025860
  0.098680 -0.029220
  0.129540 -0.032820
  0.164830 -0.036600
  0.204830 -0.040160
  0.248690 -0.042830
  0.295310 -0.044460
  0.344180 -0.045100
  0.394760 -0.044820
  0.446500 -0.043710
  0.498830 -0.041880
  0.551170 -0.039450
  0.602960 -0.036550
  0.653600 -0.033270
  0.702570 -0.029750
  0.749300 -0.026070
  0.793300 -0.022350
  0.834070 -0.018660
  0.871180 -0.015120
  0.904200 -0.011800
  0.932790 -0.008800
  0.956610 -0.006210
  0.975430 -0.004100
  0.989010 -0.002540
  0.997220 -0.001580
  0.999970 -0.001260
"""

NACA0021_SELIG = """NACA 0021
  1.000000  0.002210
  0.950000  0.014120
  0.900000  0.025340
  0.800000  0.045910
  0.700000  0.064120
  0.600000  0.079860
  0.500000  0.092650
  0.400000  0.101560
  0.300000  0.105040
  0.250000  0.103970
  0.200000  0.100400
  0.150000  0.093540
  0.100000  0.081950
  0.075000  0.073500
  0.050000  0.062210
  0.025000  0.045760
  0.012500  0.033150
  0.000000  0.000000
  0.012500 -0.033150
  0.025000 -0.045760
  0.050000 -0.062210
  0.075000 -0.073500
  0.100000 -0.081950
  0.150000 -0.093540
  0.200000 -0.100400
  0.250000 -0.103970
  0.300000 -0.105040
  0.400000 -0.101560
  0.500000 -0.092650
  0.600000 -0.079860
  0.700000 -0.064120
  0.800000 -0.045910
  0.900000 -0.025340
  0.950000 -0.014120
  1.000000 -0.002210
"""
