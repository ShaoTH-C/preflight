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
