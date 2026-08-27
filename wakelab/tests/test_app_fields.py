from __future__ import annotations

import numpy as np
import pytest

from wakelab.app import fields


def solid_body_rotation(nx, ny, h, omega):
    xu = np.arange(nx + 1)[:, None] * h
    yu = (np.arange(ny)[None, :] + 0.5) * h
    xv = (np.arange(nx)[:, None] + 0.5) * h
    yv = np.arange(ny + 1)[None, :] * h
    cx, cy = nx * h / 2, ny * h / 2
    u = -omega * (yu - cy) * np.ones_like(xu)
    v = omega * (xv - cx) * np.ones_like(yv)
    return u, v


def test_vorticity_is_the_curl_and_not_twice_it():
    nx, ny, h, omega = 20, 16, 0.1, 3.0
    u, v = solid_body_rotation(nx, ny, h, omega)
    w = fields.vorticity(u, v, h)
    inner = w[2:-2, 2:-2]
    assert np.allclose(inner, 2 * omega), inner[:2, :2]


def test_a_uniform_stream_has_no_vorticity():
    nx, ny, h = 12, 8, 0.25
    u = np.ones((nx + 1, ny))
    v = np.zeros((nx, ny + 1))
    assert np.allclose(fields.vorticity(u, v, h), 0.0)


def test_speed_is_the_magnitude_at_cell_centres():
    nx, ny = 6, 4
    u = np.full((nx + 1, ny), 3.0)
    v = np.full((nx, ny + 1), 4.0)
    assert np.allclose(fields.speed(u, v), 5.0)


class FakeSolver:
    def __init__(self, p, chi=None, h=0.1):
        self.p = p
        self.h = h
        self.nx, self.ny = p.shape
        self.u = np.zeros((self.nx + 1, self.ny))
        self.v = np.zeros((self.nx, self.ny + 1))
        if chi is not None:
            self.chi_c = chi


def test_the_image_is_y_up_in_the_world_and_y_down_on_screen():
    p = np.zeros((4, 3))
    p[0, 2] = 1.0
    img, _ = fields.image(FakeSolver(p), "pressure", fields.Range())
    assert img.shape == (3, 4, 3)
    top_left = img[0, 0]
    bottom_left = img[2, 0]
    assert not np.array_equal(top_left, bottom_left)
    paper = np.array([247, 247, 249])
    assert np.abs(top_left.astype(int) - paper).sum() > np.abs(bottom_left.astype(int) - paper).sum()


def test_the_range_ignores_what_is_inside_a_body():
    p = np.zeros((8, 8))
    p[0:2, 0:2] = 500.0
    p[5, 5] = 1.0
    chi = np.zeros((8, 8))
    chi[0:2, 0:2] = 1.0
    rng = fields.Range()
    fields.image(FakeSolver(p, chi), "pressure", rng)
    assert rng.value == pytest.approx(1.0)


def test_the_range_eases_rather_than_snapping():
    rng = fields.Range()
    first = rng.update(np.array([2.0]), None)
    assert first == pytest.approx(2.0), "the first frame has nothing to ease from"
    second = rng.update(np.array([12.0]), None)
    assert second == pytest.approx(2.0 + 0.15 * 10.0)


def test_a_body_cell_is_inked_by_how_solid_it_is():
    p = np.zeros((2, 1))
    chi = np.array([[0.0], [1.0]])
    img, _ = fields.image(FakeSolver(p, chi), "pressure", fields.Range())
    assert tuple(img[0, 1]) == (51, 51, 51), "a full cell is ink"
    assert tuple(img[0, 0]) != (51, 51, 51)


def test_the_diverging_map_puts_paper_at_zero():
    mid = fields.colourise(np.zeros(1), 1.0, diverging=True)[0]
    assert np.allclose(mid, [247, 247, 249])


def test_an_unknown_field_is_refused_rather_than_drawn_as_something_else():
    with pytest.raises(ValueError):
        fields.sample(FakeSolver(np.zeros((2, 2))), "enstrophy")
