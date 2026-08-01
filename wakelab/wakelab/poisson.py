from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct

BC = tuple[str, str]  # (low side, high side), each "neumann" or "dirichlet"


def _modes(n: int, h: float, bc: BC):
    # Dirichlet sits on the face, ghost = -interior
    k = np.arange(n)
    if bc == ("neumann", "neumann"):
        t, theta = 2, k * np.pi / n
    elif bc == ("neumann", "dirichlet"):
        t, theta = 4, (k + 0.5) * np.pi / n
    else:
        raise ValueError(f"unsupported pressure bc {bc}")
    return t, -4.0 * np.sin(theta / 2.0) ** 2 / h**2


class FastPoisson:
    def __init__(self, nx: int, ny: int, h: float, xbc: BC, ybc: BC):
        self.tx, lam_x = _modes(nx, h, xbc)
        self.ty, lam_y = _modes(ny, h, ybc)

        lam = lam_x[:, None] + lam_y[None, :]
        self.singular = xbc[1] == "neumann" and ybc[1] == "neumann"
        if self.singular:
            lam[0, 0] = 1.0  # placeholder, zeroed below
        self.inv_lam = 1.0 / lam
        if self.singular:
            self.inv_lam[0, 0] = 0.0  # pressure is only defined up to a constant

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        r = dct(rhs, type=self.tx, axis=0, norm="ortho")
        r = dct(r, type=self.ty, axis=1, norm="ortho")
        r *= self.inv_lam
        p = idct(r, type=self.ty, axis=1, norm="ortho")
        return idct(p, type=self.tx, axis=0, norm="ortho")


def laplacian(p: np.ndarray, h: float, xbc: BC, ybc: BC) -> np.ndarray:
    # only the tests use this
    def ghost(side_is_neumann, face):
        return face if side_is_neumann else -face

    left = np.empty_like(p)
    left[1:, :] = p[:-1, :]
    left[0, :] = ghost(xbc[0] == "neumann", p[0, :])

    right = np.empty_like(p)
    right[:-1, :] = p[1:, :]
    right[-1, :] = ghost(xbc[1] == "neumann", p[-1, :])

    down = np.empty_like(p)
    down[:, 1:] = p[:, :-1]
    down[:, 0] = ghost(ybc[0] == "neumann", p[:, 0])

    up = np.empty_like(p)
    up[:, :-1] = p[:, 1:]
    up[:, -1] = ghost(ybc[1] == "neumann", p[:, -1])

    return (left + right + down + up - 4.0 * p) / h**2
