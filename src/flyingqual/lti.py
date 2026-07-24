from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig, inv


@dataclass(frozen=True)
class StateSpace:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray | None = None
    D: np.ndarray | None = None
    state_names: tuple[str, ...] = ()
    input_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        A = np.atleast_2d(np.asarray(self.A, float))
        if A.shape[0] != A.shape[1]:
            raise ValueError(f"A must be square, got {A.shape}")
        B = np.asarray(self.B, float)
        B = B.reshape(A.shape[0], -1) if B.size else np.zeros((A.shape[0], 0))
        if B.shape[0] != A.shape[0]:
            raise ValueError(f"B has {B.shape[0]} rows, A has {A.shape[0]}")
        C = np.eye(A.shape[0]) if self.C is None else np.atleast_2d(np.asarray(self.C, float))
        if C.shape[1] != A.shape[0]:
            raise ValueError(f"C has {C.shape[1]} columns, A has {A.shape[0]} states")
        D = np.zeros((C.shape[0], B.shape[1])) if self.D is None else \
            np.atleast_2d(np.asarray(self.D, float))
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "B", B)
        object.__setattr__(self, "C", C)
        object.__setattr__(self, "D", D)

    @property
    def n_states(self) -> int:
        return self.A.shape[0]

    @property
    def n_inputs(self) -> int:
        return self.B.shape[1]

    @property
    def n_outputs(self) -> int:
        return self.C.shape[0]

    def eig(self) -> np.ndarray:
        w = np.linalg.eigvals(self.A)
        return w[np.lexsort((w.imag, w.real))]

    _MODAL_MIN_POINTS = 8
    # above this the residue form loses digits
    _MODAL_MAX_COND = 1e8

    def freqresp(self, s: complex | np.ndarray, i_out: int = 0, i_in: int = 0) -> np.ndarray:
        s = np.atleast_1d(np.asarray(s, complex))
        d = self.D[i_out, i_in]
        if s.size >= self._MODAL_MIN_POINTS:
            lam, V = np.linalg.eig(self.A)
            if np.linalg.cond(V) < self._MODAL_MAX_COND:
                r = (self.C[i_out].astype(complex) @ V) * np.linalg.solve(
                    V, self.B[:, i_in].astype(complex))
                flat = s.ravel()[:, None] - lam[None, :]
                return ((r[None, :] / flat).sum(axis=1) + d).reshape(s.shape)

        n = self.n_states
        out = np.empty(s.shape, complex)
        for k, sk in enumerate(s.ravel()):
            x = np.linalg.solve(sk * np.eye(n) - self.A, self.B[:, i_in])
            out.flat[k] = self.C[i_out] @ x + d
        return out

    def bode(self, w_rad_s: np.ndarray, i_out: int = 0, i_in: int = 0):
        g = self.freqresp(1j * np.asarray(w_rad_s, float), i_out, i_in)
        return np.abs(g), np.unwrap(np.angle(g))

    def similarity_transform(self, T: np.ndarray) -> StateSpace:
        T = np.asarray(T, float)
        Ti = inv(T)
        return StateSpace(T @ self.A @ Ti, T @ self.B, self.C @ Ti, self.D)

    def transfer_function(self, i_out: int = 0, i_in: int = 0) -> tuple[np.ndarray, np.ndarray]:
        # num = det(sI - A + BC) - det(sI - A)
        A, B, C = self.A, self.B[:, [i_in]], self.C[[i_out]]
        d = float(self.D[i_out, i_in])
        den = np.poly(A)
        num = np.poly(A - B @ C) - den
        num = num + d * den
        return np.trim_zeros(num, "f") if np.any(num) else np.array([0.0]), den

    def is_stable(self, tol: float = 0.0) -> bool:
        return bool(np.all(self.eig().real < -tol))


@dataclass(frozen=True)
class Mode:
    eigenvalue: complex
    name: str = ""

    @property
    def is_oscillatory(self) -> bool:
        return abs(self.eigenvalue.imag) > 1e-9

    @property
    def wn_rad_s(self) -> float:
        return float(abs(self.eigenvalue))

    @property
    def zeta(self) -> float:
        wn = self.wn_rad_s
        return float(-self.eigenvalue.real / wn) if wn > 1e-12 else float("nan")

    @property
    def period_s(self) -> float:
        wd = abs(self.eigenvalue.imag)
        return float(2 * np.pi / wd) if wd > 1e-12 else float("inf")

    @property
    def time_to_half_s(self) -> float:
        sr = self.eigenvalue.real
        return float(np.log(2) / -sr) if abs(sr) > 1e-12 else float("inf")

    @property
    def time_to_double_s(self) -> float:
        sr = self.eigenvalue.real
        if sr <= 1e-12:
            return float("inf")
        return float(np.log(2) / sr)

    def __repr__(self) -> str:
        if self.is_oscillatory:
            return (f"Mode({self.name or 'osc'}: wn={self.wn_rad_s:.4f} rad/s, "
                    f"zeta={self.zeta:.4f}, lambda={self.eigenvalue:.5f})")
        return f"Mode({self.name or 'real'}: lambda={self.eigenvalue.real:.5f})"


def pair_eigenvalues(w: np.ndarray, tol: float = 1e-9) -> list[Mode]:
    # sorting mispairs two modes with close real parts
    remaining = list(np.asarray(w, complex))
    modes: list[Mode] = []
    while remaining:
        lam = remaining.pop(0)
        if abs(lam.imag) <= tol:
            modes.append(Mode(complex(lam.real, 0.0)))
            continue
        want = np.conj(lam)
        if remaining:
            j = int(np.argmin([abs(r - want) for r in remaining]))
            if abs(remaining[j] - want) < 1e-6 * max(1.0, abs(lam)):
                remaining.pop(j)
        modes.append(Mode(lam if lam.imag > 0 else np.conj(lam)))
    return modes


def damping_ratio(lam: complex) -> float:
    return Mode(complex(lam)).zeta


def natural_frequency(lam: complex) -> float:
    return Mode(complex(lam)).wn_rad_s


def zeros_of(sys: StateSpace, i_out: int = 0, i_in: int = 0) -> np.ndarray:
    # Rosenbrock pencil, rooting the numerator is far less accurate
    A, B, C, D = sys.A, sys.B[:, [i_in]], sys.C[[i_out]], sys.D[[i_out], [i_in]]
    n = A.shape[0]
    M = np.block([[A, B], [C, np.atleast_2d(D)]])
    N = np.zeros_like(M)
    N[:n, :n] = np.eye(n)
    w = eig(M, N, right=False)
    return np.sort_complex(w[np.isfinite(w)])
