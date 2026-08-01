import numpy as np
import pytest

from wakelab.poisson import FastPoisson, laplacian

BCS = [
    (("neumann", "dirichlet"), ("neumann", "neumann")),
    (("neumann", "neumann"), ("neumann", "neumann")),
]


@pytest.mark.parametrize("xbc,ybc", BCS)
@pytest.mark.parametrize("nx,ny", [(8, 12), (32, 16), (64, 64)])
def test_transform_solver_inverts_the_operator(xbc, ybc, nx, ny):
    rng = np.random.default_rng(0)
    h = 1.0 / nx
    ps = FastPoisson(nx, ny, h, xbc, ybc)

    rhs = rng.standard_normal((nx, ny))
    if ps.singular:
        rhs -= rhs.mean()

    p = ps.solve(rhs)
    residual = laplacian(p, h, xbc, ybc) - rhs
    assert np.abs(residual).max() < 1e-10 * max(1.0, np.abs(rhs).max())


def test_all_neumann_solution_has_zero_mean():
    nx = ny = 16
    h = 1.0 / nx
    ps = FastPoisson(nx, ny, h, ("neumann", "neumann"), ("neumann", "neumann"))
    rhs = np.random.default_rng(1).standard_normal((nx, ny))
    rhs -= rhs.mean()
    assert abs(ps.solve(rhs).mean()) < 1e-12


def test_manufactured_solution_second_order():
    errs = []
    for n in (32, 64, 128):
        h = 1.0 / n
        x = (np.arange(n) + 0.5) * h
        X, Y = np.meshgrid(x, x, indexing="ij")
        exact = np.cos(np.pi * X) * np.cos(np.pi * Y)
        rhs = -2.0 * np.pi**2 * exact
        ps = FastPoisson(n, n, h, ("neumann", "neumann"), ("neumann", "neumann"))
        got = ps.solve(rhs - rhs.mean())
        errs.append(np.abs(got - (exact - exact.mean())).max())

    rate = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    assert min(rate) > 1.9, f"expected 2nd order, got {rate} from {errs}"
