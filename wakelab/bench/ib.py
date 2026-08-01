from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contract.contracts import Body, CaseSpec, Domain, Flow, Numerics, Time
from wakelab.solver import Solver

T_END = 20.0


def make(cells_per_d, eta=1e-4, iters=1, lx=12.0, ly=8.0):
    h = 1.0 / cells_per_d
    nx, ny = round(lx / h), round(ly / h)
    return CaseSpec(
        name="ib", kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=3.0, y=ny * h / 2, d=1.0),
        flow=Flow(re=20.0, u_inf=1.0),
        time=Time(t_end=T_END, t_stats_start=0.0),
        numerics=Numerics(eta=eta, penalty_iters=iters, trigger_amp=0.0),
    )


def run(spec):
    s = Solver(spec)
    fx = 0.0
    while s.t < T_END:
        fx, _ = s.step()
    deep = s.chi_u > 0.99
    leak = np.abs(s.u[deep])
    return leak.max(), leak.mean(), s.coefficients(fx, 0.0)[0]


if __name__ == "__main__":
    print(f"{'n/D':>5} {'eta':>7} {'iters':>6} {'leak_max':>9} {'leak_mean':>10} {'Cd':>8}")
    for n in (8, 16, 24):
        for eta, iters in [(1e-4, 1), (1e-6, 1), (1e-4, 2), (1e-4, 4), (1e-4, 8)]:
            mx, mn, cd = run(make(n, eta, iters))
            print(f"{n:>5} {eta:>7.0e} {iters:>6} {mx:>9.4f} {mn:>10.4f} {cd:>8.4f}")
