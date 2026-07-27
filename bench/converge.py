from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contract.contracts import Body, CaseSpec, Domain, Flow, Numerics, Time
from wakelab import cases, refdata

RE = 100.0
T_END, T_STAT = 200.0, 120.0
OUT = Path(__file__).parent / "out"


def spec(cells_per_d, lx, ly, body_x, name):
    h = 1.0 / cells_per_d
    nx, ny = round(lx / h), round(ly / h)
    return CaseSpec(
        name=name,
        kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=body_x, y=ny * h / 2, d=1.0),
        flow=Flow(re=RE, u_inf=1.0, walls="slip"),
        time=Time(t_end=T_END, t_stats_start=T_STAT),
        numerics=Numerics(),
    )


def fit_extrapolation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    best = None
    for p in np.arange(0.5, 3.01, 0.01):
        A = np.stack([np.ones_like(x), x**p], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = np.abs(A @ coef - y).max()
        if best is None or resid < best[2]:
            best = (float(coef[0]), float(p), float(resid))
    return best


def report(label, xs, xlabel, results):
    rows = [(x, r) for x, r in zip(xs, results) if r.scalars.cd_mean is not None]
    print(f"\n== {label} ==")
    print(f"{xlabel:>10} {'Cd':>8} {'Cd_cv':>8} {'St':>8} {'Cl_rms':>8} "
          f"{'leak':>7} {'cyc':>5} {'wall/s':>7}  verdict")
    for x, r in rows:
        s = r.validity
        leak = next((c.measured for c in s.checks if c.id == "body_leakage"), float("nan"))
        cyc = next((c.measured for c in s.checks if c.id == "statistics"), None)
        print(f"{x:>10.4g} {r.scalars.cd_mean:>8.4f} {r.perf['cd_cv']:>8.4f} "
              f"{r.scalars.st or float('nan'):>8.4f} {r.scalars.cl_rms:>8.4f} "
              f"{leak:>7.4f} {cyc if cyc else 0:>5.1f} {r.perf['wall_s']:>7.0f}  {s.verdict}")
    return rows


def extrapolate(rows, key, xs_of):
    xs = [xs_of(x) for x, _ in rows]
    cd = [getattr(r.scalars, key) for _, r in rows]
    if len(xs) < 3 or any(c is None for c in cd):
        return None
    y0, p, resid = fit_extrapolation(xs, cd)
    print(f"   {key} -> {y0:.4f} as x->0   (order {p:.2f}, max fit residual {resid:.2e}, "
          f"finest {cd[np.argmin(xs)]:.4f}, GCI-ish {1.25*abs(cd[np.argmin(xs)]-y0):.4f})")
    return y0


def study_grid():
    ns = [12, 16, 24, 32]
    res = [cases.run(spec(n, 20.0, 12.0, 6.0, f"grid_n{n}"), sample_every=2) for n in ns]
    rows = report("grid, domain fixed at 20x12 d", ns, "cells/d", res)
    for k in ("cd_mean", "st"):
        extrapolate(rows, k, lambda n: 1.0 / n)
    return {f"grid_n{n}": r.to_dict() for n, r in zip(ns, res)}


def study_blockage():
    lys = [8.0, 12.0, 20.0, 32.0]
    res = [cases.run(spec(16, 20.0, ly, 6.0, f"block_ly{int(ly)}"), sample_every=2) for ly in lys]
    rows = report("blockage, 16 cells/d, lx=20 d", [1.0 / ly for ly in lys], "d/H", res)
    for k in ("cd_mean", "st"):
        extrapolate(rows, k, lambda b: b)
    return {f"block_ly{int(ly)}": r.to_dict() for ly, r in zip(lys, res)}


def study_length():
    lxs = [16.0, 20.0, 28.0, 40.0]
    res = [cases.run(spec(16, lx, 12.0, 6.0, f"len_lx{int(lx)}"), sample_every=2) for lx in lxs]
    report("wake length, 16 cells/d, ly=12 d, 6 d upstream", [lx - 6.0 for lx in lxs],
           "d downstr", res)
    return {f"len_lx{int(lx)}": r.to_dict() for lx, r in zip(lxs, res)}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(exist_ok=True)
    print(f"reference band for Re={RE:.0f}: Cd {refdata.CYLINDER[100]['cd']}, "
          f"St {refdata.CYLINDER[100]['st']}")

    out = {}
    if which in ("grid", "all"):
        out |= study_grid()
    if which in ("blockage", "all"):
        out |= study_blockage()
    if which in ("length", "all"):
        out |= study_length()

    with open(OUT / f"converge_{which}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT / f'converge_{which}.json'}")
