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


P_SCAN = (0.5, 3.0)


def fit_extrapolation(x, y):
    """y = y0 + C x^p, railed means p stopped at a scan boundary"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    lo, hi = P_SCAN
    best = None
    for p in np.arange(lo, hi + 0.005, 0.01):
        A = np.stack([np.ones_like(x), x**p], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = np.abs(A @ coef - y).max()
        if best is None or resid < best[2]:
            best = (float(coef[0]), float(p), float(resid))
    y0, p, resid = best
    return y0, p, resid, not (lo + 0.02 < p < hi - 0.02)


def header(label, xlabel):
    print(f"\n== {label} ==")
    print(f"{xlabel:>10} {'Cd':>8} {'+-sem':>8} {'Cd_cv':>8} {'St':>8} {'Cl_rms':>8} "
          f"{'leak':>7} {'cyc':>5} {'wall/s':>7}  verdict", flush=True)


def row(x, r):
    if r.scalars.cd_mean is None:
        print(f"{x:>10.4g} {'no samples in the averaging window':>60}", flush=True)
        return None
    s = r.validity
    leak = next((c.measured for c in s.checks if c.id == "body_leakage"), float("nan"))
    cyc = next((c.measured for c in s.checks if c.id == "statistics"), None)
    print(f"{x:>10.4g} {r.scalars.cd_mean:>8.4f} {sem(r):>8.4f} {r.perf['cd_cv']:>8.4f} "
          f"{r.scalars.st or float('nan'):>8.4f} {r.scalars.cl_rms:>8.4f} "
          f"{leak:>7.4f} {cyc if cyc else 0:>5.1f} {r.perf['wall_s']:>7.0f}  {s.verdict}",
          flush=True)
    return (x, r)


def report(label, xs, xlabel, results):
    header(label, xlabel)
    return [r for r in (row(x, res) for x, res in zip(xs, results)) if r]


def sem(r):
    cycles = next((c.measured for c in r.validity.checks if c.id == "statistics"), None)
    if not cycles or cycles < 1 or r.scalars.cd_rms is None:
        return float("nan")
    return r.scalars.cd_rms / np.sqrt(cycles)


def extrapolate(rows, key, xs_of):
    xs = [xs_of(x) for x, _ in rows]
    val = [getattr(r.scalars, key) for _, r in rows]
    if len(xs) < 3 or any(c is None for c in val):
        print(f"   {key} -> not enough usable points to extrapolate")
        return None
    y0, p, resid, railed = fit_extrapolation(xs, val)
    finest = val[int(np.argmin(xs))]
    warn = "  ORDER RAILED, fit not supported by the data" if railed else ""
    print(f"   {key} -> {y0:.4f} as x->0   (order {p:.2f}, max fit residual {resid:.2e}, "
          f"finest {finest:.4f}, GCI-ish {1.25*abs(finest-y0):.4f}){warn}")
    return y0


def sweep(label, xlabel, jobs, fit_x=None):
    header(label, xlabel)
    rows, saved = [], {}
    for x, key, sp in jobs:
        r = cases.run(sp, sample_every=2)
        saved[key] = r.to_dict() | {"spec": sp.to_dict()}
        got = row(x, r)
        if got:
            rows.append(got)
    if fit_x:
        for k in ("cd_mean", "st"):
            extrapolate(rows, k, fit_x)
    return saved


def study_grid(ns=(12, 16, 24, 32)):
    return sweep("grid, domain fixed at 20x12 d", "cells/d",
                 [(n, f"grid_n{n}", spec(n, 20.0, 12.0, 6.0, f"grid_n{n}")) for n in ns],
                 lambda n: 1.0 / n)


def study_blockage():
    lys = [8.0, 12.0, 20.0, 32.0]
    return sweep("blockage, 16 cells/d, lx=20 d", "d/H",
                 [(1.0 / ly, f"block_ly{int(ly)}",
                   spec(16, 20.0, ly, 6.0, f"block_ly{int(ly)}")) for ly in lys],
                 lambda b: b)


def study_length():
    lxs = [16.0, 20.0, 28.0, 40.0]
    return sweep("wake length, 16 cells/d, ly=12 d, 6 d upstream", "d downstr",
                 [(lx - 6.0, f"len_lx{int(lx)}",
                   spec(16, lx, 12.0, 6.0, f"len_lx{int(lx)}")) for lx in lxs])


class Replayed:
    def __init__(self, d):
        self.scalars = type("S", (), d["scalars"])()
        checks = [type("C", (), c)() for c in d["validity"]["checks"]]
        self.validity = type("V", (), {"verdict": d["validity"]["verdict"], "checks": checks})()
        self.perf = d["perf"]


def replay(path):
    with open(path, encoding="utf-8") as f:
        saved = {k: Replayed(v) for k, v in json.load(f).items()}

    groups = [
        ("grid, domain fixed at 20x12 d", "grid_n", "cells/d", lambda k: float(k), lambda n: 1.0 / n),
        ("blockage, 16 cells/d, lx=20 d", "block_ly", "d/H", lambda k: 1.0 / float(k), lambda b: b),
        ("wake length, 16 cells/d, ly=12 d", "len_lx", "d downstr", lambda k: float(k) - 6.0, None),
    ]
    for label, prefix, xlabel, to_x, to_fit in groups:
        picked = [(to_x(k[len(prefix):]), r) for k, r in saved.items() if k.startswith(prefix)]
        if not picked:
            continue
        picked.sort()
        rows = report(label, [x for x, _ in picked], xlabel, [r for _, r in picked])
        if to_fit:
            for key in ("cd_mean", "st"):
                extrapolate(rows, key, to_fit)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "replay":
        replay(sys.argv[2])
        raise SystemExit(0)
    OUT.mkdir(exist_ok=True)
    print(f"reference band for Re={RE:.0f}: Cd {refdata.CYLINDER[100]['cd']}, "
          f"St {refdata.CYLINDER[100]['st']}")

    out = {}
    if which in ("grid", "all"):
        ns = [int(n) for n in sys.argv[2].split(",")] if len(sys.argv) > 2 else (12, 16, 24, 32)
        out |= study_grid(ns)
    if which in ("blockage", "all"):
        out |= study_blockage()
    if which in ("length", "all"):
        out |= study_length()

    with open(OUT / f"converge_{which}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {OUT / f'converge_{which}.json'}")
