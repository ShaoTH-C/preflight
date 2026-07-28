from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contract.contracts import Body, CaseSpec, Domain, Flow, Numerics, Time
from wakelab import analysis, cases

URL = "http://localhost:5177/verify.html"
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / "out"

CELLS_PER_D, LX, LY = 8, 26.0, 10.0
T_STATS, T_END = 40.0, 110.0
SWEEPS = (8, 16, 32, 128)
SAMPLE_EVERY = 4


def spec() -> CaseSpec:
    h = 1.0 / CELLS_PER_D
    nx, ny = round(LX / h), round(LY / h)
    return CaseSpec(
        name="pressure_residual",
        kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=8.0, y=ny * h / 2, d=1.0),
        flow=Flow(re=100.0, u_inf=1.0, walls="slip"),
        time=Time(t_end=T_END, t_stats_start=T_STATS, cfl_target=0.5),
        numerics=Numerics(),
    )


def windowed(t, cd, cl):
    t, cd, cl = np.asarray(t), np.asarray(cd), np.asarray(cl)
    m = t >= T_STATS
    if m.sum() < 64:
        return None
    st, frac = analysis.strouhal(t[m], cl[m])
    return {
        "cd": float(cd[m].mean()),
        "cl_rms": float(cl[m].std()),
        "st": st,
        "peak_fraction": frac,
        "cycles": analysis.cycles_in_window(t[m], st),
    }


def run_web(sp: CaseSpec, steps: int, sweeps: int):
    expr = (
        "(async()=>{const m=await import('/src/pressure.ts');"
        f"return await m.run({json.dumps(sp.to_dict())},{steps},{sweeps},{SAMPLE_EVERY});"
        "})()"
    )
    out = subprocess.run(["node", "tools/headless.mjs", URL, expr],
                         cwd=ROOT / "web", capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout)
        print(out.stderr, file=sys.stderr)
        raise SystemExit(f"headless run failed at {sweeps} sweeps")
    return json.loads(out.stdout)


def run_python(sp: CaseSpec):
    t0 = time.time()
    r = cases.run(sp, sample_every=SAMPLE_EVERY)
    return {
        "cd": r.scalars.cd_mean,
        "cl_rms": r.scalars.cl_rms,
        "st": r.scalars.st,
        "peak_fraction": None,
        "cycles": next((c.measured for c in r.validity.checks
                        if c.id == "statistics"), None),
        "residual": float(np.max(r.series.div_max)),
        "wall_s": time.time() - t0,
    }


def rel(a, b):
    if a is None or b is None or b == 0:
        return float("nan")
    return abs(a - b) / abs(b)


if __name__ == "__main__":
    sweeps = [int(a) for a in sys.argv[1:]] or list(SWEEPS)
    sp = spec()
    steps = round(T_END / (sp.time.cfl_target * sp.domain.h / 2.0))
    print(f"Re={sp.flow.re:.0f}, {CELLS_PER_D} cells/d, {LX:.0f}x{LY:.0f} d, "
          f"{sp.domain.nx}x{sp.domain.ny} cells, {steps} steps to t={T_END:.0f}, "
          f"stats from t={T_STATS:.0f}")

    print("\npython, direct pressure solve (the reference):", flush=True)
    ref = run_python(sp)
    if ref["st"] is None or ref["cd"] is None:
        raise SystemExit("the reference run did not shed; nothing to calibrate against")
    print(f"   residual {ref['residual']:.2e}   Cd {ref['cd']:.4f}   "
          f"St {ref['st']:.4f}   Cl_rms {ref['cl_rms']:.4f}   "
          f"{ref['cycles'] or float('nan'):.1f} cycles   {ref['wall_s']:.0f}s", flush=True)

    print(f"\n{'sweeps':>7} {'residual':>10} {'Cd':>8} {'dCd':>8} {'St':>8} {'dSt':>8} "
          f"{'Cl_rms':>8} {'dCl_rms':>9} {'cyc':>5} {'wall/s':>7}")
    rows = []
    for n in sweeps:
        web = run_web(sp, steps, n)
        got = windowed(web["t"], web["cd"], web["cl"])
        if web.get("diverged") or got is None:
            print(f"{n:>7} {web['max_div']:>10.2e} {'diverged':>8}", flush=True)
            continue
        rows.append((n, web["max_div"], got))
        print(f"{n:>7} {web['max_div']:>10.2e} {got['cd']:>8.4f} "
              f"{rel(got['cd'], ref['cd']):>8.2%} {got['st']:>8.4f} "
              f"{rel(got['st'], ref['st']):>8.2%} {got['cl_rms']:>8.4f} "
              f"{rel(got['cl_rms'], ref['cl_rms']):>9.2%} {got['cycles']:>5.1f} "
              f"{web['wall_ms'] / 1000:>7.0f}", flush=True)

    if rows:
        span = max(r[1] for r in rows) / min(r[1] for r in rows)
        worst = max(rel(r[2]["cd"], ref["cd"]) for r in rows)
        print(f"\nresidual spans {span:.0f}x across the budgets tried, "
              f"{max(r[1] for r in rows) / ref['residual']:.0e}x against the direct solve")
        print(f"worst Cd error over that range: {worst:.2%}")
        print("for scale: 8 -> 12 cells/d moves Cd by 4.7%, the statistics SEM is "
              "0.07%, penalty_iters=4 leaves 0.22%")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "pressure_residual.json", "w", encoding="utf-8") as f:
        json.dump({"spec": sp.to_dict(),
                   "reference": ref,
                   "rows": [{"sweeps": n, "residual": d, **g} for n, d, g in rows]},
                  f, indent=1)
