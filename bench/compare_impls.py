from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contract.contracts import Body, CaseSpec, Domain, Flow, Numerics, Time
from wakelab.solver import Solver

URL = "http://localhost:5177/verify.html"
SWEEPS = 400


def small_case(cells_per_d=6, lx=12.0, ly=8.0):
    h = 1.0 / cells_per_d
    nx, ny = round(lx / h), round(ly / h)
    return CaseSpec(
        name="xcheck",
        kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=3.0, y=ny * h / 2, d=1.0),
        flow=Flow(re=40.0, u_inf=1.0, walls="slip"),
        time=Time(t_end=10.0, t_stats_start=0.0),
        numerics=Numerics(),
    )


def two_body_case(cells_per_d=6, lx=12.0, ly=8.0):
    h = 1.0 / cells_per_d
    nx, ny = round(lx / h), round(ly / h)
    return CaseSpec(
        name="xcheck2",
        kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=3.0, y=ny * h / 2, d=1.0),
        extra=[Body(kind="circle", x=6.5, y=ny * h / 2, d=0.5)],
        flow=Flow(re=40.0, u_inf=1.0, walls="slip"),
        time=Time(t_end=10.0, t_stats_start=0.0),
        numerics=Numerics(),
    )


def evaluate(expr: str):
    out = subprocess.run(
        ["node", "tools/headless.mjs", URL, expr],
        cwd=ROOT / "web", capture_output=True, text=True,
    )
    if out.returncode != 0:
        print(out.stdout)
        print(out.stderr, file=sys.stderr)
        raise SystemExit("headless run failed")
    return json.loads(out.stdout)


def run_web(spec: CaseSpec, steps: int, sweeps: int = SWEEPS):
    # no warmup sweeps, python does not stage its solve
    return evaluate(
        "(async()=>{"
        "const m = await import('/src/solver/gpu.ts');"
        f"const s = await m.GpuSolver.create({json.dumps(spec.to_dict())},{steps});"
        f"s.sorSweeps={sweeps}; s.sorWarmup={sweeps};"
        f"const h = await s.run({steps});"
        "const f = await Promise.all([s.field('u'), s.field('v'), s.field('p')]);"
        "return {errors: s.errors, dt: s.dt, t: s.t, steps: s.steps,"
        " max_div: await s.maxDivergence(), fx: h.map(x=>x.fx),"
        " u: Array.from(f[0]), v: Array.from(f[1]), p: Array.from(f[2])};"
        "})()"
    )


def run_web_bodies(spec: CaseSpec, steps: int, sweeps: int = SWEEPS):
    return evaluate(
        "(async()=>{"
        "const m = await import('/src/solver/gpu.ts');"
        f"const s = await m.GpuSolver.create({json.dumps(spec.to_dict())},{steps});"
        f"s.sorSweeps={sweeps}; s.sorWarmup={sweeps};"
        f"const h = await s.run({steps});"
        "return {errors: s.errors, hRefBody: s.hRefBody,"
        " fx: h.map(x=>x.fx), fxBody: h.map(x=>x.fxBody),"
        " fyBody: h.map(x=>x.fyBody)};"
        "})()"
    )


# About 3x what two_body_case measures at 400 sweeps
TOL_LAST = 2e-5
TOL_SETTLED = 2e-4
SETTLED_FROM = 5  # steps, leaves the impulsive start out


def bodies_report(steps: int) -> bool:
    spec = two_body_case()
    nb = len(spec.bodies)
    print(f"\nthe force split over {nb} bodies, {spec.domain.nx}x{spec.domain.ny}, "
          f"{steps} steps, {SWEEPS} sweeps")

    s = Solver(spec)
    py, py_total = [], []
    for _ in range(steps):
        py_total.append(s.step()[0])
        py.append(list(s.fx_body))
    py = np.asarray(py)

    web = run_web_bodies(spec, steps)
    for e in web.get("errors", []):
        print(f"  gpu error: {e}")
    got = np.asarray(web["fxBody"], dtype=np.float64)

    print(f"  h_ref  py {s.h_ref_body}   web {web['hRefBody']}")
    print(f"\n  {'body':>4} {'py fx':>13} {'web fx':>13} {'rel last':>10} "
          f"{'rel settled':>12}")
    worst_last = worst_settled = 0.0
    for b in range(nb):
        last = abs(got[-1, b] - py[-1, b]) / abs(py[-1, b])
        settled = float(np.abs((got[SETTLED_FROM:, b] - py[SETTLED_FROM:, b])
                               / py[SETTLED_FROM:, b]).max())
        worst_last, worst_settled = max(worst_last, last), max(worst_settled, settled)
        print(f"  {b:>4} {py[-1, b]:>13.8f} {got[-1, b]:>13.8f} "
              f"{last:>10.2e} {settled:>12.2e}")

    print(f"\n  parts against the total, last step: "
          f"py {abs(py[-1].sum() - py_total[-1]) / abs(py_total[-1]):.2e}   "
          f"web {abs(got[-1].sum() - web['fx'][-1]) / abs(web['fx'][-1]):.2e}")
    print(f"  worst relative: last step {worst_last:.2e} (band {TOL_LAST:.0e}), "
          f"settled {worst_settled:.2e} (band {TOL_SETTLED:.0e})")

    ok = worst_last <= TOL_LAST and worst_settled <= TOL_SETTLED
    print("  " + ("within band" if ok else "OUT OF BAND: the two no longer agree "
                                           "on how the force divides"))
    return ok


def main(steps: int):
    spec = small_case()
    print(f"case {spec.domain.nx}x{spec.domain.ny}, {steps} steps")

    s = Solver(spec)
    fx = fy = 0.0
    hist = []
    for _ in range(steps):
        fx, fy = s.step()
        hist.append(fx)

    web = run_web(spec, steps)
    for e in web.get("errors", []):
        print(f"  gpu error: {e}")

    print(f"dt      py {s.dt:.9g}   web {web['dt']:.9g}   rel {abs(s.dt-web['dt'])/s.dt:.2e}")
    for name, mine in (("u", s.u), ("v", s.v), ("p", s.p)):
        theirs = np.asarray(web[name], dtype=np.float64).reshape(mine.shape)
        scale = max(np.abs(mine).max(), 1e-12)
        d = np.abs(mine - theirs)
        print(f"{name:>7} max|diff| {d.max():.3e}   rel {d.max()/scale:.2e}   "
              f"rms {np.sqrt((d**2).mean()):.3e}")

    fx_web = np.asarray(web["fx"])
    fx_py = np.asarray(hist)
    rel = np.abs(fx_web - fx_py) / max(abs(fx_py[-1]), 1e-12)
    print(f"     fx max rel {rel.max():.2e}   last py {fx_py[-1]:.6f} web {fx_web[-1]:.6f}")
    print(f"    div py {s.max_div:.2e}   web {web['max_div']:.2e}  ({SWEEPS} SOR sweeps)")

    print("\nwhat the SOR budget buys (python is a direct solve, so it is the target).")
    print("'fx last' is the settled force, 'fx worst' is the peak over the run, which lands")
    print("in the impulsive start. The iterative solve is cheap once the flow settles and")
    print("expensive during the transient, so an averaging window that clips the transient")
    print("inherits an error the field never shows.")
    print(f"{'sweeps':>7} {'max|div|':>10} {'fx last':>10} {'fx worst':>10} {'u rel err':>10}")
    for sweeps in (4, 8, 16, 32, 64, 128, 400):
        w = run_web(spec, steps, sweeps)
        fw = np.asarray(w["fx"], dtype=np.float64)
        uw = np.asarray(w["u"], dtype=np.float64).reshape(s.u.shape)
        div = w["max_div"]
        if div is None or not np.isfinite(uw).all():
            print(f"{sweeps:>7} {'diverged':>10} {'-':>10} {'-':>10} {'-':>10}")
            continue
        print(f"{sweeps:>7} {div:>10.2e} "
              f"{abs(fw[-1] - fx_py[-1]) / abs(fx_py[-1]):>10.2e} "
              f"{np.abs(fw - fx_py).max() / abs(fx_py[-1]):>10.2e} "
              f"{np.abs(uw - s.u).max() / np.abs(s.u).max():>10.2e}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--bodies"]
    n = int(args[0]) if args else 20
    if "--bodies" not in sys.argv:
        main(n)
    raise SystemExit(0 if bodies_report(n) else 1)
