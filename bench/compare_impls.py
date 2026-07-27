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


def run_web(spec: CaseSpec, steps: int, sweeps: int = SWEEPS):
    expr = (
        "(async()=>{return await window.wakelab.run("
        f"{json.dumps(spec.to_dict())},{steps},{sweeps}"
        ");})()"
    )
    out = subprocess.run(
        ["node", "tools/headless.mjs", URL, expr],
        cwd=ROOT / "web", capture_output=True, text=True,
    )
    if out.returncode != 0:
        print(out.stdout)
        print(out.stderr, file=sys.stderr)
        raise SystemExit("headless run failed")
    return json.loads(out.stdout)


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
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
