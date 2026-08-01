from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contract.contracts import CaseSpec, Domain, Flow, Time
from wakelab import refdata
from wakelab.solver import Solver

STEADY_TOL = 1e-6


def run(re: float, n: int, t_max: float = 200.0, quiet: bool = False):
    spec = CaseSpec(
        name=f"cavity_re{int(re)}_n{n}",
        kind="cavity",
        domain=Domain(lx=1.0, ly=1.0, nx=n, ny=n),
        flow=Flow(re=re, u_inf=1.0),
        time=Time(t_end=t_max, t_stats_start=0.0),
    )
    s = Solver(spec)
    t0 = time.time()
    prev = s.u.copy()
    rate = np.inf
    while s.t < t_max:
        s.step()
        if s.step_count % 200 == 0:
            rate = np.abs(s.u - prev).max() / (200 * s.dt)
            prev = s.u.copy()
            if rate < STEADY_TOL:
                break
            if not quiet and s.step_count % 4000 == 0:
                print(f"    t={s.t:6.1f} dudt={rate:.2e} div={s.max_div:.2e}")
    return s, time.time() - t0, rate


def deviations(s: Solver, re: int):
    x, y, u_vert, v_horz = s.centreline_profiles()
    du = np.abs(np.interp(refdata.GHIA_Y, y, u_vert) - refdata.GHIA_U[re])
    dv = np.abs(np.interp(refdata.GHIA_X, x, v_horz) - refdata.GHIA_V[re])

    keep_u = np.array([(re, round(yy, 4)) not in refdata.SUSPECT_U for yy in refdata.GHIA_Y])
    keep_v = np.array([(re, round(xx, 4)) not in refdata.SUSPECT_V for xx in refdata.GHIA_X])
    keep_u[[0, -1]] = keep_v[[0, -1]] = False
    return du, dv, keep_u, keep_v


def compare(s: Solver, re: int):
    du, dv, ku, kv = deviations(s, re)
    return (du[ku].max(), dv[kv].max(),
            np.sqrt((du[ku] ** 2).mean()), np.sqrt((dv[kv] ** 2).mean()))


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["100:64", "100:128", "400:128"]
    print(f"{'case':>14} {'steps':>7} {'wall/s':>7} {'div':>9} "
          f"{'max|du|':>9} {'max|dv|':>9} {'rms u':>9} {'rms v':>9}")
    for job in jobs:
        re_s, n_s = job.split(":")
        re, n = int(re_s), int(n_s)
        s, wall, rate = run(re, n)
        mu, mv, ru, rv = compare(s, re)
        flag = "" if rate < STEADY_TOL else "  NOT-STEADY"
        masked = [f"{x:.4f}" for r, x in refdata.SUSPECT_V if r == re]
        if masked:
            flag += f"  (v station {','.join(masked)} masked)"
        print(f"{f're{re}/n{n}':>14} {s.step_count:>7} {wall:>7.1f} {s.max_div:>9.1e} "
              f"{mu:>9.4f} {mv:>9.4f} {ru:>9.4f} {rv:>9.4f}{flag}")
