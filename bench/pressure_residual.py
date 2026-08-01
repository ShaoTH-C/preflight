# Needs Chrome and npm run dev -- --port 5177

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


SWEEP_GRIDS = (6, 8, 12)
SWEEP_SOR = (8, 12, 16, 24, 32, 48)
SWEEP_ITERS = (1, 2, 4)
SWEEP_T_END, SWEEP_T_STATS = 60.0, 40.0
BATCH = 128  # also the leak sampling interval


def spec_at(cells_per_d: int, penalty_iters: int, t_end: float, t_stats: float,
            lx: float = LX, ly: float = LY) -> CaseSpec:
    h = 1.0 / cells_per_d
    nx, ny = round(lx / h), round(ly / h)
    return CaseSpec(
        name=f"sweep_{cells_per_d}_{penalty_iters}",
        kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=8.0, y=ny * h / 2, d=1.0),
        flow=Flow(re=100.0, u_inf=1.0, walls="slip"),
        time=Time(t_end=t_end, t_stats_start=t_stats, cfl_target=0.5),
        numerics=Numerics(penalty_iters=penalty_iters),
    )


def step_count(sp: CaseSpec, t_end: float) -> int:
    # same dt rule as pickDt in web/src/solver/gpu.ts
    h = sp.domain.h
    nu = sp.flow.u_inf * 1.0 / sp.flow.re
    dt = min(sp.time.cfl_target * h / (2 * sp.flow.u_inf), 0.1 * h * h / nu)
    return round(t_end / dt)


DRIVER = """(async()=>{
const G = await import('/src/solver/gpu.ts');
const S = await import('/src/geometry/shapes.ts');
const jobs = %s;
const out = [];
for (const job of jobs) {
  const sp = job.spec, nx = sp.domain.nx, ny = sp.domain.ny;
  const h = sp.domain.lx / nx;
  const chiU = S.volumeFraction([sp.body], S.axis(nx+1,h,true), S.axis(ny,h,false), h);
  const chiV = S.volumeFraction([sp.body], S.axis(nx,h,false), S.axis(ny+1,h,true), h);
  // "young" rather than a number: the formula belongs to the solver module, so
  // this side never grows a second copy of it to drift against
  const om = job.omega === 'young' ? G.sorOmega(nx, ny) : job.omega;
  const s = await G.GpuSolver.create(sp, %d, om);
  s.sorSweeps = job.sweeps;
  s.sorWarmup = job.warmup === undefined ? null : job.warmup;
  let solveMs = 0, done = 0, maxDiv = 0, leakMax = 0, leakMean = 0, bad = null;
  const t = [], cd = [], cl = [];
  while (done < job.steps && !bad) {
    const n = Math.min(%d, job.steps - done);
    const t0 = performance.now();
    const hist = await s.run(n);
    solveMs += performance.now() - t0;
    maxDiv = Math.max(maxDiv, await s.maxDivergence());
    for (let i = 0; i < hist.length; i++) {
      const c = s.coefficients(hist[i].fx, hist[i].fy);
      if (!Number.isFinite(c[0]) || !Number.isFinite(c[1])) {
        bad = {step: done + i, t: hist[i].t}; break;
      }
      if ((done + i) %% job.every === 0) { t.push(hist[i].t); cd.push(c[0]); cl.push(c[1]); }
    }
    done += hist.length;
    const uv = await Promise.all([s.field('u'), s.field('v')]);
    let mx = 0, sum = 0, cnt = 0;
    for (let k = 0; k < uv[0].length; k++) if (chiU[k] > 0.5) {
      const a = Math.abs(uv[0][k]); if (a > mx) mx = a; sum += a; cnt++;
    }
    for (let k = 0; k < uv[1].length; k++) if (chiV[k] > 0.5) {
      const a = Math.abs(uv[1][k]); if (a > mx) mx = a; sum += a; cnt++;
    }
    leakMax = Math.max(leakMax, mx);
    leakMean = Math.max(leakMean, cnt ? sum / cnt : 0);
    if (s.errors.length) break;
  }
  out.push({cells: job.cells, sweeps: job.sweeps, iters: job.iters,
            warmup: s.sorWarmup === null ? job.sweeps : s.sorWarmup,
            omega: s.omega,
            adapter: s.adapterName, errors: s.errors, dt: s.dt, steps: s.steps,
            solve_ms: solveMs, max_div: maxDiv, diverged: bad,
            leak_max: leakMax / sp.flow.u_inf, leak_mean: leakMean / sp.flow.u_inf,
            t: t, cd: cd, cl: cl});
  s.destroy();
}
return out;})()"""


def run_jobs(jobs: list[dict]):
    expr = DRIVER % (json.dumps(jobs), BATCH, BATCH)
    out = subprocess.run(["node", "tools/headless.mjs", URL, expr],
                         cwd=ROOT / "web", capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout)
        print(out.stderr, file=sys.stderr)
        raise SystemExit("headless run failed")
    return json.loads(out.stdout)


# The first runs of a browser session are up to twice as fast
WARMUP_RUNS = 3


def run_timed(jobs: list[dict]) -> list[dict]:
    warm = [{**jobs[0], "steps": min(jobs[0]["steps"], 4 * BATCH)}
            for _ in range(WARMUP_RUNS)]
    rows = run_jobs(warm + jobs + list(reversed(jobs)))[WARMUP_RUNS:]
    n = len(jobs)
    forward, backward = rows[:n], list(reversed(rows[n:]))
    for a, b in zip(forward, backward):
        ra, rb = (r["steps"] / (r["solve_ms"] / 1000) for r in (a, b))
        rate = 0.5 * (ra + rb)
        a["rate_spread"] = abs(ra - rb) / rate
        a["solve_ms"] = 1000 * a["steps"] / rate
    return forward


def digest(row, t_stats):
    t = np.asarray(row["t"])
    m = t >= t_stats
    if row["diverged"] or m.sum() < 64:
        return None
    cd, cl = np.asarray(row["cd"])[m], np.asarray(row["cl"])[m]
    st, frac = analysis.strouhal(t[m], cl)
    return {
        "cd": float(cd.mean()), "cl_rms": float(cl.std()), "st": st,
        "peak_fraction": frac,
        "cycles": analysis.cycles_in_window(t[m], st) if st else None,
        "steps_per_s": row["steps"] / (row["solve_ms"] / 1000),
    }


def sweep():
    print(f"Re=100, {LX:.0f}x{LY:.0f} d, t_end={SWEEP_T_END:.0f}, "
          f"stats from t={SWEEP_T_STATS:.0f}")
    print(f"sorSweeps {SWEEP_SOR}  x  penalty_iters {SWEEP_ITERS}  x  "
          f"cells/d {SWEEP_GRIDS}")
    print("steps/s is solver time only, leak sampling excluded, and drift "
          "corrected (see\nrun_timed). Cd is compared against the richest config "
          "on the same grid (48\nsweeps, 4 iters), which is the only thing this "
          "window can support; --confirm\nsettles the absolute value.")

    OUT.mkdir(exist_ok=True)
    everything = []
    for cells in SWEEP_GRIDS:
        jobs = []
        for iters in SWEEP_ITERS:
            sp = spec_at(cells, iters, SWEEP_T_END, SWEEP_T_STATS)
            steps = step_count(sp, SWEEP_T_END)
            for n in SWEEP_SOR:
                jobs.append({"cells": cells, "sweeps": n, "iters": iters,
                             "steps": steps, "every": 4, "spec": sp.to_dict()})
        sp0 = spec_at(cells, 4, SWEEP_T_END, SWEEP_T_STATS)
        print(f"\n{'':->72}\n{cells} cells/d, {sp0.domain.nx}x{sp0.domain.ny}, "
              f"{jobs[0]['steps']} steps", flush=True)
        rows = run_timed(jobs)
        for r in rows:
            for e in r["errors"]:
                print(f"  gpu error ({r['sweeps']}/{r['iters']}): {e}")
        adapters = {r["adapter"] for r in rows}
        print(f"  adapter: {', '.join(sorted(adapters))}")

        got = {(r["sweeps"], r["iters"]): (r, digest(r, SWEEP_T_STATS)) for r in rows}
        ref = got[(max(SWEEP_SOR), max(SWEEP_ITERS))][1]
        print(f"\n  {'sor':>4} {'it':>3} {'steps/s':>8} {'rel cost':>9} "
              f"{'max|div|':>9} {'leak max':>9} {'leak mean':>9} {'Cd':>7} "
              f"{'dCd':>7} {'St':>7} {'cyc':>5}")
        base = got[(24, 4)][1]
        for iters in SWEEP_ITERS:
            for n in SWEEP_SOR:
                r, d = got[(n, iters)]
                if d is None:
                    print(f"  {n:>4} {iters:>3} {'diverged':>8}")
                    continue
                everything.append({"cells": cells, "sweeps": n, "iters": iters,
                                   "max_div": r["max_div"], "leak_max": r["leak_max"],
                                   "leak_mean": r["leak_mean"],
                                   "rate_spread": r["rate_spread"], **d})
                print(f"  {n:>4} {iters:>3} {d['steps_per_s']:>8.0f} "
                      f"{d['steps_per_s'] / base['steps_per_s']:>8.2f}x "
                      f"{r['max_div']:>9.2e} {r['leak_max']:>9.2e} "
                      f"{r['leak_mean']:>9.2e} {d['cd']:>7.4f} "
                      f"{rel(d['cd'], ref['cd']):>7.2%} {d['st'] or float('nan'):>7.4f} "
                      f"{d['cycles'] or float('nan'):>5.1f}", flush=True)

        with open(OUT / "sor_sweep.json", "w", encoding="utf-8") as f:
            json.dump({"t_end": SWEEP_T_END, "t_stats": SWEEP_T_STATS,
                       "adapter": sorted(adapters)[0], "rows": everything},
                      f, indent=1)
    print(f"\nwritten to {OUT / 'sor_sweep.json'}")


def confirm(shortlist):
    cells = 8
    print(f"Re=100, {cells} cells/d, t_end={T_END:.0f}, stats from t={T_STATS:.0f}")
    jobs = []
    for n, iters in shortlist:
        sp = spec_at(cells, iters, T_END, T_STATS)
        jobs.append({"cells": cells, "sweeps": n, "iters": iters,
                     "steps": step_count(sp, T_END), "every": SAMPLE_EVERY,
                     "spec": sp.to_dict()})
    print(f"{jobs[0]['steps']} steps per config, {len(jobs)} configs", flush=True)
    rows = run_timed(jobs)

    got = [(r, digest(r, T_STATS)) for r in rows]
    ref = next(d for r, d in got if (r["sweeps"], r["iters"]) == shortlist[0])
    print(f"\nadapter: {rows[0]['adapter']}")
    print(f"\n{'sor':>4} {'it':>3} {'steps/s':>8} {'speedup':>8} {'max|div|':>9} "
          f"{'leak max':>9} {'leak mean':>9} {'Cd':>8} {'dCd':>8} {'St':>7} "
          f"{'dSt':>7} {'Cl_rms':>7} {'cyc':>5}")
    out = []
    for r, d in got:
        if d is None:
            print(f"{r['sweeps']:>4} {r['iters']:>3} {'diverged':>8}")
            continue
        out.append({"sweeps": r["sweeps"], "iters": r["iters"],
                    "max_div": r["max_div"], "leak_max": r["leak_max"],
                    "leak_mean": r["leak_mean"], **d})
        print(f"{r['sweeps']:>4} {r['iters']:>3} {d['steps_per_s']:>8.0f} "
              f"{d['steps_per_s'] / ref['steps_per_s']:>7.2f}x {r['max_div']:>9.2e} "
              f"{r['leak_max']:>9.2e} {r['leak_mean']:>9.2e} {d['cd']:>8.4f} "
              f"{rel(d['cd'], ref['cd']):>8.2%} {d['st']:>7.4f} "
              f"{rel(d['st'], ref['st']):>7.2%} {d['cl_rms']:>7.4f} "
              f"{d['cycles']:>5.1f}", flush=True)

    OUT.mkdir(exist_ok=True)
    with open(OUT / "sor_confirm.json", "w", encoding="utf-8") as f:
        json.dump({"cells_per_d": cells, "t_end": T_END, "t_stats": T_STATS,
                   "adapter": rows[0]["adapter"], "reference": list(shortlist[0]),
                   "rows": out}, f, indent=1)
    print(f"\nwritten to {OUT / 'sor_confirm.json'}")


CONFIRM_SHORTLIST = ((24, 4), (16, 4), (24, 2), (16, 2), (12, 2), (8, 2), (16, 1), (8, 1))

# None is the solver's own omega
OMEGA_TRIALS = (1.70, 1.80, 1.85, 1.88, 1.90, 1.92, 1.94, None)


def omega_scan(cells_per_d, sweeps=32, warmup=8):
    sp = spec_at(cells_per_d, 4, SWEEP_T_END, SWEEP_T_STATS)
    steps = step_count(sp, SWEEP_T_END)
    print(f"Re=100, {cells_per_d} cells/d, {sp.domain.nx}x{sp.domain.ny}, "
          f"penalty_iters=4, warmup={warmup}, final={sweeps}, {steps} steps")
    print("the budget is fixed, so max|div| is what omega buys. 'own' is the "
          "value the\nsolver picks for this grid by itself.")

    jobs = [{"cells": cells_per_d, "sweeps": sweeps, "iters": 4, "warmup": warmup,
             "steps": steps, "every": 4, "spec": sp.to_dict(),
             **({} if w is None else {"omega": w})}
            for w in OMEGA_TRIALS]
    rows = run_timed(jobs)
    for r in rows:
        for e in r["errors"]:
            print(f"  gpu error (omega {r['omega']}): {e}")

    got = [(asked, r, digest(r, SWEEP_T_STATS))
           for asked, r in zip(OMEGA_TRIALS, rows)]
    base, ref = next((r, d) for a, r, d in got if a == 1.85)
    print(f"\nadapter: {rows[0]['adapter']}")
    print(f"\n{'omega':>7} {'':>4} {'steps/s':>8} {'max|div|':>9} {'vs 1.85':>8} "
          f"{'leak max':>9} {'leak mean':>9} {'Cd':>8} {'dCd':>8} {'St':>7}")
    out = []
    for asked, r, d in got:
        tag = 'own' if asked is None else ''
        if d is None:
            print(f"{r['omega']:>7.4f} {tag:>4} {'diverged':>8}")
            continue
        out.append({"omega": r["omega"], "asked": asked, "max_div": r["max_div"],
                    "leak_max": r["leak_max"], "leak_mean": r["leak_mean"],
                    "rate_spread": r["rate_spread"], **d})
        print(f"{r['omega']:>7.4f} {tag:>4} {d['steps_per_s']:>8.0f} "
              f"{r['max_div']:>9.2e} {r['max_div'] / base['max_div']:>7.2f}x "
              f"{r['leak_max']:>9.2e} {r['leak_mean']:>9.2e} {d['cd']:>8.4f} "
              f"{rel(d['cd'], ref['cd']):>8.2%} {d['st']:>7.4f}", flush=True)

    OUT.mkdir(exist_ok=True)
    name = f"sor_omega_{cells_per_d}.json"
    with open(OUT / name, "w", encoding="utf-8") as f:
        json.dump({"cells_per_d": cells_per_d, "sweeps": sweeps, "warmup": warmup,
                   "t_end": SWEEP_T_END, "t_stats": SWEEP_T_STATS,
                   "adapter": rows[0]["adapter"], "rows": out}, f, indent=1)
    print(f"\nwritten to {OUT / name}")

STABILITY_GRIDS = ((8, 30.0, 20.0), (12, 26.0, 10.0), (12, 30.0, 20.0))
STABILITY_OMEGA = (1.70, 1.80, 1.85, 1.88, 1.90, 1.92, 1.94, 1.96)
STABILITY_T_END = 5.0


def stability(warmup=8, sweeps=24):
    print(f"Re=100, penalty_iters=4, warmup={warmup}, final={sweeps}, "
          f"to t={STABILITY_T_END:.0f}")
    out, rows = [], []
    for cells, lx, ly in STABILITY_GRIDS:
        sp = spec_at(cells, 4, STABILITY_T_END, 0.0, lx, ly)
        nx, ny = sp.domain.nx, sp.domain.ny
        steps = step_count(sp, STABILITY_T_END)
        jobs = [{"cells": cells, "sweeps": sweeps, "iters": 4, "warmup": warmup,
                 "steps": steps, "every": 4, "spec": sp.to_dict(), "omega": o}
                for o in (*STABILITY_OMEGA, "young")]
        print(f"\n{'':->58}\n{cells} cells/d, {lx:.0f}x{ly:.0f} d, {nx}x{ny}, "
              f"{steps} steps", flush=True)
        rows = run_jobs(jobs)
        w = rows[-1]["omega"]
        print(f"adapter: {rows[0]['adapter']}, young {w:.4f}\n")
        print(f"  {'omega':>7} {'':>6} {'max|div|':>9}  verdict")
        for r in rows:
            for e in r["errors"]:
                print(f"  gpu error (omega {r['omega']}): {e}")
            d = r["diverged"]
            cell = "" if d else f"{r['max_div']:.2e}"
            print(f"  {r['omega']:>7.4f} {'young' if r['omega'] == w else '':>6} "
                  f"{cell:>9}  "
                  + (f"diverged, step {d['step']} t {d['t']:.4f}" if d
                     else f"survived, Cd {r['cd'][-1]:.4f}"), flush=True)
            out.append({"cells": cells, "nx": nx, "ny": ny, "young": w,
                        "omega": r["omega"], "diverged": d,
                        "max_div": None if d else r["max_div"]})

    OUT.mkdir(exist_ok=True)
    with open(OUT / "sor_stability.json", "w", encoding="utf-8") as f:
        json.dump({"t_end": STABILITY_T_END, "warmup": warmup, "sweeps": sweeps,
                   "adapter": rows[0]["adapter"], "rows": out}, f, indent=1)
    print(f"\nwritten to {OUT / 'sor_stability.json'}")


# (warmup, final) sweeps
STAGE_PLANS = ((24, 24), (16, 24), (12, 24), (8, 24), (4, 24), (2, 24),
               (12, 32), (8, 32), (8, 40), (4, 32), (6, 28))


def stage(cells_per_d, plans=STAGE_PLANS):
    sp = spec_at(cells_per_d, 4, SWEEP_T_END, SWEEP_T_STATS)
    steps = step_count(sp, SWEEP_T_END)
    print(f"Re=100, {cells_per_d} cells/d, {sp.domain.nx}x{sp.domain.ny}, "
          f"penalty_iters=4, {steps} steps to t={SWEEP_T_END:.0f}")
    print("warm is the budget for iterations 1..3, final the one for iteration 4, "
          "whose\nresidual is the one that gets reported and checked.")

    jobs = [{"cells": cells_per_d, "sweeps": f, "iters": 4, "warmup": w,
             "steps": steps, "every": 4, "spec": sp.to_dict()}
            for w, f in plans]
    rows = run_timed(jobs)
    for r in rows:
        for e in r["errors"]:
            print(f"  gpu error ({r['warmup']}/{r['sweeps']}): {e}")

    got = [(r, digest(r, SWEEP_T_STATS)) for r in rows]
    base, ref = next((r, d) for r, d in got if (r["warmup"], r["sweeps"]) == plans[0])
    print(f"\nadapter: {rows[0]['adapter']}")
    print(f"\n{'warm':>5} {'final':>6} {'pairs':>6} {'steps/s':>8} {'+-':>5} "
          f"{'speedup':>8} {'max|div|':>9} {'leak max':>9} {'dleak':>7} "
          f"{'leak mean':>9} {'Cd':>8} {'dCd':>8} {'St':>7} {'Cl_rms':>7}")
    out = []
    for r, d in got:
        pairs = 3 * r["warmup"] + r["sweeps"]
        if d is None:
            print(f"{r['warmup']:>5} {r['sweeps']:>6} {pairs:>6} {'diverged':>8}")
            continue
        out.append({"warmup": r["warmup"], "sweeps": r["sweeps"],
                    "max_div": r["max_div"], "leak_max": r["leak_max"],
                    "leak_mean": r["leak_mean"],
                    "rate_spread": r["rate_spread"], **d})
        print(f"{r['warmup']:>5} {r['sweeps']:>6} {pairs:>6} {d['steps_per_s']:>8.0f} "
              f"{r['rate_spread']:>4.0%} {d['steps_per_s'] / ref['steps_per_s']:>7.2f}x "
              f"{r['max_div']:>9.2e} "
              f"{r['leak_max']:>9.2e} {rel(r['leak_max'], base['leak_max']):>7.1%} "
              f"{r['leak_mean']:>9.2e} {d['cd']:>8.4f} "
              f"{rel(d['cd'], ref['cd']):>8.2%} {d['st']:>7.4f} "
              f"{d['cl_rms']:>7.4f}", flush=True)

    OUT.mkdir(exist_ok=True)
    name = f"sor_stage_{cells_per_d}.json"
    with open(OUT / name, "w", encoding="utf-8") as f:
        json.dump({"cells_per_d": cells_per_d, "iters": 4,
                   "t_end": SWEEP_T_END, "t_stats": SWEEP_T_STATS,
                   "adapter": rows[0]["adapter"], "rows": out}, f, indent=1)
    print(f"\nwritten to {OUT / name}")


def residual_vs_coefficients(sweeps):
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


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--sweep" in args:
        sweep()
    elif "--stage" in args:
        for c in [int(a) for a in args if a != "--stage"] or [8, 12]:
            stage(c)
            print()
    elif "--omega" in args:
        for c in [int(a) for a in args if a != "--omega"] or [8, 12]:
            omega_scan(c)
            print()
    elif "--stability" in args:
        stability()
    elif "--confirm" in args:
        confirm(CONFIRM_SHORTLIST)
    else:
        residual_vs_coefficients([int(a) for a in args] or list(SWEEPS))
