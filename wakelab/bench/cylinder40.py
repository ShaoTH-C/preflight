from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract.contracts import Body, CaseSpec, Domain, Flow, Numerics, Time
from converge import fit_extrapolation
from wakelab import analysis, cases, refdata

RE = 40.0

LX, LY, BODY_X = 24.0, 16.0, 8.0
GRIDS = (16, 24)

T_END, T_STAT = 600.0, 60.0
SAMPLE_EVERY = 10

STEADY_TOL = 1e-6

OUT = Path(__file__).parent / "out"
TAG = f"lx{LX:.0f}ly{LY:.0f}"


def spec(cells_per_d: int) -> CaseSpec:
    h = 1.0 / cells_per_d
    nx, ny = round(LX / h), round(LY / h)
    return CaseSpec(
        name=f"cyl40_{TAG}_n{cells_per_d}",
        kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=BODY_X, y=ny * h / 2, d=1.0),
        flow=Flow(re=RE, u_inf=1.0, walls="slip"),
        time=Time(t_end=T_END, t_stats_start=T_STAT),
        numerics=Numerics(),
    )


def band(value, rng):
    if value is None or rng is None:
        return "  -  "
    lo, hi = rng
    if lo <= value <= hi:
        return " in  "
    off = (value - hi) / hi if value > hi else (value - lo) / lo
    return f"{off:+.1%}"


def run_one(n: int):
    sp = spec(n)
    holder = {}
    t0 = time.time()
    # the progress hook is the only way to the final field
    r = cases.run(sp, sample_every=SAMPLE_EVERY, steady_tol=STEADY_TOL,
                  progress=lambda s, _rate: holder.__setitem__("s", s))
    s = holder.get("s")
    sep = (analysis.separation_angle(s.u, s.v, s.h, sp.body.x, sp.body.y, sp.body.d)
           if s is not None else None)
    return sp, r, sep, time.time() - t0


def report(n, r, sep, wall):
    sc, ref = r.scalars, refdata.CYLINDER[40]
    cd_cv = r.perf["cd_cv"]
    rel = abs(sc.cd_mean - cd_cv) / abs(sc.cd_mean) if sc.cd_mean else float("nan")
    steady = r.perf["steady_rate"] < STEADY_TOL
    bad = [c.id for c in r.validity.checks if c.status != "OK"]

    print(f"\n-- {n} cells/d --  {r.perf['steps']:.0f} steps, {wall:.0f}s, "
          f"du/dt {r.perf['steady_rate']:.1e} vs tol {STEADY_TOL:.0e} "
          f"{'steady' if steady else 'NOT STEADY'}")
    if sc.cd_mean is None:
        print("   Cd    no samples in the averaging window")
    else:
        print(f"   Cd    {sc.cd_mean:.4f}  {band(sc.cd_mean, ref['cd'])}   "
              f"cv {cd_cv:.4f}  two routes differ {rel:.1%}")
    lr = sc.recirc_len
    print(f"   Lw/D  {lr:.4f}  {band(lr, ref['recirc_len'])}" if lr is not None
          else "   Lw/D  none (wake never closed, or the run is not steady)")
    if sep is None:
        print("   sep   unavailable: the run was too short to reach the progress hook")
    else:
        per_k = "  ".join(f"k={k:.1f}:{'  none' if a is None else f'{a:6.2f}'}"
                          for k, a in sep["per_k"].items())
        spread = sep["spread_deg"]
        print(f"   sep   {per_k}")
        if sep["resolved"]:
            print(f"   sep   {sep['angle_deg']:.2f} deg  "
                  f"{band(sep['angle_deg'], ref['sep_deg'])}"
                  f"   (spread {spread:.2f} deg over the sampling radii)")
        else:
            print(f"   sep   no single value: spread "
                  f"{'n/a' if spread is None else f'{spread:.2f}'} deg > "
                  f"{analysis.SEP_SPREAD_LIMIT} deg, the grid is picking the answer")
    print(f"   {r.validity.verdict}  {','.join(bad) if bad else 'all checks OK'}")


def extrapolate(label, xs, ys):
    if len(xs) < 3 or any(y is None for y in ys):
        print(f"   {label:<10} not enough usable points to extrapolate")
        return
    y0, p, resid, railed = fit_extrapolation(xs, ys)
    finest = ys[int(np.argmin(xs))]
    warn = "   ORDER RAILED, fit not supported by the data" if railed else ""
    print(f"   {label:<10} {y0:.4f} as h->0  (order {p:.2f}, max residual {resid:.2e}, "
          f"finest {finest:.4f}, GCI-ish {1.25 * abs(finest - y0):.4f}){warn}")


def collected():
    rows = []
    for path in sorted(OUT.glob(f"cyl40_{TAG}_n*.json")):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        n = int(path.stem.rsplit("_n", 1)[1])
        rows.append((1.0 / n, d["scalars"]["cd_mean"], d["scalars"]["recirc_len"]))
    return sorted(rows)


def fit_all():
    rows = collected()
    print(f"\n== grid extrapolation over {len(rows)} cases on {TAG} ==")
    extrapolate("cd_mean", [x for x, _, _ in rows], [c for _, c, _ in rows])
    extrapolate("recirc_len", [x for x, _, _ in rows], [lw for _, _, lw in rows])


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "fit":
        fit_all()
        raise SystemExit(0)

    ns = [int(a) for a in args] or list(GRIDS)
    ref = refdata.CYLINDER[40]
    print(f"Re={RE:.0f}, domain {LX:.0f}x{LY:.0f} d, body at x={BODY_X:.0f}")
    print(f"reference: Cd {ref['cd']}, Lw/D {ref['recirc_len']}, sep {ref['sep_deg']} deg "
          f"(from the rear stagnation point; the literature prints it from the front)")

    OUT.mkdir(exist_ok=True)
    for n in ns:
        sp, r, sep, wall = run_one(n)
        report(n, r, sep, wall)
        with open(OUT / f"{sp.name}.json", "w", encoding="utf-8") as f:
            json.dump(r.to_dict() | {"spec": sp.to_dict(),
                                     "separation": sep, "wall_s": wall}, f, indent=1)

    fit_all()
