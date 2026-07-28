from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contract.contracts import Body, CaseSpec, Domain, Flow, Numerics, Time
from wakelab import cases, refdata

GEOM = {
    # re: (lx, ly, body_x, t_end, t_stats_start)
    40: (32.0, 20.0, 8.0, 120.0, 60.0),
    100: (32.0, 20.0, 8.0, 260.0, 120.0),
}


def spec_for(re: int, cells_per_d: int) -> CaseSpec:
    lx, ly, bx, t_end, t_stat = GEOM.get(re, GEOM[100])
    h = 1.0 / cells_per_d
    nx, ny = round(lx / h), round(ly / h)
    return CaseSpec(
        name=f"cyl_re{re}_n{cells_per_d}",
        kind="external",
        domain=Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=Body(kind="circle", x=bx, y=ny * h / 2, d=1.0),
        flow=Flow(re=float(re), u_inf=1.0, walls="slip"),
        time=Time(t_end=t_end, t_stats_start=t_stat),
        numerics=Numerics(convection="blend", blend=0.1, eta=1e-4),
    )


def band(value, rng):
    if value is None or rng is None:
        return "  -  "
    lo, hi = rng
    if lo <= value <= hi:
        return " in  "
    off = (value - hi) / hi if value > hi else (value - lo) / lo
    return f"{off:+.1%}"


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["100:16"]
    print(f"{'case':>14} {'Cd':>8} {'ref':>7} {'St':>7} {'ref':>7} "
          f"{'Cd_cv':>8} {'Lr/D':>7} {'verdict':>12}  worst checks")
    for job in jobs:
        re, n = (int(x) for x in job.split(":"))
        spec = spec_for(re, n)
        r = cases.run(spec, sample_every=2)
        s, ref = r.scalars, refdata.CYLINDER.get(re, {})
        bad = [c.id for c in r.validity.checks if c.status != "OK"]
        print(f"{spec.name:>14} "
              f"{s.cd_mean if s.cd_mean is not None else float('nan'):>8.4f} "
              f"{band(s.cd_mean, ref.get('cd')):>7} "
              f"{s.st if s.st else float('nan'):>7.4f} "
              f"{band(s.st, ref.get('st')):>7} "
              f"{r.perf['cd_cv']:>8.4f} "
              f"{s.recirc_len if s.recirc_len else float('nan'):>7.3f} "
              f"{r.validity.verdict:>12}  {','.join(bad) if bad else 'none'}")
        out = Path(__file__).parent / "out"
        out.mkdir(exist_ok=True)
        r.dump(out / f"{spec.name}.json", spec)
