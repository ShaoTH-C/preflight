from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contract.contracts import Body, CaseSpec, Disk, Domain, Flow, Numerics, Time
from wakelab import validity


def declared_ids() -> set[str]:
    src = Path(validity.__file__).read_text(encoding="utf-8")
    return set(re.findall(r'id="([a-z_]+)"', src))


def every_check():
    external = CaseSpec(
        name="probe", kind="external",
        domain=Domain(lx=20.0, ly=12.0, nx=320, ny=192),
        body=Body(kind="circle", x=6.0, y=6.0, d=1.0),
        flow=Flow(re=100.0, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
        numerics=Numerics(),
    )
    section = CaseSpec(
        name="probe", kind="external",
        domain=Domain(lx=20.0, ly=12.0, nx=320, ny=192),
        body=Body(kind="naca", x=6.0, y=6.0, d=1.0, naca="2412", ref="chord"),
        extra=[Body(kind="naca", x=10.0, y=6.0, d=0.4, naca="0009")],
        disks=[Disk.from_momentum_ct(0.4, x=5.0, y=6.0, span=1.2)],
        flow=Flow(re=100.0, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
    )
    cavity = CaseSpec(
        name="probe", kind="cavity",
        domain=Domain(lx=1.0, ly=1.0, nx=64, ny=64),
        flow=Flow(re=1000.0, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
    )
    plan = replace(external, view="top")
    common = dict(max_cfl=0.4, max_div=1e-12, diffusion_number=0.08)

    seen = {}
    for spec, extra in (
        (external, dict(area_raster=0.785, area_nominal=0.785, cycles=12.0,
                        peak_fraction=0.95, cd_pen=1.35, cd_cv=1.36, leak_max=0.002)),
        (external, dict(steady=True)),
        (section, {}),
        (plan, {}),
        (cavity, {}),
    ):
        for c in validity.assess(spec, **common, **extra).checks:
            seen.setdefault(c.id, c)
    return list(seen.values())


def main() -> int:
    checks = every_check()
    print("| check | threshold | measures | source |")
    print("|---|---|---|---|")
    for c in checks:
        print(f"| `{c.id}` | {c.threshold} | {c.note or '-'} | {c.ref or '-'} |")

    missed = sorted(declared_ids() - {c.id for c in checks})
    if missed:
        print(f"\nno case reaches {', '.join(missed)}")
    return 1 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
