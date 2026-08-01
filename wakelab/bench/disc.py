from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contract.contracts import Body, CaseSpec, Disk, Domain, Flow, Numerics, Time
from wakelab import cases
from wakelab.solver import Solver, _disk_fraction

LX, LY, XD = 16.0, 10.0, 5.0
CT = 0.4
RE = 200.0
STEADY = 1e-8
T_MAX = 400.0

PHASES = 8

# max minus min, so fewer offsets read low
SPAN_PHASES = 32
PHASE_LADDER = (4, 8, 16, 32)


def offsets(m):
    return np.arange(m) / m


def fraction_over_area(thickness, span, h, mask=False):
    x = np.arange(65) * h
    y = (np.arange(65) + 0.5) * h
    got = []
    for sx in np.linspace(0.0, 1.0, PHASES + 1)[:-1]:
        for sy in np.linspace(0.0, 1.0, PHASES + 1)[:-1]:
            disk = Disk(x=1.0 + sx * h, y=1.0 + sy * h, span=span, thickness=thickness)
            w = _disk_fraction(disk, x, y, h)
            if mask:
                w = (w > 0.5).astype(float)
            got.append(w.sum() * h**2 / (span * thickness))
    return min(got), max(got)


def fraction_report():
    h = 1.0 / 16
    print("the raw fraction against the rectangle it is meant to cover")
    print("span 1 d, thickness 0.1 d, 16 cells per d, slid through one cell\n")
    print(f"  {'':10} {'min':>8} {'max':>8}")
    for label, mask in (("fraction", False), ("0/1 mask", True)):
        lo, hi = fraction_over_area(0.1, 1.0, h, mask)
        print(f"  {label:10} {lo:8.4f} {hi:8.4f}")
    print("\n  the fraction is one-sided: never short, up to +2.3% of the thrust,")
    print("  decided by nothing but where the disc sits. The mask swings by 66%.")

    print("\nthickness, and the (h - t)/(2t) over-count below one cell")
    print(f"\n  {'t/h':>6} {'min':>8} {'max':>8} {'1+(h-t)/2t':>12}")
    for cells in (0.4, 0.5, 0.8, 1.0, 1.6, 2.0, 4.0):
        t = cells * h
        lo, hi = fraction_over_area(t, 1.0, h)
        law = 1.0 + max(0.0, (h - t) / (2 * t))
        print(f"  {cells:6.2f} {lo:8.4f} {hi:8.4f} {law:12.4f}")
    print("\n  the ramp spreads over h whatever the thickness is, so below one cell")
    print("  the integral saturates at (h + t)/2. At or above one cell the")
    print("  thickness direction is exact and only the ends and corners are left.")
    print("  All of it is removed by scaling the source to the thrust; what is")
    print("  left is that the loading is spread over a cell, not over thickness.")


def disc_case(n, dx=0.0, span=1.0, thickness=0.1):
    h = 1.0 / n
    return CaseSpec(
        name="disc", kind="external",
        domain=Domain(lx=LX, ly=LY, nx=round(LX * n), ny=round(LY * n)),
        body=Body(kind="circle", x=XD, y=LY / 2, d=1.0),
        flow=Flow(re=RE, u_inf=1.0),
        time=Time(t_end=1.0, t_stats_start=0.0),
        numerics=Numerics(ib="none", trigger_amp=0.0, penalty_iters=1),
        disks=[Disk(x=XD + dx * h, y=LY / 2, span=span, angle_deg=180.0,
                    ct=CT, thickness=thickness)],
    )


def u_at(s, x, y):
    i, j = x / s.h, y / s.h - 0.5
    i0, j0 = int(np.floor(i)), int(np.floor(j))
    fi, fj = i - i0, j - j0
    return float((1 - fi) * (1 - fj) * s.u[i0, j0] + fi * (1 - fj) * s.u[i0 + 1, j0]
                 + (1 - fi) * fj * s.u[i0, j0 + 1] + fi * fj * s.u[i0 + 1, j0 + 1])


def to_steady(spec):
    s = Solver(spec)
    prev = s.u.copy()
    while s.t < T_MAX:
        s.step()
        if s.step_count % 400 == 0:
            rate = np.abs(s.u - prev).max() / (400 * s.dt)
            prev = s.u.copy()
            if rate < STEADY:
                break
    return s


def induction(n, dx=0.0, span=1.0):
    s = to_steady(disc_case(n, dx, span))
    return u_at(s, XD + dx / n, LY / 2)


SPANS = (0.25, 0.375, 0.5, 0.75, 1.0, 1.5)


def spread(values):
    lo, hi = min(values), max(values)
    return (hi - lo) / (1.0 - 0.5 * (lo + hi))


def placement_spread(n, span, m=SPAN_PHASES):
    return spread([induction(n, dx, span) for dx in offsets(m)])


def phase_report():
    print("\nplacement spread against the number of sub-cell offsets, 16 cells per d")
    print("nested, so each column holds every point of the one before it and the")
    print("whole row costs one column's worth of solves\n")
    head = "".join(f"{'m=' + str(m):>10}" for m in PHASE_LADDER)
    print(f"  {'span/h':>7}{head}{'x span/h':>12}")
    for span in SPANS:
        got = [induction(16, dx, span) for dx in offsets(PHASE_LADDER[-1])]
        row = [spread(got[::PHASE_LADDER[-1] // m]) for m in PHASE_LADDER]
        cells = span * 16
        print(f"  {cells:7.1f}"
              + "".join(f"{v:10.4f}" for v in row)
              + f"{row[-1] * cells:12.3f}")
    print("\n  read left to right before quoting any of it: a row means something")
    print("  only where it has stopped moving. The last column is the spread times")
    print("  the span in cells, at the finest sampling.")


def span_report():
    print(f"\nplacement sensitivity at a fixed 16 cells per d, ct={CT} Re={RE:.0f}")
    print("only the span changes, so the grid is not moving underneath it")
    print(f"{SPAN_PHASES} offsets per span; the phase section is why that many\n")
    print(f"  {'span/h':>7} {'span/d':>7} {'spread/induction':>17} {'x span/h':>9}")
    for span in SPANS:
        rel = placement_spread(16, span)
        cells = span * 16
        print(f"  {cells:7.1f} {span:7.3f} {rel:17.4f} {rel * cells:9.3f}")
    print("\n  the last column is the point, and it is nearly but not quite flat:")
    print("  0.19 to 0.22, shallowest around 8 to 12 cells and rising at both ends.")
    print("  So the spread is about 0.2/N and not one constant over N. Either way")
    print("  there is no knee anywhere to hang a threshold on, which leaves the")
    print("  disc_resolution bands a choice of how much to tolerate.")


def grid_report():
    print("\nrefining the grid at a fixed span of 1 d, for comparison")
    print("this moves h and the span in cells together, so it is the weaker one\n")
    got = {n: induction(n) for n in (4, 6, 8, 10, 12, 16, 24, 32)}
    ref = 1.0 - got[32]
    print(f"  {'cells/d':>8} {'u_disc':>9} {'a=1-u':>9} {'err vs 32':>10}")
    for n, u in got.items():
        a = 1.0 - u
        print(f"  {n:8d} {u:9.5f} {a:9.5f} {abs(a - ref) / ref * 100:9.2f}%")
    print("\n  its own placement scatter comes out unordered (10 cells beat 12),")
    print("  which is why the fixed-grid sweep above is the one the threshold")
    print("  is built on.")


def cv_case(disc_x):
    return CaseSpec(
        name="cyl+disc", kind="external",
        domain=Domain(lx=20.0, ly=12.0, nx=240, ny=144),
        body=Body(kind="circle", x=8.0, y=6.0, d=1.0),
        flow=Flow(re=40.0, u_inf=1.0),
        time=Time(t_end=25.0, t_stats_start=15.0),
        numerics=Numerics(),
        disks=None if disc_x is None else [Disk(x=disc_x, y=6.0, span=1.0, ct=0.3)],
    )


def cv_report():
    from wakelab import forces

    print("\na disc inside the control volume, before and after the correction")
    print("Re=40 cylinder, cv_pad=2.5, so the box reaches 2.5 d behind the body")
    print("ct=0.3 over a span of 1 d is a thrust of 0.15, or 0.30 over q\n")
    print(f"  {'':34} {'cd_pen':>8} {'cd_cv':>8} {'rel':>8}  status")

    keep = forces.ControlVolume._disk_inside
    try:
        for label, correct in (("without the correction", False), ("with it", True)):
            forces.ControlVolume._disk_inside = (
                keep if correct else (lambda self, fu, fv: (0.0, 0.0)))
            print(f"  {label}")
            for what, x in (("no disc", None), ("disc 2 d behind, inside the box", 10.0),
                            ("disc 6 d behind, outside it", 14.0)):
                r = cases.run(cv_case(x))
                c = {c.id: c for c in r.validity.checks}["force_consistency"]
                print(f"    {what:32} {r.scalars.cd_mean:8.4f} {r.perf['cd_cv']:8.4f} "
                      f"{c.measured:8.4f}  {c.status}")
    finally:
        forces.ControlVolume._disk_inside = keep
    print("\n  the box read the disc's thrust as drag that never happened: it")
    print("  leaves through the downstream face and the balance had nowhere to")
    print("  put it. The gap is the thrust over the same q, to the digit.")


SECTIONS = {"fraction": fraction_report, "span": span_report,
            "grid": grid_report, "cv": cv_report, "phase": phase_report}

DEFAULT = ("fraction", "span", "grid", "cv")


def main(argv):
    want = argv[1:] or list(DEFAULT)
    unknown = [s for s in want if s not in SECTIONS]
    if unknown:
        print(f"no such section: {' '.join(unknown)}; have {' '.join(SECTIONS)}")
        return 2
    t0 = time.time()
    for name in want:
        SECTIONS[name]()
    print(f"\n{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
