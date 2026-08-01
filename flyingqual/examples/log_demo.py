from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

from flyingqual import classify_scalar, scalar_ladder  # noqa: E402
from flyingqual.log.audit import audit  # noqa: E402
from flyingqual.log.identify import fit_log  # noqa: E402
from flyingqual.log.passive import saturation_stats  # noqa: E402
from flyingqual.log.resample import resample  # noqa: E402
from flyingqual.log.synth import planted_longitudinal, synth_log  # noqa: E402

WN, ZETA = 4.2, 0.55


def make(kind: str, seed: int = 1):
    return synth_log(planted_longitudinal(wn_sp=WN, zeta_sp=ZETA), duration_s=90.0,
                     input_kind=kind, seed=seed)


def report(kind: str, log) -> None:
    print(f"\n{'=' * 78}\n{kind}\n{'=' * 78}")
    rl = resample(log)
    print(f"  {log.duration_s:.0f} s, resampled to {rl.rate_hz:.0f} Hz")
    for q in rl.quality.values():
        print(f"    {q!r}")
    for note in rl.notes:
        print(f"    note: {note}")

    for axis, a in audit(log).axes.items():
        print(f"\n  {axis}: in-band power {100 * a.in_band_power_fraction:.2f}%, "
              f"coherence {a.median_in_band_coherence:.2f} -> "
              f"{'EXCITED' if a.excited else 'NOT EXCITED'}")

    fit = fit_log(log)
    print(f"\n  tier: {fit.tier.name}")
    if not isinstance(fit.wn_rad_s, float):
        u = fit.wn_rad_s
        print(f"\n  REFUSED ({u.metric})")
        print(f"    why: {u.reason}")
        print(f"    fix: {u.what_would_fix_it}")
        print("\n  this is the whole point. a regularised fit would have returned a smooth,")
        print("  confident, wrong answer instead.")
        return

    n = len([s for s in fit.segments if s.usable])
    print(f"  {n} usable manoeuvres of {len(fit.segments)} found")
    print(f"\n  planted   : wn = {WN:.4f} rad/s, zeta = {ZETA:.4f}")
    print(f"  identified: wn = {fit.wn_rad_s:.4f} +/- {fit.sigma_wn:.4f} rad/s "
          f"({100 * (fit.wn_rad_s - WN) / WN:+.2f}%)")
    print(f"              zeta = {fit.zeta:.4f} +/- {fit.sigma_zeta:.4f} "
          f"({100 * (fit.zeta - ZETA) / ZETA:+.2f}%)")
    covered = abs(fit.wn_rad_s - WN) <= 1.96 * fit.sigma_wn
    print(f"  the 95% interval {'covers' if covered else 'MISSES'} the planted truth")

    ladder = scalar_ladder("zeta_sp", "B", "I")
    print("\n  Level verdict on short-period damping, MIL-F-8785C Cat B Class I:")
    for label, sigma in (("using the measured sigma", fit.sigma_zeta),
                         ("pretending the fit is exact", 0.0)):
        v = classify_scalar(fit.zeta, ladder, value_sigma=sigma)
        print(f"    {label:28} (sigma={sigma:.4f}) -> {v.verdict.name}")

    sat = saturation_stats(log)
    if not isinstance(sat, type(fit.wn_rad_s)) and sat:
        print(f"\n  {sat!r}")
    for note in fit.notes:
        print(f"  note: {note}")


def write_text_log(log, path: str) -> str:
    lines = ["FMT, 128, 89, FMT, BBnNZ, Type,Length,Name,Format,Columns"]
    for k, (name, ch) in enumerate(log.channels.items()):
        lines.append(f"FMT, {129 + k}, 40, {name}, Qffff, {','.join(['TimeUS', *ch.data])}")
    for name, ch in log.channels.items():
        fields = list(ch.data)
        for i, t in enumerate(ch.t):
            values = ", ".join(f"{ch.data[f][i]:.9g}" for f in fields)
            lines.append(f"{name}, {int(round(t * 1e6))}, {values}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", metavar="PATH",
                    help="also write the doublet log in ArduPilot text format")
    args = ap.parse_args()

    np.set_printoptions(precision=4, suppress=True)
    report("an ordinary cruise: autopilot holding altitude", make("cruise"))
    report("90 seconds of elevator doublets in calm air", make("doublet"))

    if args.write:
        print(f"\nwrote {write_text_log(make('doublet'), args.write)}")
        print(f"  try: flyingqual log {args.write}")


if __name__ == "__main__":
    main()
