from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from flyingqual import specdb  # noqa: E402
from flyingqual.adapters.jsbsim_adapter import linearize  # noqa: E402
from flyingqual.classify import Verdict, classify_point, classify_scalar  # noqa: E402
from flyingqual.envelope import default_grid, sweep  # noqa: E402
from flyingqual.metrics import cap  # noqa: E402
from flyingqual.modes import identify_longitudinal, n_per_alpha, t_theta2  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

BLUE, ORANGE, VIOLET = "#2a78d6", "#eb6834", "#4a3aa7"
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#1a1a19", muted="#8a8a86", grid="#e4e4e0"),
    "dark": dict(surface="#1a1a19", ink="#ececea", muted="#8a8a86", grid="#2e2e2c"),
}
DARK_SERIES = {BLUE: "#3987e5", ORANGE: "#d95926", VIOLET: "#9085e9"}


def ladder(metric: str, category: str):
    reqs = [r for r in specdb.SCALAR_REQUIREMENTS
            if r.metric == metric and r.category == category]
    return sorted(reqs, key=lambda r: r.level)


def single_point(model="B747", alt=20000.0, kcas=350.0):
    r = linearize(model, alt, kcas)
    lon = identify_longitudinal(r.sys)
    print(f"\n{model} at {alt:.0f} ft, {kcas:.0f} KCAS")
    print(f"  linearization trustworthy: {r.trustworthy}  "
          f"(trim residual {r.trim_residual:.2e} ft/s2, "
          f"theta-dot row error {r.theta_dot_row_error:.1e})")
    for note in r.notes:
        print(f"  note: {note}")

    sp, ph = lon.short_period, lon.phugoid
    if sp is not None:
        print(f"  short period : wn = {sp.wn_rad_s:.4f} rad/s, zeta = {sp.zeta:.4f}")
    if ph is not None:
        print(f"  phugoid      : wn = {ph.wn_rad_s:.4f} rad/s, zeta = {ph.zeta:.4f}")

    lad = ladder("zeta_sp", "B")
    p = lad[0].provenance
    print(f"\n  short-period damping ladder, MIL-F-8785C Cat B "
          f"(para {p.paragraph}, p.{p.page}):")
    for req in lad:
        hi = "inf" if req.hi is None else req.hi
        print(f"    Level {req.level}: zeta_sp in [{req.lo}, {hi}]")

    if sp is not None:
        print("\n  the same aircraft, classified with three assumptions about model error:")
        for sigma in (0.0, 0.02, 0.10):
            v = classify_scalar(sp.zeta, lad, value_sigma=sigma).verdict
            label = "assume no model error" if sigma == 0 else f"model error sigma = {sigma}"
            print(f"    {label:26} -> {v.name}")
    return r, lon


def unknowable_band(sigma=0.02, metric="zeta_sp", category="B"):
    lad = ladder(metric, category)
    print(f"\n  Level verdict vs {metric}, Cat {category}, model-error sigma = {sigma}:")
    prev, spans = None, {}
    for z in np.arange(0.05, 0.60, 0.002):
        v = classify_scalar(float(z), lad, value_sigma=sigma).verdict
        if v is not prev:
            print(f"    zeta >= {z:.3f}  ->  {v.name}")
            prev = v
        if v is Verdict.WITHIN_DIGITIZATION_UNCERTAINTY:
            lo, hi = spans.get("band", (z, z))
            spans["band"] = (min(lo, z), max(hi, z))
    if "band" in spans:
        lo, hi = spans["band"]
        print(f"    unknowable at this precision: zeta {lo:.3f} to {hi:.3f} "
              f"(width {hi - lo:.3f})")


def cap_point(r, lon):
    sp = lon.short_period
    if sp is None:
        return None
    tt2 = t_theta2(r.sys)
    n_a = n_per_alpha(r.sys, r.x0[0], tt2)
    c = cap(sp.wn_rad_s, n_a)
    print(f"\n  T_theta2 = {tt2:.4f} s, n/alpha = {n_a:.4f} g/rad, CAP = {c:.4f} 1/s2/g")
    res = classify_point((sp.zeta, c), specdb.CAP_ZETA_CAT_B)
    print(f"  CAP-vs-zeta verdict: {res.verdict.name}")
    for lvl, prob in sorted(res.probabilities.items(), key=lambda kv: str(kv[0])):
        if prob > 1e-6:
            print(f"     P({lvl}) = {prob:.3f}")
    print("  NOTE: this boundary is PROVISIONAL. Its corner values come from printed "
          "asymptote\n        labels, but its rectangular shape stands in for a curve "
          "nobody has traced yet.")
    return res


def envelope_map(model="B747"):
    alts, spds = default_grid(model, n_alt=14, n_speed=16)
    sw = sweep(model, alts, spds)
    print(f"\n{sw.summary()}")
    return sw


def figure(sw, theme_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    th = THEMES[theme_name]
    ser = (lambda c: DARK_SERIES[c]) if theme_name == "dark" else (lambda c: c)
    blue, orange, violet = ser(BLUE), ser(ORANGE), ser(VIOLET)

    zeta = sw.grid(lambda p: p.short_period.zeta if p.short_period else None)
    extent = [sw.speeds_kcas[0], sw.speeds_kcas[-1],
              sw.altitudes_ft[0] / 1000, sw.altitudes_ft[-1] / 1000]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fig.patch.set_facecolor(th["surface"])
    for ax in (ax1, ax2):
        ax.set_facecolor(th["surface"])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(th["grid"])
        ax.tick_params(colors=th["muted"], labelsize=9)
        ax.set_xlabel("calibrated airspeed (kt)", color=th["ink"], fontsize=10)
    ax1.set_ylabel("altitude (1000 ft)", color=th["ink"], fontsize=10)

    im = ax1.imshow(zeta, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    cb = fig.colorbar(im, ax=ax1)
    cb.set_label("short-period damping ratio", color=th["ink"], fontsize=9)
    cb.ax.tick_params(colors=th["muted"], labelsize=8)
    cb.outline.set_edgecolor(th["grid"])
    ax1.set_title(f"{sw.model}: short-period damping over the envelope",
                  color=th["ink"], fontsize=11, loc="left", pad=10)

    lad = ladder("zeta_sp", "B")
    codes = {Verdict.LEVEL_1: 0, Verdict.WITHIN_DIGITIZATION_UNCERTAINTY: 1,
             Verdict.LEVEL_2: 2, Verdict.LEVEL_3: 3, Verdict.WORSE_THAN_LEVEL_3: 4}
    v = np.full(zeta.shape, np.nan)
    for p in sw.points:
        if not p.trustworthy or p.short_period is None:
            continue
        i = int(np.argmin(np.abs(sw.altitudes_ft - p.altitude_ft)))
        j = int(np.argmin(np.abs(sw.speeds_kcas - p.kcas)))
        got = classify_scalar(p.short_period.zeta, lad, value_sigma=0.10).verdict
        v[i, j] = codes.get(got, np.nan)

    cmap = ListedColormap([blue, violet, orange, "#8a8a86", "#4a4a48"])
    ax2.imshow(v, origin="lower", aspect="auto", extent=extent, cmap=cmap,
               norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap.N))
    labels = ["Level 1", "within uncertainty", "Level 2", "Level 3", "worse than 3"]
    present = sorted({int(x) for x in v[np.isfinite(v)]})
    leg = ax2.legend(handles=[Patch(facecolor=cmap.colors[k], label=labels[k])
                              for k in present],
                     frameon=False, fontsize=9, loc="lower right")
    for t in leg.get_texts():
        t.set_color(th["ink"])
    ax2.set_title("Cat B Level verdict, model error sigma = 0.10",
                  color=th["ink"], fontsize=11, loc="left", pad=10)

    fig.text(0.5, 0.015,
             "The banded region is not noise. It is where the verdict depends on model and "
             "transcription error rather than on the aircraft.",
             ha="center", color=th["muted"], fontsize=9)
    fig.tight_layout(rect=[0, 0.045, 1, 1])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"envelope_{theme_name}.png")
    fig.savefig(path, dpi=160, facecolor=th["surface"])
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    print(specdb.SOURCING_CAVEAT.strip())
    r, lon = single_point()
    unknowable_band()
    cap_point(r, lon)
    sw = envelope_map()
    if not args.no_figure:
        for theme in THEMES:
            print(f"wrote {figure(sw, theme)}")


if __name__ == "__main__":
    main()
