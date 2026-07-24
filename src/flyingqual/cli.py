from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__, specdb
from .classify import Verdict, classify_scalar

EXIT_OK = 0
EXIT_UNTRUSTWORTHY = 1
EXIT_REFUSED = 2
EXIT_BAD_USAGE = 3


def _verdict_row(name: str, value: float, sigma: float, metric: str,
                 category: str, aircraft_class: str) -> dict:
    ladder = specdb.scalar_ladder(metric, category, aircraft_class)
    r = classify_scalar(value, ladder, value_sigma=sigma)
    return {
        "check": name, "metric": metric, "value": float(value), "sigma": float(sigma),
        "verdict": r.verdict.name,
        "probabilities": {k.name: round(v, 4) for k, v in r.probabilities.items() if v > 1e-4},
        "margin_sigmas": None if not np.isfinite(r.margin_sigmas) else round(r.margin_sigmas, 2),
        "source": r.note,
    }


def _print_verdicts(rows: list[dict]) -> None:
    for row in rows:
        sig = f" +/- {row['sigma']:.4g}" if row["sigma"] else ""
        shown = "stable" if not np.isfinite(row["value"]) else f"{row['value']:.4f}"
        print(f"  {row['check']:<22} {shown:>10}{sig:<12} -> {row['verdict']}")
        spread = ", ".join(f"{k}={v:.3f}" for k, v in row["probabilities"].items())
        print(f"  {'':<22} {spread}")
    if rows:
        print(f"\n  source: {rows[0]['source']}")


_LEVEL_ORDER = ("LEVEL_1", "LEVEL_2", "LEVEL_3", "WORSE_THAN_LEVEL_3")

_NON_DIVERGENT_T2 = 1e9

# 3.2.1.2 accepts either one, the better of the two counts
_ALTERNATIVES: tuple[tuple[str, ...], ...] = (
    ("phugoid damping", "phugoid time to double"),
)


def _worst(rows: list[dict]) -> str:
    verdicts = {r["check"]: r["verdict"] for r in rows}
    for group in _ALTERNATIVES:
        present = [verdicts.pop(c) for c in group if c in verdicts]
        if present:
            best = min((v for v in present if v in _LEVEL_ORDER),
                       key=_LEVEL_ORDER.index, default=None)
            verdicts[group[0]] = best or present[0]
    seen = list(verdicts.values())
    if Verdict.WITHIN_DIGITIZATION_UNCERTAINTY.name in seen:
        return Verdict.WITHIN_DIGITIZATION_UNCERTAINTY.name
    return max((v for v in seen if v in _LEVEL_ORDER), key=_LEVEL_ORDER.index, default="NONE")


def cmd_model(args: argparse.Namespace) -> int:
    from .adapters.jsbsim_adapter import linearize
    from .metrics import cap
    from .modes import identify_longitudinal, n_per_alpha, t_theta2

    r = linearize(args.model, args.altitude, args.kcas, gamma_deg=args.gamma)
    lon = identify_longitudinal(r.sys)
    out: dict = {
        "model": args.model, "altitude_ft": args.altitude, "kcas": args.kcas,
        "trustworthy": bool(r.trustworthy),
        "trim_residual": float(r.trim_residual),
        "theta_dot_row_error": float(r.theta_dot_row_error),
        "augmented": bool(r.augmented),
        "notes": list(r.notes) + list(lon.notes),
    }
    if lon.short_period is not None:
        out["short_period"] = {"wn_rad_s": lon.short_period.wn_rad_s,
                               "zeta": lon.short_period.zeta}
    if lon.phugoid is not None:
        out["phugoid"] = {"wn_rad_s": lon.phugoid.wn_rad_s, "zeta": lon.phugoid.zeta}

    rows: list[dict] = []
    if lon.short_period is not None and np.isfinite(lon.short_period.zeta):
        rows.append(_verdict_row("short-period damping", lon.short_period.zeta, args.sigma,
                                 "zeta_sp", args.category, args.aircraft_class))
        try:
            tt2 = t_theta2(r.sys)
            n_a = n_per_alpha(r.sys, float(r.x0[0]), tt2)
            out["t_theta2_s"] = tt2
            out["n_per_alpha_g_rad"] = n_a
            out["cap"] = cap(lon.short_period.wn_rad_s, n_a)
        except (ValueError, np.linalg.LinAlgError) as exc:
            out["notes"].append(f"CAP unavailable: {exc}")
    if lon.phugoid is not None and np.isfinite(lon.phugoid.zeta):
        row = _verdict_row("phugoid damping", lon.phugoid.zeta, args.sigma,
                           "zeta_p", args.category, args.aircraft_class)
        rows.append(row)
        # zeta_p stops at Level 2, Level 3 in 3.2.1.2 is T2 >= 55 s
        if row["probabilities"].get("WORSE_THAN_LEVEL_3", 0.0) > 0.0:
            t2 = min(m.time_to_double_s for m in lon.phugoid.modes)
            out["phugoid_time_to_double_s"] = None if not np.isfinite(t2) else float(t2)
            t2_row = _verdict_row("phugoid time to double",
                                  t2 if np.isfinite(t2) else _NON_DIVERGENT_T2,
                                  0.0, "T2_p", args.category, args.aircraft_class)
            if not np.isfinite(t2):
                t2_row["value"] = float("inf")
            rows.append(t2_row)
    out["verdicts"] = rows
    out["worst"] = _worst(rows)

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"{args.model} at {args.altitude:.0f} ft, {args.kcas:.0f} KCAS "
              f"(Category {args.category}, Class {args.aircraft_class})")
        print(f"  linearization trustworthy: {r.trustworthy}  "
              f"(trim residual {r.trim_residual:.2e} ft/s2, "
              f"theta-dot row error {r.theta_dot_row_error:.1e})")
        for n in out["notes"]:
            print(f"  note: {n}")
        if "short_period" in out:
            sp = out["short_period"]
            print(f"  short period : wn = {sp['wn_rad_s']:.4f} rad/s, zeta = {sp['zeta']:.4f}")
        if "phugoid" in out:
            ph = out["phugoid"]
            print(f"  phugoid      : wn = {ph['wn_rad_s']:.4f} rad/s, zeta = {ph['zeta']:.4f}")
        if "cap" in out:
            print(f"  T_theta2 = {out['t_theta2_s']:.4f} s, "
                  f"n/alpha = {out['n_per_alpha_g_rad']:.4f} g/rad, CAP = {out['cap']:.4f}")
        print(f"\n  model-error sigma = {args.sigma:g}")
        _print_verdicts(rows)
        print(f"\n  worst: {out['worst']}")

    if not r.trustworthy:
        return EXIT_UNTRUSTWORTHY
    if out["worst"] == Verdict.WITHIN_DIGITIZATION_UNCERTAINTY.name and not args.allow_uncertain:
        return EXIT_UNTRUSTWORTHY
    return EXIT_OK


def cmd_log(args: argparse.Namespace) -> int:
    from .log.audit import audit
    from .log.identify import fit_log
    from .log.read import read_csv, read_log

    if args.columns:
        try:
            mapping = json.loads(args.columns)
        except json.JSONDecodeError as exc:
            print(f"--columns is not valid JSON: {exc}", file=sys.stderr)
            return EXIT_BAD_USAGE
        log = read_csv(args.path, mapping, time_column=args.time_column)
    else:
        log = read_log(args.path)

    ex = audit(log)
    fit = fit_log(log)
    out: dict = {
        "source": log.source,
        "duration_s": round(log.duration_s, 1),
        "channels": {k: {"n": len(v), "rate_hz": round(v.nominal_rate_hz, 2)}
                     for k, v in log.channels.items()},
        "excitation": {k: {"in_band_power": round(a.in_band_power_fraction, 4),
                           "coherence": round(a.median_in_band_coherence, 3),
                           "excited": bool(a.excited)}
                       for k, a in ex.axes.items()},
        "tier": fit.tier.name,
        "notes": list(fit.notes),
    }

    rows: list[dict] = []
    refused = not isinstance(fit.wn_rad_s, float)
    if refused:
        out["refusal"] = {"metric": fit.wn_rad_s.metric, "reason": fit.wn_rad_s.reason,
                          "fix": fit.wn_rad_s.what_would_fix_it}
    else:
        sigma = fit.sigma_zeta if isinstance(fit.sigma_zeta, float) else 0.0
        out["short_period"] = {
            "wn_rad_s": fit.wn_rad_s, "zeta": fit.zeta,
            "sigma_wn": fit.sigma_wn if isinstance(fit.sigma_wn, float) else None,
            "sigma_zeta": sigma or None,
            "n_segments": len([s for s in fit.segments if s.usable]),
        }
        rows.append(_verdict_row("short-period damping", fit.zeta, sigma, "zeta_sp",
                                 args.category, args.aircraft_class))
    out["verdicts"] = rows
    out["worst"] = _worst(rows)

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"{log.source}  ({out['duration_s']:.0f} s)")
        for name, c in out["channels"].items():
            print(f"  {name:<6} {c['n']:>7} samples @ {c['rate_hz']:.1f} Hz")
        print()
        for name, a in out["excitation"].items():
            print(f"  {name:<10} in-band power {100*a['in_band_power']:.1f}%, "
                  f"coherence {a['coherence']:.2f} -> "
                  f"{'EXCITED' if a['excited'] else 'not excited'}")
        print(f"\n  tier: {out['tier']}")
        for n in out["notes"]:
            print(f"  note: {n}")
        if refused:
            print(f"\n  REFUSED ({out['refusal']['metric']}): {out['refusal']['reason']}")
            print(f"  fix: {out['refusal']['fix']}")
        else:
            sp = out["short_period"]
            sw = f" +/- {sp['sigma_wn']:.4f}" if sp["sigma_wn"] else ""
            sz = f" +/- {sp['sigma_zeta']:.4f}" if sp["sigma_zeta"] else ""
            print(f"\n  short period : wn = {sp['wn_rad_s']:.4f}{sw} rad/s, "
                  f"zeta = {sp['zeta']:.4f}{sz}  "
                  f"({sp['n_segments']} manoeuvres)")
            print()
            _print_verdicts(rows)
            print(f"\n  worst: {out['worst']}")

    if refused:
        return EXIT_REFUSED
    if out["worst"] == Verdict.WITHIN_DIGITIZATION_UNCERTAINTY.name and not args.allow_uncertain:
        return EXIT_UNTRUSTWORTHY
    return EXIT_OK


def cmd_envelope(args: argparse.Namespace) -> int:
    from .envelope import default_grid, sweep

    alts, speeds = default_grid(args.model, n_alt=args.n_alt, n_speed=args.n_speed)
    sw = sweep(args.model, alts, speeds, gamma_deg=args.gamma, verbose=not args.json)
    zeta = sw.grid(lambda p: p.short_period.zeta if p.short_period else None)
    out = {
        "model": sw.model,
        "n_points": len(sw.points), "n_ok": sw.n_ok, "n_trustworthy": sw.n_trustworthy,
        "altitudes_ft": alts.tolist(), "speeds_kcas": speeds.tolist(),
        "zeta_sp": [[None if not np.isfinite(v) else round(float(v), 5) for v in row]
                    for row in zeta],
        "failures": [{"altitude_ft": p.altitude_ft, "kcas": p.kcas, "reason": p.reason}
                     for p in sw.points if not p.ok],
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(sw.summary())
        for f in out["failures"][:10]:
            print(f"  failed at {f['altitude_ft']:.0f} ft / {f['kcas']:.0f} kt: {f['reason']}")
    return EXIT_OK if sw.n_trustworthy == len(sw.points) else EXIT_UNTRUSTWORTHY


def cmd_spec(args: argparse.Namespace) -> int:
    rows = []
    for metric in ([args.metric] if args.metric else specdb.metrics_available()):
        try:
            ladder = specdb.scalar_ladder(metric, args.category, args.aircraft_class)
        except (KeyError, specdb.SpecError) as exc:
            rows.append({"metric": metric, "error": str(exc)})
            continue
        for r in ladder:
            rows.append({"metric": metric, "level": r.level,
                         "lo": r.lo, "hi": r.hi, "units": r.units,
                         "paragraph": r.provenance.paragraph, "page": r.provenance.page,
                         "note": r.note})
    if args.json:
        print(json.dumps({"category": args.category, "class": args.aircraft_class,
                          "requirements": rows, "caveat": specdb.SOURCING_CAVEAT}, indent=2))
        return EXIT_REFUSED if any("error" in r for r in rows) else EXIT_OK

    print(f"MIL-F-8785C, Category {args.category}, Class {args.aircraft_class}\n")
    for row in rows:
        if "error" in row:
            print(f"  {row['metric']:<14} unavailable: {row['error'].splitlines()[0]}")
            continue
        lo = "-inf" if row["lo"] is None else f"{row['lo']:g}"
        hi = "+inf" if row["hi"] is None else f"{row['hi']:g}"
        print(f"  {row['metric']:<14} L{row['level']}  [{lo:>6}, {hi:>6}] {row['units']:<6} "
              f"para {row['paragraph']} p.{row['page']}")
        if row["note"]:
            print(f"  {'':<14}     {row['note']}")
    print(f"\n{specdb.SOURCING_CAVEAT}")
    return EXIT_REFUSED if any("error" in r for r in rows) else EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flyingqual",
        description="MIL-F-8785C flying-qualities verdicts that carry their own uncertainty.")
    p.add_argument("--version", action="version", version=f"flyingqual {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_spec_args(sp):
        sp.add_argument("--category", default="B", choices=["A", "B", "C"],
                        help="MIL-F-8785C flight phase category (default: B)")
        sp.add_argument("--class", dest="aircraft_class", default="I",
                        choices=list(specdb.ALL_CLASSES),
                        help="aircraft class (default: I)")

    m = sub.add_parser("model", help="trim and linearize a JSBSim model, then classify")
    m.add_argument("model", help="JSBSim aircraft name, e.g. B747")
    m.add_argument("--altitude", "--alt", type=float, required=True, help="feet")
    m.add_argument("--kcas", type=float, required=True, help="calibrated airspeed, knots")
    m.add_argument("--gamma", type=float, default=0.0, help="flight path angle, degrees")
    m.add_argument("--sigma", type=float, default=0.0,
                   help="model-error sigma on the metric, propagated into the verdict")
    add_spec_args(m)
    m.add_argument("--allow-uncertain", action="store_true",
                   help="exit 0 even when the verdict is WITHIN_DIGITIZATION_UNCERTAINTY")
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_model)

    g = sub.add_parser("log", help="audit a flight log, identify the short period, classify")
    g.add_argument("path", help="ArduPilot .log or .bin, or a .csv with --columns")
    g.add_argument("--columns", help='CSV mapping, e.g. \'{"IMU": {"GyrY": "q_rad_s"}}\'')
    g.add_argument("--time-column", default="timestamp", help="CSV time column")
    add_spec_args(g)
    g.add_argument("--allow-uncertain", action="store_true")
    g.add_argument("--json", action="store_true")
    g.set_defaults(func=cmd_log)

    e = sub.add_parser("envelope", help="sweep a JSBSim model over altitude and speed")
    e.add_argument("model")
    e.add_argument("--n-alt", type=int, default=8)
    e.add_argument("--n-speed", type=int, default=8)
    e.add_argument("--gamma", type=float, default=0.0)
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_envelope)

    s = sub.add_parser("spec", help="print the requirement database with its provenance")
    s.add_argument("--metric", help="one metric, e.g. zeta_sp; omit for all")
    add_spec_args(s)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_spec)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_BAD_USAGE


if __name__ == "__main__":
    sys.exit(main())
