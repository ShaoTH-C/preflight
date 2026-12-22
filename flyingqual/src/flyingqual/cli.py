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


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _fmt(x: float | None, spec: str = ".4f") -> str:
    return "undefined" if x is None else format(x, spec)


def _print_verdicts(rows: list[dict]) -> None:
    for row in rows:
        sig = f" +/- {row['sigma']:.4g}" if row["sigma"] else ""
        shown = "stable" if not np.isfinite(row["value"]) else f"{row['value']:.4f}"
        print(f"  {row['check']:<24} {shown:>10}{sig:<12} -> {row['verdict']}")
        spread = ", ".join(f"{k}={v:.3f}" for k, v in row["probabilities"].items())
        print(f"  {'':<24} {spread}")
    if rows:
        print(f"\n  source: {rows[0]['source']}")


def _print_refusals(refusals: list[dict]) -> None:
    for r in refusals:
        print(f"  REFUSED ({r['metric']}): {r['reason']}")
        print(f"  fix: {r['fix']}")


_LEVEL_ORDER = ("LEVEL_1", "LEVEL_2", "LEVEL_3", "WORSE_THAN_LEVEL_3")

# stands in for a mode that never doubles
_NON_DIVERGENT_T2 = 1e9

# 3.2.1.2 accepts either one, the better of the two counts
_ALTERNATIVES: tuple[tuple[str, ...], ...] = (
    ("phugoid damping", "phugoid time to double"),
)

_SPEC_SILENT_FIX = ("MIL-F-8785C states no such requirement for this category and class, so "
                    "there is nothing to classify against. Check the category and class the "
                    "airframe is actually flown in.")

_NO_MODE_FIX = ("the mode is not in the spectrum to be classified. The identification notes "
                "in the same output say why; an ambiguous split is usually the linearization "
                "rather than the spec.")


def _worst_verdict(seen: list[str]) -> str:
    if Verdict.WITHIN_DIGITIZATION_UNCERTAINTY.name in seen:
        return Verdict.WITHIN_DIGITIZATION_UNCERTAINTY.name
    return max((v for v in seen if v in _LEVEL_ORDER), key=_LEVEL_ORDER.index, default="NONE")


def _worst(rows: list[dict]) -> str:
    verdicts = {r["check"]: r["verdict"] for r in rows}
    for group in _ALTERNATIVES:
        present = [verdicts.pop(c) for c in group if c in verdicts]
        if present:
            best = min((v for v in present if v in _LEVEL_ORDER),
                       key=_LEVEL_ORDER.index, default=None)
            verdicts[group[0]] = best or present[0]
    return _worst_verdict(list(verdicts.values()))


def _row_adder(rows: list[dict], refusals: list[dict], category: str, aircraft_class: str):
    def add(name: str, value: float, sigma: float, metric: str) -> dict | None:
        try:
            row = _verdict_row(name, value, sigma, metric, category, aircraft_class)
        except (KeyError, specdb.SpecError) as exc:
            refusals.append({"metric": metric, "reason": str(exc).splitlines()[0],
                             "fix": _SPEC_SILENT_FIX})
            return None
        rows.append(row)
        return row
    return add


def _add_time_to_double(add, name: str, t2: float, metric: str) -> dict | None:
    row = add(name, t2 if np.isfinite(t2) else _NON_DIVERGENT_T2, 0.0, metric)
    if row is not None and not np.isfinite(t2):
        row["value"] = float("inf")
    return row


def _model_longitudinal(args: argparse.Namespace) -> dict:
    from .adapters.jsbsim_adapter import linearize
    from .metrics import cap
    from .modes import identify_longitudinal, n_per_alpha, t_theta2

    r = linearize(args.model, args.altitude, args.kcas, gamma_deg=args.gamma)
    lon = identify_longitudinal(r.sys)
    rows: list[dict] = []
    refusals: list[dict] = []
    add = _row_adder(rows, refusals, args.category, args.aircraft_class)
    b: dict = {
        "trustworthy": bool(r.trustworthy),
        "trim_residual": float(r.trim_residual),
        "theta_dot_row_error": float(r.theta_dot_row_error),
        "augmented": bool(r.augmented),
        "notes": list(r.notes) + list(lon.notes),
        "verdicts": rows, "refusals": refusals,
    }
    if lon.short_period is not None:
        b["short_period"] = {"wn_rad_s": _finite(lon.short_period.wn_rad_s),
                             "zeta": _finite(lon.short_period.zeta)}
    if lon.phugoid is not None:
        b["phugoid"] = {"wn_rad_s": _finite(lon.phugoid.wn_rad_s),
                        "zeta": _finite(lon.phugoid.zeta)}

    if lon.short_period is not None and np.isfinite(lon.short_period.zeta):
        add("short-period damping", lon.short_period.zeta, args.sigma, "zeta_sp")
        try:
            tt2 = t_theta2(r.sys)
            n_a = n_per_alpha(r.sys, float(r.x0[0]), tt2)
            b["t_theta2_s"] = tt2
            b["n_per_alpha_g_rad"] = n_a
            b["cap"] = cap(lon.short_period.wn_rad_s, n_a)
        except (ValueError, np.linalg.LinAlgError) as exc:
            b["notes"].append(f"CAP unavailable: {exc}")
    if lon.phugoid is not None and np.isfinite(lon.phugoid.zeta):
        row = add("phugoid damping", lon.phugoid.zeta, args.sigma, "zeta_p")
        # zeta_p stops at Level 2, Level 3 in 3.2.1.2 is T2 >= 55 s
        if row is not None and row["probabilities"].get("WORSE_THAN_LEVEL_3", 0.0) > 0.0:
            t2 = min(m.time_to_double_s for m in lon.phugoid.modes)
            b["phugoid_time_to_double_s"] = _finite(t2)
            _add_time_to_double(add, "phugoid time to double", t2, "T2_p")
    b["worst"] = _worst(rows)
    return b


def _model_lateral(args: argparse.Namespace) -> dict:
    from .adapters.jsbsim_adapter import linearize_lateral
    from .modes import identify_lateral, spiral_time_to_double_s, tau_roll_s

    r = linearize_lateral(args.model, args.altitude, args.kcas, gamma_deg=args.gamma)
    lat = identify_lateral(r.sys)
    rows: list[dict] = []
    refusals: list[dict] = []
    add = _row_adder(rows, refusals, args.category, args.aircraft_class)
    b: dict = {
        "trustworthy": bool(r.trustworthy),
        "trim_residual": float(r.trim_residual),
        "phi_dot_row_error": float(r.phi_dot_row_error),
        "augmented": bool(r.augmented),
        "coupled_roll_spiral": lat.roll_spiral is not None,
        "notes": list(r.notes) + list(lat.notes),
        "verdicts": rows, "refusals": refusals,
    }

    dr = lat.dutch_roll
    if dr is None:
        refusals.append({"metric": "zeta_d",
                         "reason": "no Dutch roll was identified in this spectrum",
                         "fix": _NO_MODE_FIX})
    else:
        b["dutch_roll"] = {"wn_rad_s": _finite(dr.wn_rad_s), "zeta": _finite(dr.zeta),
                           "zeta_wn_rad_s": _finite(dr.zeta_wn_rad_s)}
        if np.isfinite(dr.zeta) and np.isfinite(dr.wn_rad_s):
            add("dutch-roll damping", dr.zeta, args.sigma, "zeta_d")
            add("dutch-roll frequency", dr.wn_rad_s, 0.0, "wn_d")
            add("dutch-roll zeta*wn", dr.zeta_wn_rad_s, 0.0, "zeta_d_wn_d")
        else:
            refusals.append({
                "metric": "zeta_d",
                "reason": "the (v, r)-dominated family is a real pair with no equivalent "
                          "second order, so it has no wn and no zeta to classify",
                "fix": _NO_MODE_FIX})

    if lat.roll_spiral is not None:
        rs = lat.roll_spiral
        b["roll_spiral"] = {"wn_rad_s": _finite(rs.wn_rad_s), "zeta": _finite(rs.zeta),
                            "zeta_wn_rad_s": _finite(rs.zeta_wn_rad_s)}
        if np.isfinite(rs.zeta_wn_rad_s):
            add("roll-spiral zeta*wn", rs.zeta_wn_rad_s, 0.0, "zeta_rs_wn_rs")
        else:
            refusals.append({"metric": "zeta_rs_wn_rs",
                             "reason": "the coupled pair has no equivalent second order",
                             "fix": _NO_MODE_FIX})
        b["worst"] = _worst(rows)
        return b

    if lat.roll is not None:
        b["roll"] = {"eigenvalue_per_s": _finite(lat.roll.eigenvalues[0].real)}
    try:
        tau = tau_roll_s(lat)
    except ValueError as exc:
        refusals.append({"metric": "tau_R", "reason": str(exc), "fix": _NO_MODE_FIX})
    else:
        b["tau_R_s"] = tau
        add("roll-mode time constant", tau, 0.0, "tau_R")

    if lat.spiral is not None:
        b["spiral"] = {"eigenvalue_per_s": _finite(lat.spiral.eigenvalues[0].real)}
    try:
        t2 = spiral_time_to_double_s(lat)
    except ValueError as exc:
        refusals.append({"metric": "T2_s", "reason": str(exc), "fix": _NO_MODE_FIX})
    else:
        b["spiral_time_to_double_s"] = _finite(t2)
        _add_time_to_double(add, "spiral time to double", t2, "T2_s")

    b["worst"] = _worst(rows)
    return b


def _print_model_longitudinal(b: dict, sigma: float) -> None:
    print(f"  linearization trustworthy: {b['trustworthy']}  "
          f"(trim residual {b['trim_residual']:.2e} ft/s2, "
          f"theta-dot row error {b['theta_dot_row_error']:.1e})")
    for n in b["notes"]:
        print(f"  note: {n}")
    if "short_period" in b:
        sp = b["short_period"]
        print(f"  short period : wn = {_fmt(sp['wn_rad_s'])} rad/s, zeta = {_fmt(sp['zeta'])}")
    if "phugoid" in b:
        ph = b["phugoid"]
        print(f"  phugoid      : wn = {_fmt(ph['wn_rad_s'])} rad/s, zeta = {_fmt(ph['zeta'])}")
    if "cap" in b:
        print(f"  T_theta2 = {b['t_theta2_s']:.4f} s, "
              f"n/alpha = {b['n_per_alpha_g_rad']:.4f} g/rad, CAP = {b['cap']:.4f}")
    print(f"  model-error sigma = {sigma:g}")
    _print_refusals(b["refusals"])
    _print_verdicts(b["verdicts"])
    print(f"\n  worst: {b['worst']}")


def _print_model_lateral(b: dict, sigma: float) -> None:
    print(f"  linearization trustworthy: {b['trustworthy']}  "
          f"(trim residual {b['trim_residual']:.2e} ft/s2, "
          f"phi-dot row error {b['phi_dot_row_error']:.1e})")
    for n in b["notes"]:
        print(f"  note: {n}")
    if "dutch_roll" in b:
        d = b["dutch_roll"]
        print(f"  dutch roll   : wn = {_fmt(d['wn_rad_s'])} rad/s, zeta = {_fmt(d['zeta'])}, "
              f"zeta*wn = {_fmt(d['zeta_wn_rad_s'])} rad/s")
    if "roll_spiral" in b:
        rs = b["roll_spiral"]
        print(f"  roll-spiral  : wn = {_fmt(rs['wn_rad_s'])} rad/s, "
              f"zeta = {_fmt(rs['zeta'])} "
              "(roll and spiral are COUPLED; there is no tau_R and no spiral T2)")
    if "tau_R_s" in b:
        print(f"  roll mode    : tau_R = {b['tau_R_s']:.4f} s")
    if "spiral_time_to_double_s" in b:
        t2 = b["spiral_time_to_double_s"]
        shown = "convergent, never doubles" if t2 is None else f"T2 = {t2:.2f} s (divergent)"
        print(f"  spiral       : {shown}")
    print(f"  model-error sigma = {sigma:g}")
    _print_refusals(b["refusals"])
    _print_verdicts(b["verdicts"])
    print(f"\n  worst: {b['worst']}")


def cmd_model(args: argparse.Namespace) -> int:
    blocks: dict[str, dict] = {}
    if args.axis in ("lon", "both"):
        blocks["longitudinal"] = _model_longitudinal(args)
    if args.axis in ("lat", "both"):
        blocks["lateral"] = _model_lateral(args)

    out: dict = {
        "model": args.model, "altitude_ft": args.altitude, "kcas": args.kcas,
        "category": args.category, "class": args.aircraft_class, "axis": args.axis,
        "trustworthy": all(b["trustworthy"] for b in blocks.values()),
        **blocks,
        "verdicts": [r for b in blocks.values() for r in b["verdicts"]],
        "refusals": [r for b in blocks.values() for r in b["refusals"]],
        "worst": _worst_verdict([b["worst"] for b in blocks.values()]),
    }

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"{args.model} at {args.altitude:.0f} ft, {args.kcas:.0f} KCAS "
              f"(Category {args.category}, Class {args.aircraft_class})")
        for name, b in blocks.items():
            print(f"\n{name}")
            if name == "longitudinal":
                _print_model_longitudinal(b, args.sigma)
            else:
                _print_model_lateral(b, args.sigma)
        if len(blocks) > 1:
            print(f"\nworst over both axes: {out['worst']}")

    if out["refusals"]:
        return EXIT_REFUSED
    if not out["trustworthy"]:
        return EXIT_UNTRUSTWORTHY
    if out["worst"] == Verdict.WITHIN_DIGITIZATION_UNCERTAINTY.name and not args.allow_uncertain:
        return EXIT_UNTRUSTWORTHY
    return EXIT_OK


def _log_longitudinal(log, args: argparse.Namespace) -> dict:
    from .log.identify import fit_log

    fit = fit_log(log)
    rows: list[dict] = []
    refusals: list[dict] = []
    add = _row_adder(rows, refusals, args.category, args.aircraft_class)
    b: dict = {"tier": fit.tier.name, "notes": list(fit.notes),
               "verdicts": rows, "refusals": refusals}

    if isinstance(fit.wn_rad_s, float):
        sigma = fit.sigma_zeta if isinstance(fit.sigma_zeta, float) else 0.0
        b["short_period"] = {
            "wn_rad_s": fit.wn_rad_s, "zeta": fit.zeta,
            "sigma_wn": fit.sigma_wn if isinstance(fit.sigma_wn, float) else None,
            "sigma_zeta": sigma or None,
            "n_segments": len([s for s in fit.segments if s.usable]),
        }
        add("short-period damping", fit.zeta, sigma, "zeta_sp")
    else:
        u = fit.wn_rad_s
        refusals.append({"metric": u.metric, "reason": u.reason, "fix": u.what_would_fix_it})
    b["worst"] = _worst(rows)
    return b


def _log_lateral(log, args: argparse.Namespace) -> dict:
    from .log.contract import Unavailable
    from .log.freefit import fit_dutch_roll
    from .log.passive import fit_roll_mode, fit_spiral, turn_coordination

    rows: list[dict] = []
    refusals: list[dict] = []
    notes: list[str] = []
    add = _row_adder(rows, refusals, args.category, args.aircraft_class)
    b: dict = {"verdicts": rows, "refusals": refusals, "notes": notes}

    dr = fit_dutch_roll(log)
    if isinstance(dr, Unavailable):
        refusals.append({"metric": "zeta_d", "reason": dr.reason,
                         "fix": dr.what_would_fix_it})
    else:
        zw = dr.zeta_wn
        b["dutch_roll"] = {
            "wn_rad_s": dr.wn.value, "sigma_wn": dr.wn.sigma,
            "zeta": dr.zeta.value, "sigma_zeta": dr.zeta.sigma,
            "zeta_wn_rad_s": zw.value, "sigma_zeta_wn": zw.sigma,
            "source": dr.source, "fit_quality": _finite(dr.fit_quality),
            "coverage_verified": bool(dr.coverage_verified),
        }
        notes.extend(dr.notes)
        if not dr.coverage_verified:
            notes.append("dutch roll: damping is above the range where the reported interval "
                         "was measured to cover")
        add("dutch-roll damping", dr.zeta.value, dr.zeta.sigma, "zeta_d")
        add("dutch-roll frequency", dr.wn.value, dr.wn.sigma, "wn_d")
        add("dutch-roll zeta*wn", zw.value, zw.sigma, "zeta_d_wn_d")

    rm = fit_roll_mode(log)
    if isinstance(rm, Unavailable):
        refusals.append({"metric": "tau_R", "reason": rm.reason, "fix": rm.what_would_fix_it})
    else:
        b["roll_mode"] = {"tau_s": rm.tau.value, "sigma_tau": rm.tau.sigma,
                          "n_segments": rm.n_segments,
                          "coverage_verified": bool(rm.coverage_verified)}
        notes.extend(rm.notes)
        add("roll-mode time constant", rm.tau.value, rm.tau.sigma, "tau_R")

    sp = fit_spiral(log)
    refusals.append({"metric": sp.metric, "reason": sp.reason, "fix": sp.what_would_fix_it})

    tc = turn_coordination(log)
    if isinstance(tc, Unavailable):
        notes.append(f"turn coordination unavailable: {tc.reason}")
    else:
        b["turn_coordination"] = {"value": tc.value, "sigma": tc.sigma, "unit": tc.unit,
                                  "n": tc.n, "method": tc.method}

    b["worst"] = _worst(rows)
    return b


def _log_whole_flight(log) -> dict:
    from .log.contract import Unavailable
    from .log.passive import saturation_stats, tracking_error, trim_vs_airspeed

    notes: list[str] = []
    b: dict = {"notes": notes}
    trim = trim_vs_airspeed(log)
    if isinstance(trim, Unavailable):
        notes.append(f"no trim curve: {trim.reason}")
    else:
        b["trim"] = {"slope": trim.slope.value, "sigma": trim.slope.sigma,
                     "unit": trim.slope.unit, "airspeed_ms": list(trim.airspeed_range),
                     "r_squared": trim.r_squared}
        notes.extend(trim.notes)

    sat = saturation_stats(log)
    if isinstance(sat, Unavailable):
        notes.append(f"no surface saturation: {sat.reason}")
    else:
        b["on_the_stops"] = {k: e.value for k, e in sat.per_surface.items()}
        notes.extend(sat.notes)

    tracking = {}
    for axis in ("pitch", "roll"):
        tr = tracking_error(log, axis=axis)
        if isinstance(tr, Unavailable):
            notes.append(f"no {axis} tracking: {tr.reason}")
        else:
            tracking[axis] = tr.rms.value
    if tracking:
        b["tracking_rms_deg"] = tracking
    return b


def _print_log_whole_flight(b: dict) -> None:
    print("\nwhole flight")
    if "trim" in b:
        t = b["trim"]
        lo, hi = t["airspeed_ms"]
        print(f"  elevator trim: {t['slope']:.4g} +/- {t['sigma']:.2g} {t['unit']} "
              f"from {lo:.0f} to {hi:.0f} m/s, R2 {t['r_squared']:.2f}")
    if "on_the_stops" in b:
        print("  on the stops : " + ", ".join(
            f"{k} {100 * v:.1f}%" for k, v in b["on_the_stops"].items()) + " of the time")
    if "tracking_rms_deg" in b:
        print("  tracking     : " + ", ".join(
            f"{k} {v:.2f} deg rms" for k, v in b["tracking_rms_deg"].items()))
    for n in b["notes"]:
        print(f"  note: {n}")


def _print_log_lateral(b: dict) -> None:
    if "dutch_roll" in b:
        d = b["dutch_roll"]
        sw = f" +/- {d['sigma_wn']:.4f}" if d["sigma_wn"] else ""
        sz = f" +/- {d['sigma_zeta']:.4f}" if d["sigma_zeta"] else ""
        print(f"  dutch roll   : wn = {d['wn_rad_s']:.4f}{sw} rad/s, "
              f"zeta = {d['zeta']:.4f}{sz}  (from {d['source']})")
    if "roll_mode" in b:
        rm = b["roll_mode"]
        st = f" +/- {rm['sigma_tau']:.4f}" if rm["sigma_tau"] else ""
        print(f"  roll mode    : tau_R = {rm['tau_s']:.4f}{st} s  "
              f"({rm['n_segments']} turn entries, LOWER BOUND)")
    if "turn_coordination" in b:
        tc = b["turn_coordination"]
        print(f"  turn coord.  : {tc['value']:.4f} +/- {tc['sigma']:.4f} {tc['unit']} "
              "(reported only; no MIL-F-8785C scalar requirement ships for it)")
    for n in b["notes"]:
        print(f"  note: {n}")
    _print_refusals(b["refusals"])
    _print_verdicts(b["verdicts"])
    print(f"\n  worst: {b['worst']}")


def cmd_log(args: argparse.Namespace) -> int:
    from .log.audit import audit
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
    flight = _log_whole_flight(log)
    blocks: dict[str, dict] = {}
    if args.axis in ("lon", "both"):
        blocks["longitudinal"] = _log_longitudinal(log, args)
    if args.axis in ("lat", "both"):
        blocks["lateral"] = _log_lateral(log, args)

    out: dict = {
        "source": log.source,
        "duration_s": round(log.duration_s, 1),
        "category": args.category, "class": args.aircraft_class, "axis": args.axis,
        "channels": {k: {"n": len(v), "rate_hz": round(v.nominal_rate_hz, 2)}
                     for k, v in log.channels.items()},
        "excitation": {k: {"in_band_power": round(a.in_band_power_fraction, 4),
                           "coherence": round(a.median_in_band_coherence, 3),
                           "excited": bool(a.excited)}
                       for k, a in ex.axes.items()},
        "whole_flight": flight,
        **blocks,
        "verdicts": [r for b in blocks.values() for r in b["verdicts"]],
        "refusals": [r for b in blocks.values() for r in b["refusals"]],
        "worst": _worst_verdict([b["worst"] for b in blocks.values()]),
    }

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
        _print_log_whole_flight(flight)
        for name, b in blocks.items():
            print(f"\n{name}")
            if name == "longitudinal":
                print(f"  tier: {b['tier']}")
                for n in b["notes"]:
                    print(f"  note: {n}")
                if "short_period" in b:
                    sp = b["short_period"]
                    sw = f" +/- {sp['sigma_wn']:.4f}" if sp["sigma_wn"] else ""
                    sz = f" +/- {sp['sigma_zeta']:.4f}" if sp["sigma_zeta"] else ""
                    print(f"  short period : wn = {sp['wn_rad_s']:.4f}{sw} rad/s, "
                          f"zeta = {sp['zeta']:.4f}{sz}  "
                          f"({sp['n_segments']} manoeuvres)")
                _print_refusals(b["refusals"])
                _print_verdicts(b["verdicts"])
                print(f"\n  worst: {b['worst']}")
            else:
                _print_log_lateral(b)
        if len(blocks) > 1:
            print(f"\nworst over both axes: {out['worst']}")

    if not out["verdicts"]:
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

    def add_axis_arg(sp):
        sp.add_argument("--axis", default="both", choices=["lon", "lat", "both"],
                        help="which axis to classify (default: both)")

    m = sub.add_parser("model", help="trim and linearize a JSBSim model, then classify")
    m.add_argument("model", help="JSBSim aircraft name, e.g. B747")
    m.add_argument("--altitude", "--alt", type=float, required=True, help="feet")
    m.add_argument("--kcas", type=float, required=True, help="calibrated airspeed, knots")
    m.add_argument("--gamma", type=float, default=0.0, help="flight path angle, degrees")
    m.add_argument("--sigma", type=float, default=0.0,
                   help="model-error sigma on the DAMPING RATIO, propagated into the verdict. "
                        "It reaches zeta_sp, zeta_p and zeta_d; the frequency and time rows "
                        "carry no model-error term because 0.10 does not mean the same thing "
                        "in rad/s and in seconds as it does on a damping ratio")
    add_axis_arg(m)
    add_spec_args(m)
    m.add_argument("--allow-uncertain", action="store_true",
                   help="exit 0 even when the verdict is WITHIN_DIGITIZATION_UNCERTAINTY")
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_model)

    g = sub.add_parser("log", help="audit a flight log, identify what it supports, classify")
    g.add_argument("path", help="ArduPilot .log or .bin, or a .csv with --columns")
    g.add_argument("--columns", help='CSV mapping, e.g. \'{"IMU": {"GyrY": "q_rad_s"}}\'')
    g.add_argument("--time-column", default="timestamp", help="CSV time column")
    add_axis_arg(g)
    add_spec_args(g)
    g.add_argument("--allow-uncertain", action="store_true")
    g.add_argument("--json", action="store_true")
    g.set_defaults(func=cmd_log)

    e = sub.add_parser("envelope",
                       help="sweep a JSBSim model over altitude and speed (longitudinal only)")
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
