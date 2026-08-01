from __future__ import annotations

import numpy as np

from contract.contracts import Check, Validity
from wakelab import refdata


def _band(value, ok, marginal, higher_is_better):
    # Never sampled. A zero would read as a pass
    if value is None:
        return "UNVALIDATED"
    if not np.isfinite(value):
        return "INVALID"
    if higher_is_better:
        if value >= ok:
            return "OK"
        return "MARGINAL" if value >= marginal else "INVALID"
    if value <= ok:
        return "OK"
    return "MARGINAL" if value <= marginal else "INVALID"


def _measured(value):
    return None if value is None else float(value)


def _resolution(spec, h):
    if spec.body is None:
        return

    from wakelab import geometry

    # the thinnest dimension counts, a NACA 6409 at 16 cells per chord is 1.9 cells across
    def narrowest(body):
        poly = geometry.contour(body)
        if poly is None:
            return body.d, body.d
        return float(min(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))) * body.d, body.d

    d = spec.body.d
    span, own_d = min((narrowest(b) for b in spec.bodies), key=lambda s: s[0])
    thin = span < 0.5 * own_d
    n_body = span / h
    which = "" if len(spec.bodies) == 1 else " (the narrowest body, not the first)"
    yield Check(
        id="resolution_body",
        status=_band(n_body, 20.0, 10.0, True),
        measured=float(n_body),
        threshold=">=20 cells across the narrowest part of the body (>=10 marginal)",
        note=(f"the thickness, not the chord: this section is "
              f"{span / own_d:.3f} of its nominal size across{which}"
              if thin else f"a staircased body is a different body{which}"),
        ref="PROVISIONAL: replace with the value the grid study earns",
    )

    delta = d / np.sqrt(spec.flow.re)  # laminar boundary layer scale
    yield Check(
        id="resolution_bl",
        status=_band(delta / h, 3.0, 1.5, True),
        measured=float(delta / h),
        threshold=">=3 cells in delta ~ d/sqrt(Re)",
        note="under ~1 cell the wall layer is not resolved and Cd is decided by the grid",
        ref="PROVISIONAL",
    )


def _domain(spec):
    if spec.body is None:
        return

    dom = spec.domain
    # the worst body for each check, in its own diameters
    blockage = max(b.d / dom.ly for b in spec.bodies)
    upstream = min(b.x / b.d for b in spec.bodies)
    downstream = min((dom.lx - b.x) / b.d for b in spec.bodies)
    worst = "" if len(spec.bodies) == 1 else " (the worst body, not the first)"

    yield Check(
        id="blockage",
        status=_band(blockage, 0.05, 0.10, False),
        measured=float(blockage),
        threshold="<=5% of the channel height (<=10% marginal)",
        note="confinement accelerates the flow past the body and inflates Cd" + worst,
        ref="standard wind-tunnel blockage practice",
    )
    yield Check(
        id="domain_upstream",
        status=_band(upstream, 8.0, 6.0, True),
        measured=float(upstream),
        threshold=">=8 d ahead of the body (>=6 marginal)",
        note="the inlet must sit outside the body's upstream influence; moving it "
             "from 4 d to 8 d moved Cd by 7.9% at Re=40, which is larger than any "
             "other domain effect measured here" + worst,
        ref="bench, Re=40 12 cells/d ly=16: Cd 1.788 at 4 d vs 1.646 at 8 d. Only "
            "those two distances were tried, so 8 d is where it was measured, not "
            "where it was shown to stop mattering",
    )
    yield Check(
        id="domain_downstream",
        status=_band(downstream, 10.0, 8.0, True),
        measured=float(downstream),
        threshold=">=10 d behind the body (>=8 marginal)",
        note="a short tail lets the outflow condition reach back into the wake" + worst,
        ref="bench/converge.py length study, Re=100 16 cells/d: Cd 1.3830 / 1.3840 / "
            "1.3839 / 1.3839 at 10 / 14 / 22 / 34 d, identical past 14 d and within "
            "0.07% at 10 d. Steady Re=40 is looser still, 0.03% at 8 d",
    )


def _numerics(max_cfl, max_div, diffusion_number, u_inf, d):
    yield Check(
        id="cfl",
        status=_band(max_cfl, 0.5, 0.7, False),
        measured=_measured(max_cfl),
        threshold="<=0.5 (<=0.7 marginal)",
        note="measured over the run, not the value requested. The margin above 0.7 "
             "is narrow: the solver blows up before it gets much past it",
        ref="bench, Re=100 8 cells/d: stable at a measured 0.665 with Cd 0.27% off, "
            "divergent two steps of cfl_target later. The marginal band used to end "
            "at 0.9, which nothing could reach",
    )
    yield Check(
        id="diffusion_number",
        status=_band(diffusion_number, 0.1, 0.125, False),
        measured=_measured(diffusion_number),
        threshold="nu*dt/h^2 <= 0.1 (hard limit 0.125)",
        note="AB2 with explicit diffusion; crossing 0.125 does not degrade, it diverges",
        ref="AB2 real-axis stability interval (-1,0) with lambda_max = 8/h^2",
    )
    scaled = None if max_div is None else max_div * d / u_inf
    yield Check(
        id="divergence",
        status=_band(scaled, 1e-9, 1e-6, False),
        measured=_measured(scaled),
        threshold="<=1e-9 d/u after projection",
        note="the transform solver is direct, so anything large here is a bug not a tolerance",
        ref="own discretisation",
    )


def _geometry(area_raster, area_nominal, h):
    # A self-crossing outline cancels its own area
    if not area_nominal > h * h:
        yield Check(
            id="geometry",
            status="INVALID",
            measured=None,
            threshold="<=1% area error vs the nominal shape",
            note="the outline encloses no area to compare against - under one cell "
                 "of it. An outline that crosses itself cancels its own area, and a "
                 "shape smaller than a cell was never going to be resolved; either "
                 "way the shape the solver sees is not the shape that was asked for",
            ref="own discretisation",
        )
        return
    err = abs(area_raster - area_nominal) / area_nominal
    yield Check(
        id="geometry",
        status=_band(err, 0.01, 0.05, False),
        measured=float(err),
        threshold="<=1% area error vs the nominal shape",
        note="what the solver actually sees, not what was asked for",
        ref="own discretisation",
    )


def _statistics(cycles, peak_fraction, steady):
    if steady:
        yield Check(
            id="statistics",
            status="OK",
            measured=None,
            threshold="steady case, no shedding statistics needed",
            note="",
            ref="",
        )
        return
    yield Check(
        id="statistics",
        status=_band(cycles, 10.0, 4.0, True),
        measured=_measured(cycles),
        threshold=">=10 shedding cycles inside the averaging window",
        note="a short window aliases the mean as much as the frequency",
        ref="PROVISIONAL",
    )
    yield Check(
        id="shedding_peak",
        status=_band(peak_fraction, 0.80, 0.40, True),
        measured=_measured(peak_fraction),
        threshold="peak and its two neighbours hold >=80% of the lift spectrum "
                  "(>=40% marginal)",
        note="says the reported St is not the argmax of noise, and nothing more: "
             "a clean but short oscillation scores high here and is statistics' "
             "job to reject",
        ref="bench/peakfrac.py",
    )


def _force_consistency(cd_pen, cd_cv):
    if cd_cv is None or cd_pen is None or cd_pen == 0:
        yield Check(
            id="force_consistency",
            status="UNVALIDATED",
            measured=None,
            threshold="two independent force routes within 5%",
            note="control volume estimate unavailable for this run",
            ref="own discretisation",
        )
        return
    rel = abs(cd_pen - cd_cv) / abs(cd_pen)
    yield Check(
        id="force_consistency",
        status=_band(rel, 0.05, 0.15, False),
        measured=float(rel),
        threshold="<=5% between penalisation and control-volume force",
        note="the two routes share almost no numerics, so agreement is evidence",
        ref="own discretisation",
    )


def _plan_view(spec):
    if spec.view != "top":
        return
    yield Check(
        id="plan_view",
        status="UNVALIDATED",
        measured=None,
        threshold="a top slice is a picture; no coefficient out of it is a "
                  "configuration coefficient",
        note="fuselage width, a fin section and the shape of the prop wash are all "
             "in this plane and are worth looking at. A wing's lift is not - it acts "
             "out of plane here - so nothing in a top view is the aircraft's lift or "
             "drag. The fin is the trap: 2D is an infinite span, a fin runs an aspect "
             "ratio of about 1.2 to 1.8, and the 2D side-force slope is 3.6 to 2.6 "
             "times too high across that range. No Cn_beta and no directional "
             "stability verdict comes out of here",
        ref="Helmbold's low-aspect-ratio slope, 2*pi*A/(2 + sqrt(A^2 + 4)), against "
            "the 2D 2*pi: 3.61 at A=1.2 and 2.61 at A=1.8, recomputed in "
            "tests/test_checks.py. A fuselage and a tailplane end-plate the fin and "
            "raise its effective A, so that range is a ceiling and not an estimate. "
            "Strip theory, the usual way of stacking 2D sections into a surface, is "
            "held to the same limit - unswept and high aspect ratio - and its "
            "accuracy there is attributed in part to cancelling errors",
    )


def _multi_body(spec):
    n = len(spec.bodies)
    if n <= 1:
        return
    yield Check(
        id="multi_body",
        status="UNVALIDATED",
        measured=float(n),
        threshold="one body, or per-body coefficients read in place of the total",
        note="the flow is solved over the union and the picture is right. Each body "
             "reports its own Cd and Cl over its own reference length, in "
             "scalars.per_body and series.cd_body, and those are the numbers to "
             "read. The top-level pair is the summed force over the primary body's "
             "reference length, which is not a quantity to compare against anything "
             "and is kept because it is what the force history is",
        ref="own limitation. Each cell of the penalisation goes to the body it is "
            "furthest inside, which is unambiguous while the bodies are apart and "
            "arbitrary where they overlap; tests/test_perbody.py pins both. No "
            "two-body configuration here has been held against a published one",
    )


def _actuator_disc(spec, h):
    disks = spec.disks or []
    if not disks:
        return
    yield Check(
        id="actuator_disc",
        status="UNVALIDATED",
        measured=float(len(disks)),
        threshold="no resolution clears this; the model is the limit, not the grid",
        note="a uniform body force over a segment: no swirl, no blade count, no tip "
             "vortices, nothing that knows a rotor has blades. Plane 2D induction is "
             "not the axisymmetric momentum-theory induction either, which is why ct "
             "here is a 2D coefficient and Disk.momentum_to_2d exists to convert one "
             "to the other. The thrust that goes in is exact; the wake it makes has "
             "not been compared against anything",
        ref="Madsen 2023 WES 8:1853",
    )

    span = min(k.span for k in disks) / h
    thickness = min(k.thickness for k in disks) / h
    yield Check(
        id="disc_resolution",
        status=_band(span, 12.0, 6.0, True),
        measured=float(span),
        threshold=">=12 cells across the shortest disc's span (>=6 marginal)",
        note="a segment this short is a handful of point forces, and the induction "
             "depends on where those points fall inside a cell by roughly 0.2/N of "
             "itself at a span of N cells - measured between 19 and 22% over N, "
             "worst at the widest disc. The total thrust does not move - the source "
             "is scaled to it - so this is the shape of the loading and nothing "
             f"else. The thinnest disc here is {thickness:.2g} cells thick; under "
             "one cell the force spreads over about a cell whatever thickness was "
             "asked for",
        ref="own study, bench/disc.py span and phase, a ct=0.4 disc at Re=200 in a 16x10 d "
            "channel run to steady, slid through one cell while watching the "
            "induction at it. At a fixed 16 cells per d the spread is 4.9 / 3.2 / "
            "2.4 / 1.6 / 1.2 / 0.9% of the induction at a span of 4 / 6 / 8 / 12 / "
            "16 / 24 cells. Times the span that is 0.196 / 0.192 / 0.190 / 0.193 / "
            "0.199 / 0.216, so it is not one constant over N: shallowest around 8 to "
            "12 cells and rising at both ends. The spread is a max minus a min over "
            "the sub-cell offset, so sampling can only understate it; these are 32 "
            "offsets per span, where 16 offsets sit up to 2.5% lower and 4 and 8 "
            "offsets agree with each other to the digit while sitting 7 to 11% lower "
            "still, which is what a plateau that is not convergence looks like. No "
            "knee anywhere in the range, so 12 is the choice that 1.6% is tolerable "
            "and 6 that 3.2% is not. Refining the grid at fixed span instead leaves "
            "the induction 5.3 / 1.9 / 0.94 / 0.37% off the 32-cell value at 4 / 6 / "
            "8 / 12 cells, but that moves h and the span in cells together and its "
            "own placement scatter comes out unordered",
    )


def _section_regime(spec):
    body = spec.body
    if body is None or body.kind not in ("naca", "polygon"):
        return
    from wakelab import geometry

    poly = geometry.contour(body)
    thickness = float(poly[:, 1].max() - poly[:, 1].min())  # per unit chord
    delta = 1.0 / np.sqrt(spec.flow.re)
    ratio = delta / thickness if thickness > 0 else np.inf

    yield Check(
        id="section_regime",
        status=_band(ratio, 0.3, 1.0, False),
        measured=float(ratio),
        threshold="boundary layer thinner than 0.3 of the section (1.0 is buried)",
        note="c/sqrt(Re) against the section thickness. Past 1 the layer is thicker "
             "than the aerofoil, there is no trailing-edge Kutta condition, and the "
             "numbers are bluff-body forces wearing an aerofoil's units",
        ref="laminar boundary layer scaling; the 0.3 and 1.0 are where the argument "
            "stops and where it inverts, not measured transition points",
    )


def _physics_regime(spec):
    re = spec.flow.re
    if spec.kind == "cavity":
        status = "OK" if re <= 10000 else "UNVALIDATED"
        yield Check(
            id="physics_regime",
            status=status,
            measured=float(re),
            threshold="Re<=10000 for the 2D cavity",
            note="above this the published 2D steady solutions stop being the whole story",
            ref=refdata.GHIA_CITE,
        )
        return

    onset = refdata.CYLINDER_3D_ONSET_RE
    if spec.body is None:
        yield Check(
            id="physics_regime",
            status="UNVALIDATED",
            measured=float(re),
            threshold="no 3D transition Re for a plane actuator disc is on file",
            note="a real rotor wake is three-dimensional at every Re, and nothing here "
                 "says at what Re a plane disc's wake stops being a two-dimensional "
                 "question. actuator_disc already holds this case down for the model "
                 "itself; this one is about the flow it is put in",
            ref="none",
        )
        return

    if spec.body.kind == "circle":
        status = "OK" if re < onset else "UNVALIDATED"
        note = ("the real wake becomes three-dimensional above this Re, so a converged "
                "2D answer here is answering a different question")
    else:
        status = "UNVALIDATED" if re > onset else "OK"
        note = "3D transition Re for this shape is not in the reference set"
    yield Check(
        id="physics_regime",
        status=status,
        measured=float(re),
        threshold=f"Re<{onset:.0f} for a 2D circular cylinder wake",
        note=note,
        ref="mode A transition of the circular cylinder wake",
    )


def _leakage(spec, leak_max, leak_mean, u_inf):
    # Nothing to leak through, and a measured zero would read OK
    if not spec.bodies:
        return

    # Listed even when unsampled, a missing check looks like a passed one
    rel = None if leak_max is None else leak_max / u_inf
    mean_note = ""
    if leak_mean is not None:
        # gated on the max because the Cd bound was measured against it
        mean_note = f"; mean inside the body is {leak_mean / u_inf:.2e}, the smoother of the two"
    yield Check(
        id="body_leakage",
        status=_band(rel, 0.005, 0.02, False),
        measured=None if rel is None else float(rel),
        threshold="<=0.5% of u_inf left inside the body (<=2% marginal), bounding "
                  "the Cd bias at 0.25% and 1%",
        note="nothing has been sampled inside the body yet" if rel is None else
             "the projection puts back what the penalisation removed. Cd bias is at "
             "most half the leak, so this is the one check that converts to an error "
             "in the answer, as a bound rather than an estimate. penalty_iters is the "
             "knob; eta does nothing and a smaller time step helps" + mean_note,
        ref="bench/ib.py for the leak. The bound from Cd bias against leak on three "
            "grids over a 400x range: 12 of 12 points fall under 0.5 and the ratio "
            "drops as the leak drops, so 0.5 bounds it and is not a coefficient. eta "
            "measured flat from 1e-3 to 1e-8; leak measured proportional to dt",
    )


def assess(spec, *, max_cfl, max_div, diffusion_number, area_raster=None,
           area_nominal=None, cycles=0.0, peak_fraction=0.0, steady=False,
           cd_pen=None, cd_cv=None, leak_max=None, leak_mean=None) -> Validity:
    checks: list[Check] = []
    checks += list(_numerics(max_cfl, max_div, diffusion_number,
                             spec.flow.u_inf, spec.l_ref))
    checks += list(_physics_regime(spec))
    if spec.kind == "cavity":
        return Validity.of(checks)

    checks += list(_plan_view(spec))
    checks += list(_multi_body(spec))
    checks += list(_actuator_disc(spec, spec.domain.h))
    checks += list(_section_regime(spec))
    checks += list(_resolution(spec, spec.domain.h))
    checks += list(_domain(spec))
    # 0.0 is a degenerate outline and still needs the check
    if area_nominal is not None and spec.body is not None:
        checks += list(_geometry(area_raster, area_nominal, spec.domain.h))
    checks += list(_leakage(spec, leak_max, leak_mean, spec.flow.u_inf))
    checks += list(_statistics(cycles, peak_fraction, steady))
    checks += list(_force_consistency(cd_pen, cd_cv))
    return Validity.of(checks)
