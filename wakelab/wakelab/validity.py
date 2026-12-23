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
    which = "" if len(spec.bodies) == 1 else " (the narrowest body)"
    yield Check(
        id="resolution_body",
        status=_band(n_body, 20.0, 10.0, True),
        measured=float(n_body),
        threshold=">=20 cells across the narrowest part of the body (>=10 marginal)",
        note=(f"counted across the thickness, {span / own_d:.3f} of the nominal size{which}"
              if thin else f"cells across the body{which}"),
        ref="common practice",
    )

    delta = d / np.sqrt(spec.flow.re)  # laminar boundary layer scale
    yield Check(
        id="resolution_bl",
        status=_band(delta / h, 3.0, 1.5, True),
        measured=float(delta / h),
        threshold=">=3 cells in delta ~ d/sqrt(Re)",
        note="cells in the wall layer",
        ref="common practice",
    )


def _domain(spec):
    if spec.body is None:
        return

    dom = spec.domain
    # the worst body for each check, in its own diameters
    blockage = max(b.d / dom.ly for b in spec.bodies)
    upstream = min(b.x / b.d for b in spec.bodies)
    downstream = min((dom.lx - b.x) / b.d for b in spec.bodies)
    worst = "" if len(spec.bodies) == 1 else " (the worst body)"

    yield Check(
        id="blockage",
        status=_band(blockage, 0.05, 0.10, False),
        measured=float(blockage),
        threshold="<=5% of the channel height (<=10% marginal)",
        note="confinement speeds up the flow past the body and raises Cd" + worst,
        ref="wind tunnel practice",
    )
    yield Check(
        id="domain_upstream",
        status=_band(upstream, 8.0, 6.0, True),
        measured=float(upstream),
        threshold=">=8 d ahead of the body (>=6 marginal)",
        note="keeps the inlet outside the body's upstream influence" + worst,
        ref="Cd 1.788 at 4 d and 1.646 at 8 d, Re=40, 12 cells/d",
    )
    yield Check(
        id="domain_downstream",
        status=_band(downstream, 10.0, 8.0, True),
        measured=float(downstream),
        threshold=">=10 d behind the body (>=8 marginal)",
        note="keeps the outflow condition out of the wake" + worst,
        ref="bench/converge.py: Cd 1.3830 / 1.3840 / 1.3839 / 1.3839 at 10 / 14 / 22 / 34 d, "
            "Re=100, 16 cells/d",
    )


def _numerics(max_cfl, max_div, diffusion_number, u_inf, d):
    yield Check(
        id="cfl",
        status=_band(max_cfl, 0.5, 0.7, False),
        measured=_measured(max_cfl),
        threshold="<=0.5 (<=0.7 marginal)",
        note="the largest value of the run",
        ref="stable up to a measured 0.665, Re=100, 8 cells/d",
    )
    yield Check(
        id="diffusion_number",
        status=_band(diffusion_number, 0.1, 0.125, False),
        measured=_measured(diffusion_number),
        threshold="nu*dt/h^2 <= 0.1 (hard limit 0.125)",
        note="AB2 with explicit diffusion diverges above 0.125",
        ref="AB2 real-axis stability interval (-1,0) with lambda_max = 8/h^2",
    )
    scaled = None if max_div is None else max_div * d / u_inf
    yield Check(
        id="divergence",
        status=_band(scaled, 1e-9, 1e-6, False),
        measured=_measured(scaled),
        threshold="<=1e-9 d/u after projection",
        note="the pressure solve is direct, this stays at roundoff",
        ref="discrete continuity",
    )


def _geometry(area_raster, area_nominal, h):
    # A self-crossing outline cancels its own area
    if not area_nominal > h * h:
        yield Check(
            id="geometry",
            status="INVALID",
            measured=None,
            threshold="<=1% area error vs the nominal shape",
            note="the outline encloses no area: it crosses itself or is smaller than a cell",
            ref="area of the outline",
        )
        return
    err = abs(area_raster - area_nominal) / area_nominal
    yield Check(
        id="geometry",
        status=_band(err, 0.01, 0.05, False),
        measured=float(err),
        threshold="<=1% area error vs the nominal shape",
        note="area on the grid against the area of the outline",
        ref="area of the outline",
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
        note="shedding cycles behind the averages",
        ref="common practice",
    )
    yield Check(
        id="shedding_peak",
        status=_band(peak_fraction, 0.80, 0.40, True),
        measured=_measured(peak_fraction),
        threshold="peak and its two neighbours hold >=80% of the lift spectrum "
                  "(>=40% marginal)",
        note="how much of the lift spectrum sits at the reported St",
        ref="bench/peakfrac.py",
    )


def _force_consistency(cd_pen, cd_cv):
    if cd_cv is None or cd_pen is None or cd_pen == 0:
        yield Check(
            id="force_consistency",
            status="UNVALIDATED",
            measured=None,
            threshold="two independent force routes within 5%",
            note="no control-volume estimate for this run",
            ref="momentum balance",
        )
        return
    rel = abs(cd_pen - cd_cv) / abs(cd_pen)
    yield Check(
        id="force_consistency",
        status=_band(rel, 0.05, 0.15, False),
        measured=float(rel),
        threshold="<=5% between penalisation and control-volume force",
        note="the same force from two routes",
        ref="momentum balance",
    )


def _plan_view(spec):
    if spec.view != "top":
        return
    yield Check(
        id="plan_view",
        status="UNVALIDATED",
        measured=None,
        threshold="coefficients of a top slice belong to the slice, not the aircraft",
        note="the wing's lift acts out of this plane. A fin with an aspect ratio of 1.2 to 1.8 "
             "has a 2D side-force slope 3.6 to 2.6 times the 3D one",
        ref="Helmbold's low-aspect-ratio slope, 2*pi*A/(2 + sqrt(A^2 + 4)), against "
            "the 2D 2*pi: 3.61 at A=1.2 and 2.61 at A=1.8",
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
        note="each body has its own Cd and Cl over its own reference length, in "
             "scalars.per_body and series.cd_body. The top-level pair is the summed force "
             "over the reference length of the first body",
        ref="each cell of the penalisation goes to the body it is furthest inside",
    )


def _actuator_disc(spec, h):
    disks = spec.disks or []
    if not disks:
        return
    yield Check(
        id="actuator_disc",
        status="UNVALIDATED",
        measured=float(len(disks)),
        threshold="a model of the propeller at any resolution",
        note="a uniform body force over a segment, without swirl, blades or tip vortices. "
             "ct is a 2D coefficient, Disk.momentum_to_2d converts from momentum theory",
        ref="Madsen 2023 WES 8:1853",
    )

    span = min(k.span for k in disks) / h
    thickness = min(k.thickness for k in disks) / h
    yield Check(
        id="disc_resolution",
        status=_band(span, 12.0, 6.0, True),
        measured=float(span),
        threshold=">=12 cells across the shortest disc's span (>=6 marginal)",
        note="over N cells the induction moves by between 19 and 22% / N with the position of "
             f"the disc inside a cell. The thinnest disc here is {thickness:.2g} cells thick",
        ref="bench/disc.py: 4.9 / 3.2 / 2.4 / 1.6 / 1.2 / 0.9% of the induction at a span of "
            "4 / 6 / 8 / 12 / 16 / 24 cells, ct=0.4, Re=200",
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
        note="c/sqrt(Re) over the section thickness. Above 1 the section behaves like a "
             "bluff body",
        ref="laminar boundary layer scaling",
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
            note="the last Reynolds number of the reference tables",
            ref=refdata.GHIA_CITE,
        )
        return

    onset = refdata.CYLINDER_3D_ONSET_RE
    if spec.body is None:
        yield Check(
            id="physics_regime",
            status="UNVALIDATED",
            measured=float(re),
            threshold="the wake of a rotor disc is three-dimensional at every Re",
            note="a plane section through the propeller wash",
            ref="Madsen 2023 WES 8:1853",
        )
        return

    if spec.body.kind == "circle":
        status = "OK" if re < onset else "UNVALIDATED"
        note = "the wake is three-dimensional above this Re"
    else:
        status = "UNVALIDATED" if re > onset else "OK"
        note = "the value for a cylinder, used for every shape"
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
        mean_note = f". Mean {leak_mean / u_inf:.2e}"
    yield Check(
        id="body_leakage",
        status=_band(rel, 0.005, 0.02, False),
        measured=None if rel is None else float(rel),
        threshold="<=0.5% of u_inf left inside the body (<=2% marginal), bounding "
                  "the Cd bias at 0.25% and 1%",
        note="largest velocity inside the body. More penalty_iters or a smaller time step "
             "lowers it" + mean_note,
        ref="bench/ib.py, Cd bias against leak on three grids",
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
