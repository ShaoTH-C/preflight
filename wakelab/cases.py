from __future__ import annotations

import time

import numpy as np

from contract.contracts import (BodyScalars, CaseSpec, Result, Scalars, Series,
                                SolverInfo)
from wakelab import analysis, geometry, validity
from wakelab.forces import ControlVolume
from wakelab.solver import VERSION, Solver

STEADY_TOL = 1e-6


def _body_scalars(cd, cl, mask, body, h_ref) -> BodyScalars:
    out = BodyScalars(ref=body.ref_kind(), h_ref=h_ref)
    cd, cl = np.asarray(cd)[mask], np.asarray(cl)[mask]
    if cd.size == 0:
        return out
    out.cd_mean, out.cd_rms = float(cd.mean()), float(cd.std())
    out.cl_mean, out.cl_rms = float(cl.mean()), float(cl.std())
    out.cl_max = float(cl.max())
    return out


def run(spec: CaseSpec, *, sample_every: int = 1, cv_pad: float = 2.5,
        steady_tol: float = STEADY_TOL, progress=None) -> Result:
    s = Solver(spec)
    cv = None
    if spec.kind == "external" and spec.body:
        try:
            box = ControlVolume.around(spec.body.x, spec.body.y, spec.body.d,
                                       s.h, s.nx, s.ny, cv_pad)
            cv = ControlVolume(s.nx, s.ny, s.h, s.nu, box, s.disk_fu, s.disk_fv)
        except ValueError:
            cv = None  # no room for the box, force_consistency reports that

    ts, cds, cls, divs, cd_cvs = [], [], [], [], []
    split = len(spec.bodies) > 1
    cd_body = [[] for _ in spec.bodies] if split else None
    cl_body = [[] for _ in spec.bodies] if split else None
    prev_u = s.u.copy()
    steady_rate = np.inf
    t0 = time.time()

    while s.t < spec.time.t_end:
        fx, fy = s.step()
        if s.step_count % sample_every == 0:
            cd, cl = s.coefficients(fx, fy)
            ts.append(s.t)
            cds.append(cd)
            cls.append(cl)
            divs.append(s.max_div)
            if split:
                for k, (cdb, clb) in enumerate(
                        s.body_coefficients(s.fx_body, s.fy_body)):
                    cd_body[k].append(cdb)
                    cl_body[k].append(clb)
            if cv is not None:
                got = cv.force(s.u, s.v, s.p, s.dt * sample_every)
                cd_cvs.append(s.coefficients(*got)[0] if got else np.nan)

        if s.step_count % 500 == 0:
            steady_rate = np.abs(s.u - prev_u).max() / (500 * s.dt)
            prev_u = s.u.copy()
            if progress:
                progress(s, steady_rate)
            scaled = steady_rate * spec.l_ref / spec.flow.u_inf**2
            if scaled < steady_tol and s.t >= spec.time.t_stats_start:
                break

    t_arr = np.asarray(ts)
    mask = t_arr >= spec.time.t_stats_start
    stats = analysis.summarise(t_arr, cds, cls, mask)
    # max|du|/dt over u_inf^2/l_ref
    steady_rate *= spec.l_ref / spec.flow.u_inf**2
    steady = steady_rate < steady_tol

    cd_cv = None
    if cd_cvs:
        window = np.asarray(cd_cvs)[mask]
        window = window[np.isfinite(window)]
        if window.size:
            cd_cv = float(window.mean())

    scalars = Scalars(**{k: v for k, v in stats.items() if not k.startswith("_")})
    if split:
        scalars.per_body = [
            _body_scalars(cd_body[k], cl_body[k], mask, b, s.h_ref_body[k])
            for k, b in enumerate(spec.bodies)
        ]
    if spec.kind == "external" and spec.body and steady:
        scalars.recirc_len = analysis.recirculation_length(
            s.u, s.h, spec.body.x, spec.body.y, spec.body.d)
        scalars.st = None

    leak = leak_mean = None
    if spec.kind == "external":
        deep = s.chi_u > 0.99  # leaves the interface cells out
        if deep.any():
            inside = np.abs(s.u[deep])
            leak = float(inside.max())
            leak_mean = float(inside.mean())

    v = validity.assess(
        spec,
        max_cfl=s.max_cfl,
        max_div=float(np.max(divs)) if divs else 0.0,
        diffusion_number=s.diffusion_number,
        leak_max=leak,
        leak_mean=leak_mean,
        area_raster=s.raster_area,
        area_nominal=geometry.nominal_area(spec.body) if spec.body else None,
        cycles=stats.get("_cycles", 0.0),
        peak_fraction=stats.get("_peak_fraction", 0.0),
        steady=steady,
        cd_pen=scalars.cd_mean,
        cd_cv=cd_cv,
    )

    return Result(
        spec_hash=spec.hash(),
        solver=SolverInfo(name="wakelab", version=VERSION, backend="numpy"),
        scalars=scalars,
        series=Series(t=ts, cd=cds, cl=cls, div_max=divs,
                      cd_body=cd_body, cl_body=cl_body),
        validity=v,
        perf={
            "wall_s": time.time() - t0,
            "steps": float(s.step_count),
            "dt": s.dt,
            "cd_cv": cd_cv if cd_cv is not None else float("nan"),
            "steady_rate": float(steady_rate),
            "leak_mean": leak_mean if leak_mean is not None else float("nan"),
        },
    )
