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


class Run:
    def __init__(self, spec: CaseSpec, *, sample_every: int = 1, cv_pad: float = 2.5,
                 steady_tol: float = STEADY_TOL, progress=None):
        self.spec = spec
        self.sample_every = sample_every
        self.steady_tol = steady_tol
        self.progress = progress
        self.solver = Solver(spec)
        s = self.solver

        self.cv = None
        if spec.kind == "external" and spec.body:
            try:
                box = ControlVolume.around(spec.body.x, spec.body.y, spec.body.d,
                                           s.h, s.nx, s.ny, cv_pad)
                self.cv = ControlVolume(s.nx, s.ny, s.h, s.nu, box, s.disk_fu, s.disk_fv)
            except ValueError:
                self.cv = None  # no room for the box, force_consistency reports that

        self.ts, self.cds, self.cls, self.divs, self.cd_cvs = [], [], [], [], []
        self.split = len(spec.bodies) > 1
        self.cd_body = [[] for _ in spec.bodies] if self.split else None
        self.cl_body = [[] for _ in spec.bodies] if self.split else None
        self._prev_u = s.u.copy()
        self.steady_rate = np.inf
        self._stopped = False
        self.t0 = time.time()

    @property
    def done(self) -> bool:
        return self._stopped or self.solver.t >= self.spec.time.t_end

    def advance(self, max_steps: int = 1) -> bool:
        s = self.solver
        for _ in range(max_steps):
            if self.done:
                break
            fx, fy = s.step()
            if s.step_count % self.sample_every == 0:
                cd, cl = s.coefficients(fx, fy)
                self.ts.append(s.t)
                self.cds.append(cd)
                self.cls.append(cl)
                self.divs.append(s.max_div)
                if self.split:
                    for k, (cdb, clb) in enumerate(
                            s.body_coefficients(s.fx_body, s.fy_body)):
                        self.cd_body[k].append(cdb)
                        self.cl_body[k].append(clb)
                if self.cv is not None:
                    got = self.cv.force(s.u, s.v, s.p, s.dt * self.sample_every)
                    self.cd_cvs.append(s.coefficients(*got)[0] if got else np.nan)

            if s.step_count % 500 == 0:
                self.steady_rate = np.abs(s.u - self._prev_u).max() / (500 * s.dt)
                self._prev_u = s.u.copy()
                if self.progress:
                    self.progress(s, self.steady_rate)
                scaled = self.steady_rate * self.spec.l_ref / self.spec.flow.u_inf**2
                if scaled < self.steady_tol and s.t >= self.spec.time.t_stats_start:
                    self._stopped = True
        return not self.done

    def result(self) -> Result:
        spec, s = self.spec, self.solver
        t_arr = np.asarray(self.ts)
        mask = t_arr >= spec.time.t_stats_start
        stats = analysis.summarise(t_arr, self.cds, self.cls, mask)
        # max|du|/dt over u_inf^2/l_ref
        steady_rate = self.steady_rate * spec.l_ref / spec.flow.u_inf**2
        steady = steady_rate < self.steady_tol

        cd_cv = None
        if self.cd_cvs:
            window = np.asarray(self.cd_cvs)[mask]
            window = window[np.isfinite(window)]
            if window.size:
                cd_cv = float(window.mean())

        scalars = Scalars(**{k: v for k, v in stats.items() if not k.startswith("_")})
        if self.split:
            scalars.per_body = [
                _body_scalars(self.cd_body[k], self.cl_body[k], mask, b, s.h_ref_body[k])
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
            max_div=float(np.max(self.divs)) if self.divs else 0.0,
            diffusion_number=s.diffusion_number,
            leak_max=leak,
            leak_mean=leak_mean,
            area_raster=s.raster_area,
            area_nominal=sum(map(geometry.nominal_area, spec.bodies)) if spec.body else None,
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
            # copies, the run keeps appending
            series=Series(t=list(self.ts), cd=list(self.cds), cl=list(self.cls),
                          div_max=list(self.divs),
                          cd_body=[list(b) for b in self.cd_body] if self.split else None,
                          cl_body=[list(b) for b in self.cl_body] if self.split else None),
            validity=v,
            perf={
                "wall_s": time.time() - self.t0,
                "steps": float(s.step_count),
                "dt": s.dt,
                "cd_cv": cd_cv if cd_cv is not None else float("nan"),
                "steady_rate": float(steady_rate),
                "leak_mean": leak_mean if leak_mean is not None else float("nan"),
            },
        )


def run(spec: CaseSpec, *, sample_every: int = 1, cv_pad: float = 2.5,
        steady_tol: float = STEADY_TOL, progress=None) -> Result:
    r = Run(spec, sample_every=sample_every, cv_pad=cv_pad,
            steady_tol=steady_tol, progress=progress)
    while r.advance(500):
        pass
    return r.result()
