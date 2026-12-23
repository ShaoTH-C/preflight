from __future__ import annotations

import numpy as np

from contract.contracts import CaseSpec
from wakelab import geometry
from wakelab.poisson import FastPoisson

VERSION = "0.1.0"


def _disk_fraction(disk, x, y, h):
    # Same linear coverage as geometry.volume_fraction
    X, Y = np.meshgrid(x, y, indexing="ij")
    a = np.deg2rad(disk.angle_deg)
    dx, dy = X - disk.x, Y - disk.y
    axial = np.cos(a) * dx + np.sin(a) * dy
    lateral = np.cos(a) * dy - np.sin(a) * dx
    qx = np.abs(axial) - 0.5 * disk.thickness
    qy = np.abs(lateral) - 0.5 * disk.span
    phi = (np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
           + np.minimum(np.maximum(qx, qy), 0.0))
    return np.clip(0.5 - phi / h, 0.0, 1.0)


class Solver:
    def __init__(self, spec: CaseSpec):
        self.spec = spec
        d, f, t, n = spec.domain, spec.flow, spec.time, spec.numerics
        if f.inlet != "uniform":
            raise NotImplementedError(f"inlet={f.inlet!r}, only uniform is supported")
        self.nx, self.ny, self.h = d.nx, d.ny, d.h
        self.nu = spec.nu
        self.beta = n.blend if n.convection == "blend" else (1.0 if n.convection == "upwind" else 0.0)
        self.cavity = spec.kind == "cavity"
        if self.cavity and spec.disks:
            raise ValueError("a cavity has no free stream for ct to be measured against")

        self.u = np.zeros((self.nx + 1, self.ny))
        self.v = np.zeros((self.nx, self.ny + 1))
        if not self.cavity:
            self.u[:] = f.u_inf
        self.p = np.zeros((self.nx, self.ny))

        self.dt = t.dt if t.dt else self._pick_dt()
        if self.nu * self.dt / self.h**2 > self.DIFFUSION_HARD_LIMIT:
            raise ValueError(
                f"diffusion number {self.nu * self.dt / self.h**2:.4g} is past the "
                f"AB2 limit of {self.DIFFUSION_HARD_LIMIT}; measured stable at 0.124 "
                f"and divergent at 0.126. Drop time.dt below "
                f"{self.DIFFUSION_HARD_LIMIT * self.h**2 / self.nu:.4g} or let it be chosen."
            )
        self.t = 0.0
        self.step_count = 0

        xbc = ("neumann", "neumann") if self.cavity else ("neumann", "dirichlet")
        self.poisson = FastPoisson(self.nx, self.ny, self.h, xbc, ("neumann", "neumann"))

        self.disk_fu = self.disk_fv = None
        self.own_u = self.own_v = None
        self.n_bodies = 0
        self.h_ref_body: list[float] = []
        self.fx_body: list[float] = []
        self.fy_body: list[float] = []
        if self.cavity:
            self.chi_u = self.chi_v = self.chi_c = None
            self.decay_u = self.decay_v = None
            self.h_ref = spec.domain.lx
        else:
            h = self.h
            xu = np.arange(self.nx + 1) * h
            yu = (np.arange(self.ny) + 0.5) * h
            xv = (np.arange(self.nx) + 0.5) * h
            yv = np.arange(self.ny + 1) * h
            bodies = spec.bodies
            if bodies and n.ib != "none":
                self.chi_u = geometry.volume_fraction(bodies, xu, yu, h)
                self.chi_v = geometry.volume_fraction(bodies, xv, yv, h)
                self.chi_c = geometry.volume_fraction(bodies, xv, yu, h)
            else:
                self.chi_u = np.zeros((self.nx + 1, self.ny))
                self.chi_v = np.zeros((self.nx, self.ny + 1))
                self.chi_c = np.zeros((self.nx, self.ny))
            self.decay_u = np.exp(-self.chi_u * self.dt / n.eta)
            self.decay_v = np.exp(-self.chi_v * self.dt / n.eta)
            self.h_ref = (geometry.reference_length(spec.body) if spec.body
                          else spec.l_ref)
            self.h_ref_body = [geometry.reference_length(b) for b in bodies]
            self.n_bodies = len(bodies)
            if self.n_bodies > 1:
                self.own_u = self._owner(bodies, xu, yu)
                self.own_v = self._owner(bodies, xv, yv)
            self.kick = self._kick_field(xv, yv) if spec.body else None
            if spec.disks:
                self.disk_fu, self.disk_fv = self._disk_sources(xu, yu, xv, yv)

        self.max_cfl = 0.0
        self.max_div = 0.0
        self._prev = None

    def _kick_field(self, xv, yv):
        b = self.spec.body
        X, Y = np.meshgrid(xv, yv, indexing="ij")
        r2 = (X - (b.x + b.d)) ** 2 + (Y - b.y) ** 2
        return self.spec.numerics.trigger_amp * self.spec.flow.u_inf * np.exp(
            -r2 / (0.5 * b.d) ** 2
        )

    def _owner(self, bodies, x, y):
        # deepest body wins, ties go to the first, same as owner() in gpu.ts
        X, Y = np.meshgrid(x, y, indexing="ij")
        phi = np.stack([geometry.sdf(b, X, Y) for b in bodies])
        return np.argmin(phi, axis=0).ravel()

    def _disk_sources(self, xu, yu, xv, yv):
        # scale to the exact thrust because the raw fraction over-counts
        fu = np.zeros((self.nx + 1, self.ny))
        fv = np.zeros((self.nx, self.ny + 1))
        for disk in self.spec.disks:
            a = np.deg2rad(disk.angle_deg)
            thrust = 0.5 * self.spec.flow.u_inf**2 * disk.ct * disk.span
            wu = _disk_fraction(disk, xu, yu, self.h)
            wv = _disk_fraction(disk, xv, yv, self.h)
            wu[0] = wu[-1] = 0.0  # boundary faces are not stepped
            wv[:, 0] = wv[:, -1] = 0.0
            qu, qv = wu.sum() * self.h**2, wv.sum() * self.h**2
            if qu == 0.0 or qv == 0.0:
                raise ValueError(
                    f"disc at ({disk.x:g}, {disk.y:g}) covers no interior cell: its "
                    f"span and thickness are {disk.span / self.h:.3g} and "
                    f"{disk.thickness / self.h:.3g} cells"
                )
            fu += (thrust * np.cos(a) / qu) * wu
            fv += (thrust * np.sin(a) / qv) * wv
        return fu, fv

    @property
    def raster_area(self) -> float | None:
        return None if self.chi_c is None else float(self.chi_c.sum() * self.h**2)

    # AB2 needs nu*dt/h^2 below 1/8
    DIFFUSION_LIMIT = 0.1
    DIFFUSION_HARD_LIMIT = 0.125

    def _pick_dt(self) -> float:
        u = self.spec.flow.u_inf
        dt_conv = self.spec.time.cfl_target * self.h / (2.0 * u)
        dt_diff = self.DIFFUSION_LIMIT * self.h**2 / self.nu
        return min(dt_conv, dt_diff)

    @property
    def diffusion_number(self) -> float:
        return self.nu * self.dt / self.h**2

    def _u_y_ghosts(self, u):
        g = np.empty((self.nx + 1, self.ny + 2))
        g[:, 1:-1] = u
        if self.cavity:
            g[:, 0] = -u[:, 0]
            g[:, -1] = 2.0 * self.spec.flow.u_inf - u[:, -1]  # moving lid
        elif self.spec.flow.walls == "noslip":
            g[:, 0] = -u[:, 0]
            g[:, -1] = -u[:, -1]
        else:
            g[:, 0] = u[:, 0]
            g[:, -1] = u[:, -1]
        return g

    def _v_x_ghosts(self, v):
        g = np.empty((self.nx + 2, self.ny + 1))
        g[1:-1, :] = v
        if self.cavity:
            g[0, :] = -v[0, :]
            g[-1, :] = -v[-1, :]
        else:
            g[0, :] = -v[0, :]  # no cross-flow at the inlet
            g[-1, :] = v[-1, :]
        return g

    def _rhs(self, u, v):
        # hot loop, avoid full-size temporaries
        h, nu, beta = self.h, self.nu, self.beta
        uy = self._u_y_ghosts(u)
        vx = self._v_x_ghosts(v)
        ih2 = 1.0 / h**2

        uc = 0.5 * (u[:-1, :] + u[1:, :])
        vc = 0.5 * (v[:, :-1] + v[:, 1:])
        u_cor = 0.5 * (uy[:, :-1] + uy[:, 1:])
        v_cor = 0.5 * (vx[:-1, :] + vx[1:, :])
        uv = u_cor * v_cor

        fux = uc * uc
        fvy = vc * vc
        fuy = uv.copy()
        fvx = uv
        if beta != 0.0:
            b = 0.5 * beta
            fux -= b * np.abs(uc) * (u[1:, :] - u[:-1, :])
            fvy -= b * np.abs(vc) * (v[:, 1:] - v[:, :-1])
            fuy -= b * np.abs(v_cor) * (uy[:, 1:] - uy[:, :-1])
            fvx -= b * np.abs(u_cor) * (vx[1:, :] - vx[:-1, :])

        ru = (u[:-2, :] - 2.0 * u[1:-1, :] + u[2:, :]) + (
            uy[1:-1, :-2] - 2.0 * uy[1:-1, 1:-1] + uy[1:-1, 2:])
        ru *= nu * ih2
        ru -= (fux[1:, :] - fux[:-1, :]) / h
        ru -= (fuy[1:-1, 1:] - fuy[1:-1, :-1]) / h

        rv = (vx[:-2, 1:-1] - 2.0 * vx[1:-1, 1:-1] + vx[2:, 1:-1]) + (
            v[:, :-2] - 2.0 * v[:, 1:-1] + v[:, 2:])
        rv *= nu * ih2
        rv -= (fvy[:, 1:] - fvy[:, :-1]) / h
        rv -= (fvx[1:, 1:-1] - fvx[:-1, 1:-1]) / h

        return ru, rv

    def _project(self, u, v):
        h, dt = self.h, self.dt
        div = (u[1:, :] - u[:-1, :]) / h + (v[:, 1:] - v[:, :-1]) / h
        p = self.poisson.solve(div / dt)

        u[1:-1, :] -= dt * (p[1:, :] - p[:-1, :]) / h
        v[:, 1:-1] -= dt * (p[:, 1:] - p[:, :-1]) / h
        if not self.cavity:
            # outlet ghost is -p[-1], same as in the Poisson operator
            u[-1, :] -= dt * (-2.0 * p[-1, :]) / h

        residual = (u[1:, :] - u[:-1, :]) / h + (v[:, 1:] - v[:, :-1]) / h
        return p, residual

    def step(self):
        dt, h, u, v = self.dt, self.h, self.u, self.v
        ru, rv = self._rhs(u, v)
        if self._prev is None:
            au, av = ru, rv  # no history yet, so Euler
        else:
            pu, pv = self._prev
            au = 1.5 * ru - 0.5 * pu
            av = 1.5 * rv - 0.5 * pv
        self._prev = (ru, rv)

        u[1:-1, :] += dt * au
        v[:, 1:-1] += dt * av
        if self.disk_fu is not None:
            u += dt * self.disk_fu
            v += dt * self.disk_fv

        fx = fy = 0.0
        fxb = fyb = None
        if self.cavity:
            self.p, residual = self._project(u, v)
        else:
            if self.kick is not None and self.t < self.spec.numerics.trigger_t:
                v += dt * self.kick

            # convective outflow, vortices bounce back otherwise
            u[-1, :] -= dt * self.spec.flow.u_inf * (u[-1, :] - u[-2, :]) / h

            if self.own_u is not None:
                fxb, fyb = np.zeros(self.n_bodies), np.zeros(self.n_bodies)

            # sum over the passes, the last one alone is about 5% of the pressure
            total_p = np.zeros_like(self.p)
            for _ in range(self.spec.numerics.penalty_iters):
                su, sv = u.sum(), v.sum()
                if fxb is None:
                    u *= self.decay_u
                    v *= self.decay_v
                else:
                    du, dv = u.copy(), v.copy()
                    u *= self.decay_u
                    v *= self.decay_v
                    du -= u
                    dv -= v
                    fxb += np.bincount(self.own_u, du.ravel(), self.n_bodies) * h**2 / dt
                    fyb += np.bincount(self.own_v, dv.ravel(), self.n_bodies) * h**2 / dt
                fx -= (u.sum() - su) * h**2 / dt
                fy -= (v.sum() - sv) * h**2 / dt
                p, residual = self._project(u, v)
                total_p += p
            self.p = total_p
            if fxb is not None:
                self.fx_body, self.fy_body = fxb.tolist(), fyb.tolist()
            elif self.n_bodies:
                self.fx_body, self.fy_body = [fx], [fy]
        self.t += dt
        self.step_count += 1

        self.max_div = float(np.abs(residual).max())
        peak = float(max(np.abs(u).max(), np.abs(v).max()))
        if not np.isfinite(peak):
            raise FloatingPointError(
                f"solution blew up at t={self.t:.4g} (step {self.step_count}); "
                f"cfl target {self.spec.time.cfl_target}, "
                f"diffusion number {self.diffusion_number:.3f}"
            )
        self.max_cfl = peak * dt / h
        return fx, fy

    def coefficients(self, fx: float, fy: float) -> tuple[float, float]:
        q = 0.5 * self.spec.flow.u_inf**2 * self.h_ref
        return fx / q, fy / q

    def body_coefficients(self, fx_body, fy_body) -> list[tuple[float, float]]:
        q = 0.5 * self.spec.flow.u_inf**2
        return [(fx / (q * hr), fy / (q * hr))
                for fx, fy, hr in zip(fx_body, fy_body, self.h_ref_body)]

    def centreline_profiles(self):
        uc = 0.5 * (self.u[:-1, :] + self.u[1:, :])
        vc = 0.5 * (self.v[:, :-1] + self.v[:, 1:])
        i = self.nx // 2
        j = self.ny // 2
        y = (np.arange(self.ny) + 0.5) * self.h
        x = (np.arange(self.nx) + 0.5) * self.h
        u_vert = 0.5 * (uc[i - 1, :] + uc[i, :]) if self.nx % 2 == 0 else uc[i, :]
        v_horz = 0.5 * (vc[:, j - 1] + vc[:, j]) if self.ny % 2 == 0 else vc[:, j]
        return x, y, u_vert, v_horz
