# F = -[ d/dt int_V u dV + oint u(u.n) dS + oint p n dS - oint (tau.n) dS ]
#     + int_V f_disc dV

from __future__ import annotations


def cell_u(u):
    return 0.5 * (u[:-1, :] + u[1:, :])


def cell_v(v):
    return 0.5 * (v[:, :-1] + v[:, 1:])


class ControlVolume:
    def __init__(self, nx: int, ny: int, h: float, nu: float, box: tuple[int, int, int, int],
                 disk_fu=None, disk_fv=None):
        i1, i2, j1, j2 = box
        if not (1 <= i1 < i2 <= nx - 1 and 1 <= j1 < j2 <= ny - 1):
            raise ValueError(f"control volume {box} touches the domain boundary")
        self.i1, self.i2, self.j1, self.j2 = box
        self.h, self.nu = h, nu
        self._prev = None
        self.disk = self._disk_inside(disk_fu, disk_fv)

    def _disk_inside(self, fu, fv):
        if fu is None:
            return 0.0, 0.0
        is_, js = slice(self.i1, self.i2), slice(self.j1, self.j2)
        return (float(cell_u(fu)[is_, js].sum()) * self.h**2,
                float(cell_v(fv)[is_, js].sum()) * self.h**2)

    @staticmethod
    def around(body_x: float, body_y: float, d: float, h: float,
               nx: int, ny: int, pad: float = 2.5):
        def clamp(v, lo, hi):
            return int(max(lo, min(hi, v)))

        r = pad * d
        i1 = clamp(round((body_x - r) / h), 1, nx - 2)
        i2 = clamp(round((body_x + r) / h), i1 + 1, nx - 1)
        j1 = clamp(round((body_y - r) / h), 1, ny - 2)
        j2 = clamp(round((body_y + r) / h), j1 + 1, ny - 1)
        return i1, i2, j1, j2

    def force(self, u, v, p, dt):
        # None the first time, the unsteady term needs two samples
        h, nu = self.h, self.nu
        i1, i2, j1, j2 = self.i1, self.i2, self.j1, self.j2
        js, is_ = slice(j1, j2), slice(i1, i2)

        uc, vc = cell_u(u), cell_v(v)
        vol_u = uc[is_, js].sum() * h**2
        vol_v = vc[is_, js].sum() * h**2

        if self._prev is None:
            self._prev = (vol_u, vol_v)
            return None
        dudt = (vol_u - self._prev[0]) / dt
        dvdt = (vol_v - self._prev[1]) / dt
        self._prev = (vol_u, vol_v)

        v_l = 0.25 * (v[i1 - 1, j1:j2] + v[i1, j1:j2]
                      + v[i1 - 1, j1 + 1:j2 + 1] + v[i1, j1 + 1:j2 + 1])
        v_r = 0.25 * (v[i2 - 1, j1:j2] + v[i2, j1:j2]
                      + v[i2 - 1, j1 + 1:j2 + 1] + v[i2, j1 + 1:j2 + 1])
        p_l = 0.5 * (p[i1 - 1, js] + p[i1, js])
        p_r = 0.5 * (p[i2 - 1, js] + p[i2, js])

        dudx_l = (u[i1 + 1, js] - u[i1 - 1, js]) / (2 * h)
        dudx_r = (u[i2 + 1, js] - u[i2 - 1, js]) / (2 * h)
        dvdx_l = (vc[i1, js] - vc[i1 - 1, js]) / h
        dvdx_r = (vc[i2, js] - vc[i2 - 1, js]) / h
        dudy_l = (u[i1, j1 + 1:j2 + 1] - u[i1, j1 - 1:j2 - 1]) / (2 * h)
        dudy_r = (u[i2, j1 + 1:j2 + 1] - u[i2, j1 - 1:j2 - 1]) / (2 * h)

        flux_x = ((u[i2, js] ** 2 - u[i1, js] ** 2)).sum() * h
        flux_y = (u[i2, js] * v_r - u[i1, js] * v_l).sum() * h
        pres_x = (p_r - p_l).sum() * h
        visc_x = nu * 2.0 * (dudx_r - dudx_l).sum() * h
        visc_y = nu * ((dvdx_r + dudy_r) - (dvdx_l + dudy_l)).sum() * h

        u_b = 0.25 * (u[i1:i2, j1 - 1] + u[i1 + 1:i2 + 1, j1 - 1]
                      + u[i1:i2, j1] + u[i1 + 1:i2 + 1, j1])
        u_t = 0.25 * (u[i1:i2, j2 - 1] + u[i1 + 1:i2 + 1, j2 - 1]
                      + u[i1:i2, j2] + u[i1 + 1:i2 + 1, j2])
        p_b = 0.5 * (p[is_, j1 - 1] + p[is_, j1])
        p_t = 0.5 * (p[is_, j2 - 1] + p[is_, j2])

        dudy_b = (uc[is_, j1] - uc[is_, j1 - 1]) / h
        dudy_t = (uc[is_, j2] - uc[is_, j2 - 1]) / h
        dvdy_b = (v[is_, j1 + 1] - v[is_, j1 - 1]) / (2 * h)
        dvdy_t = (v[is_, j2 + 1] - v[is_, j2 - 1]) / (2 * h)
        dvdx_b = (v[i1 + 1:i2 + 1, j1] - v[i1 - 1:i2 - 1, j1]) / (2 * h)
        dvdx_t = (v[i1 + 1:i2 + 1, j2] - v[i1 - 1:i2 - 1, j2]) / (2 * h)

        flux_x += (u_t * v[is_, j2] - u_b * v[is_, j1]).sum() * h
        flux_y += ((v[is_, j2] ** 2 - v[is_, j1] ** 2)).sum() * h
        pres_y = (p_t - p_b).sum() * h
        visc_x += nu * ((dudy_t + dvdx_t) - (dudy_b + dvdx_b)).sum() * h
        visc_y += nu * 2.0 * (dvdy_t - dvdy_b).sum() * h

        fx = -(dudt + flux_x + pres_x - visc_x) + self.disk[0]
        fy = -(dvdt + flux_y + pres_y - visc_y) + self.disk[1]
        return fx, fy
