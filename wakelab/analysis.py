from __future__ import annotations

import numpy as np


# Any trend ends up in bins 1 and 2
PEAK_MIN_BIN = 3


def _detrend(x):
    i = np.arange(x.size, dtype=float)
    i -= i.mean()
    xc = x - x.mean()
    return xc - i * ((i @ xc) / (i @ i))


def strouhal(t: np.ndarray, cl: np.ndarray, u_inf: float = 1.0, d: float = 1.0):
    n = cl.size
    if n < 64:
        return None, 0.0
    dt = float(np.mean(np.diff(t)))
    sig = _detrend(cl)

    # a straight line detrends to rounding noise
    raw2 = float(((cl - cl.mean()) ** 2).sum())
    if raw2 <= 0.0 or float((sig**2).sum()) <= 1e-24 * raw2:
        return None, 0.0

    sig = sig * np.hanning(n)
    spec = np.abs(np.fft.rfft(sig)) ** 2
    freq = np.fft.rfftfreq(n, dt)
    spec[0] = 0.0

    total = float(spec.sum())
    last = spec.size - 1
    if total <= 0.0 or PEAK_MIN_BIN + 2 > last:
        return None, 0.0
    # the top bin is two samples per cycle, skip it
    k = PEAK_MIN_BIN + int(np.argmax(spec[PEAK_MIN_BIN:last - 1]))

    a, b, c = spec[k - 1], spec[k], spec[k + 1]
    # in log power a Hanning lobe is close to a parabola
    shift = 0.0
    if a > 0.0 and b > 0.0 and c > 0.0:
        la, lb, lc = np.log(a), np.log(b), np.log(c)
        denom = la - 2 * lb + lc
        if denom != 0.0:
            shift = 0.5 * (la - lc) / denom
    f = freq[k] + shift * (freq[1] - freq[0])

    return float(f * d / u_inf), float((a + b + c) / total)


def cycles_in_window(t: np.ndarray, st: float | None, u_inf: float = 1.0, d: float = 1.0):
    if not st or st <= 0 or t.size < 2:
        return 0.0
    return float((t[-1] - t[0]) * st * u_inf / d)


def recirculation_length(u, h, body_x, body_y, d):
    j = int(round(body_y / h - 0.5))
    line = 0.5 * (u[:-1, j] + u[1:, j])
    x = (np.arange(line.size) + 0.5) * h
    rear = body_x + d / 2

    tail = np.where(x > rear)[0]
    if tail.size == 0:
        return None
    seg_x, seg_u = x[tail], line[tail]
    sign_change = np.where((seg_u[:-1] < 0) & (seg_u[1:] >= 0))[0]
    if sign_change.size == 0:
        return None
    i = sign_change[0]
    frac = -seg_u[i] / (seg_u[i + 1] - seg_u[i])
    x_re = seg_x[i] + frac * (seg_x[i + 1] - seg_x[i])
    return float((x_re - rear) / d)


SEP_RADII = (1.0, 1.5, 2.0, 2.5)  # in cells off the surface
SEP_SPREAD_LIMIT = 1.0  # degrees


def _sample(field, x, y, x0, y0, h):
    fi = np.clip((x - x0) / h, 0.0, field.shape[0] - 1.0)
    fj = np.clip((y - y0) / h, 0.0, field.shape[1] - 1.0)
    i = np.clip(np.floor(fi).astype(int), 0, field.shape[0] - 2)
    j = np.clip(np.floor(fj).astype(int), 0, field.shape[1] - 2)
    a, b = fi - i, fj - j
    return ((1 - a) * (1 - b) * field[i, j] + a * (1 - b) * field[i + 1, j]
            + (1 - a) * b * field[i, j + 1] + a * b * field[i + 1, j + 1])


def _separation_at(u, v, h, body_x, body_y, d, k, n=721):
    r = 0.5 * d + k * h
    th = np.linspace(0.0, np.pi, n)  # 0 at the rear stagnation point
    x, y = body_x + r * np.cos(th), body_y + r * np.sin(th)
    us = _sample(u, x, y, 0.0, 0.5 * h, h)
    vs = _sample(v, x, y, 0.5 * h, 0.0, h)
    ut = -us * np.sin(th) + vs * np.cos(th)

    cross = np.where((ut[:-1] > 0) & (ut[1:] <= 0))[0]
    if cross.size == 0:
        return None
    i = cross[0]
    frac = ut[i] / (ut[i] - ut[i + 1])
    return float(np.degrees(th[i] + frac * (th[i + 1] - th[i])))


def separation_angle(u, v, h, body_x, body_y, d, radii=SEP_RADII):
    per_k = {float(k): _separation_at(u, v, h, body_x, body_y, d, k) for k in radii}
    got = [a for a in per_k.values() if a is not None]
    spread = float(max(got) - min(got)) if len(got) > 1 else None
    resolved = len(got) == len(per_k) and spread is not None and spread <= SEP_SPREAD_LIMIT
    return {
        "per_k": per_k,
        "spread_deg": spread,
        "angle_deg": float(np.mean(got)) if resolved else None,
        "resolved": resolved,
    }


def summarise(t, cd, cl, mask):
    t, cd, cl = np.asarray(t)[mask], np.asarray(cd)[mask], np.asarray(cl)[mask]
    if t.size == 0:
        return {}
    st, frac = strouhal(t, cl)
    return {
        "cd_mean": float(cd.mean()),
        "cd_rms": float(cd.std()),
        "cd_max": float(cd.max()),
        "cl_mean": float(cl.mean()),
        "cl_rms": float(cl.std()),
        "cl_max": float(cl.max()),
        "st": st,
        "_peak_fraction": frac,
        "_cycles": cycles_in_window(t, st),
    }
