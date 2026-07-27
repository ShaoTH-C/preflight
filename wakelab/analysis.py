from __future__ import annotations

import numpy as np


def strouhal(t: np.ndarray, cl: np.ndarray, u_inf: float = 1.0, d: float = 1.0):
    n = cl.size
    if n < 64:
        return None, 0.0
    dt = float(np.mean(np.diff(t)))
    sig = cl - cl.mean()
    sig = sig * np.hanning(n)
    spec = np.abs(np.fft.rfft(sig)) ** 2
    freq = np.fft.rfftfreq(n, dt)
    spec[0] = 0.0
    k = int(np.argmax(spec))
    if k == 0 or k >= spec.size - 1:
        return None, 0.0

    a, b, c = spec[k - 1], spec[k], spec[k + 1]
    denom = a - 2 * b + c
    shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
    f = freq[k] + shift * (freq[1] - freq[0])

    med = np.median(spec[spec > 0]) if np.any(spec > 0) else 0.0
    prom = float(b / med) if med > 0 else 0.0
    return float(f * d / u_inf), prom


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


def summarise(t, cd, cl, mask):
    t, cd, cl = np.asarray(t)[mask], np.asarray(cd)[mask], np.asarray(cl)[mask]
    if t.size == 0:
        return {}
    st, prom = strouhal(t, cl)
    return {
        "cd_mean": float(cd.mean()),
        "cd_rms": float(cd.std()),
        "cd_max": float(cd.max()),
        "cl_mean": float(cl.mean()),
        "cl_rms": float(cl.std()),
        "cl_max": float(cl.max()),
        "st": st,
        "_prominence": prom,
        "_cycles": cycles_in_window(t, st),
    }
