from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..lti import StateSpace


@dataclass
class Channel:
    name: str
    t: np.ndarray
    data: dict[str, np.ndarray]
    nominal_rate_hz: float

    def __len__(self) -> int:
        return len(self.t)


@dataclass
class FlightLog:
    channels: dict[str, Channel] = field(default_factory=dict)
    source: str = "synthetic"
    truth: dict | None = None

    @property
    def duration_s(self) -> float:
        if not self.channels:
            return 0.0
        return max(c.t[-1] for c in self.channels.values() if len(c))

    def __repr__(self) -> str:
        chans = ", ".join(f"{k}@{v.nominal_rate_hz:g}Hz" for k, v in self.channels.items())
        return f"FlightLog({self.source}, {self.duration_s:.0f}s, {chans})"


def doublet_train(t: np.ndarray, n: int = 8, amplitude: float = 0.15,
                  pulse_s: float = 0.7, hold_s: float = 4.5, start_s: float = 3.0):
    u = np.zeros_like(t)
    period = 2 * pulse_s + hold_s
    for k in range(n):
        t0 = start_s + k * period
        u[(t >= t0) & (t < t0 + pulse_s)] = amplitude
        u[(t >= t0 + pulse_s) & (t < t0 + 2 * pulse_s)] = -amplitude
    return u


def cruise_input(t: np.ndarray, amplitude: float = 0.03, seed: int = 0):
    rng = np.random.default_rng(seed)
    u = np.zeros_like(t)
    for f in (0.03, 0.06, 0.11, 0.15):
        u += rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return amplitude * u / np.max(np.abs(u))


def _simulate(sys: StateSpace, u: np.ndarray, dt: float, process_noise: float = 0.0,
              seed: int = 0, x0: np.ndarray | None = None) -> np.ndarray:
    from scipy.linalg import expm

    n = sys.n_states
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = sys.A
    M[:n, n:] = sys.B[:, :1]
    Md = expm(M * dt)
    Ad, Bd = Md[:n, :n], Md[:n, n:]

    rng = np.random.default_rng(seed)
    x = np.zeros((len(u), n))
    if x0 is not None:
        x[0] = np.asarray(x0, float).ravel()[:n]
    for k in range(1, len(u)):
        x[k] = Ad @ x[k - 1] + (Bd @ np.atleast_1d(u[k - 1]))
        if process_noise:
            g = np.zeros(n)
            g[1] = rng.standard_normal() * process_noise
            x[k] += g
    return x


def synth_log(sys: StateSpace, u0_fps: float = 100.0, duration_s: float = 90.0,
              input_kind: str = "doublet", att_rate_hz: float = 25.0,
              imu_rate_hz: float = 50.0, aetr_rate_hz: float = 25.0,
              gyro_noise_deg_s: float = 0.3, att_noise_deg: float = 0.15,
              process_noise: float = 0.0, stagger: bool = True,
              seed: int = 0, n_doublets: int = 8,
              x0: np.ndarray | None = None) -> FlightLog:
    dt = 1.0 / max(att_rate_hz, imu_rate_hz, aetr_rate_hz) / 8.0
    t = np.arange(0.0, duration_s, dt)

    if input_kind == "doublet":
        u = doublet_train(t, n=n_doublets)
    elif input_kind == "cruise":
        u = cruise_input(t, seed=seed)
    elif input_kind == "quiet":
        u = np.zeros_like(t)
    else:
        raise ValueError(f"unknown input_kind {input_kind!r}")

    x = _simulate(sys, u, dt, process_noise=process_noise, seed=seed, x0=x0)
    rng = np.random.default_rng(seed + 1)

    def sample(rate_hz, offset_s):
        grid = np.arange(offset_s, duration_s, 1.0 / rate_hz)
        idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
        return grid, idx

    off = (0.0, 0.007, 0.013) if stagger else (0.0, 0.0, 0.0)

    t_att, i_att = sample(att_rate_hz, off[0])
    theta = np.degrees(x[i_att, 3]) + rng.standard_normal(len(i_att)) * att_noise_deg
    att = Channel("ATT", t_att, {
        "Pitch": theta,
        "Roll": rng.standard_normal(len(i_att)) * att_noise_deg,
        "Yaw": np.zeros(len(i_att)),
        "DesPitch": np.zeros(len(i_att)),
        "DesRoll": np.zeros(len(i_att)),
    }, att_rate_hz)

    t_imu, i_imu = sample(imu_rate_hz, off[1])
    q = x[i_imu, 2] + rng.standard_normal(len(i_imu)) * np.radians(gyro_noise_deg_s)
    imu = Channel("IMU", t_imu, {
        "GyrX": rng.standard_normal(len(i_imu)) * np.radians(gyro_noise_deg_s),
        "GyrY": q,
        "GyrZ": rng.standard_normal(len(i_imu)) * np.radians(gyro_noise_deg_s),
    }, imu_rate_hz)

    t_ae, i_ae = sample(aetr_rate_hz, off[2])
    aetr = Channel("AETR", t_ae, {
        "Ail": np.zeros(len(i_ae)),
        "Elev": u[i_ae],
        "Rudd": np.zeros(len(i_ae)),
        "Thr": np.full(len(i_ae), 0.5),
    }, aetr_rate_hz)

    t_ct, i_ct = sample(10.0, 0.003)
    ctun = Channel("CTUN", t_ct, {
        "As": u0_fps * 0.3048 + x[i_ct, 0] * 0.3048,
        "NavPitch": np.zeros(len(i_ct)),
        "NavRoll": np.zeros(len(i_ct)),
    }, 10.0)

    return FlightLog(
        channels={"ATT": att, "IMU": imu, "AETR": aetr, "CTUN": ctun},
        source=f"synthetic/{input_kind}",
        truth={
            "A": sys.A.copy(), "B": sys.B.copy(), "u0_fps": u0_fps,
            "input_kind": input_kind, "process_noise": process_noise,
            "gyro_noise_deg_s": gyro_noise_deg_s, "stagger_s": off,
            "x0": None if x0 is None else np.asarray(x0, float).copy(),
            "regime": "transient" if (x0 is not None and not process_noise) else
                      ("ambient" if process_noise else "forced"),
        },
    )


G_FPS2 = 32.174


def _longitudinal_A(x_u, z_u, z_w, m_w, m_q, u0_fps, g=G_FPS2):
    return np.array([
        [x_u, 0.0, 0.0, -g],
        [z_u, z_w, u0_fps, 0.0],
        [0.0, m_w, m_q, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])


def planted_longitudinal(wn_sp=4.0, zeta_sp=0.6, wn_ph=0.25, zeta_ph=0.08,
                         u0_fps=100.0, m_de=-12.0, tol=1e-9) -> StateSpace:
    # the textbook formulas miss zeta_ph by 25-94%, so solve for the derivatives
    from scipy.optimize import least_squares

    target = np.polymul([1.0, 2 * zeta_sp * wn_sp, wn_sp ** 2],
                        [1.0, 2 * zeta_ph * wn_ph, wn_ph ** 2])

    def residual(p):
        x_u, z_u, z_w, m_w, m_q = p
        return np.poly(_longitudinal_A(x_u, z_u, z_w, m_w, m_q, u0_fps)) - target

    guess = np.array([
        -2.0 * zeta_ph * wn_ph,
        -(wn_ph ** 2) * u0_fps / G_FPS2,
        -2.0 * zeta_sp * wn_sp,
        -(wn_sp ** 2) / u0_fps,
        -2.0 * zeta_sp * wn_sp,
    ])
    sol = least_squares(residual, guess, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    A = _longitudinal_A(*sol.x, u0_fps)

    got = np.polyval(np.abs(residual(sol.x)), 1.0)
    if np.max(np.abs(residual(sol.x))) > 1e-6 * max(1.0, np.max(np.abs(target))):
        raise RuntimeError(
            f"could not place the requested modes (residual {got:.2e}); "
            "the requested (wn, zeta) pair may not be reachable by this structure"
        )

    B = np.array([[0.0], [0.0], [m_de], [0.0]])
    sys = StateSpace(A, B, state_names=("u", "w", "q", "theta"),
                     input_names=("elevator",))

    from ..lti import pair_eigenvalues
    osc = sorted((m for m in pair_eigenvalues(sys.eig()) if m.is_oscillatory),
                 key=lambda m: m.wn_rad_s)
    if len(osc) != 2:
        raise RuntimeError(f"expected two oscillatory modes, got {len(osc)}")
    ph, sp = osc
    for name, got_v, want in (("wn_ph", ph.wn_rad_s, wn_ph), ("zeta_ph", ph.zeta, zeta_ph),
                              ("wn_sp", sp.wn_rad_s, wn_sp), ("zeta_sp", sp.zeta, zeta_sp)):
        if abs(got_v - want) > max(tol, 1e-6 * abs(want)):
            raise RuntimeError(f"planted {name}={got_v:.6g}, requested {want:.6g}")
    return sys
