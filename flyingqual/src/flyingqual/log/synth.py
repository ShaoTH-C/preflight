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


def turn_entry_train(t: np.ndarray, n: int = 8, amplitude: float = 0.02,
                     roll_in_s: float = 4.5, hold_s: float = 8.0, gap_s: float = 6.0,
                     start_s: float = 4.0):
    # roll_in_s has to outlast the 4 s window of detect_turn_entries
    u = np.zeros_like(t)
    period = 2 * roll_in_s + hold_s + gap_s
    for k in range(n):
        t0 = start_s + k * period
        t1 = t0 + roll_in_s + hold_s
        u[(t >= t0) & (t < t0 + roll_in_s)] = amplitude
        u[(t >= t1) & (t < t1 + roll_in_s)] = -amplitude
    return u


def _bank_demand(t: np.ndarray, bank_deg: float, n: int, roll_in_s: float, hold_s: float,
                 gap_s: float, start_s: float) -> np.ndarray:
    d = np.zeros_like(t)
    period = 2 * roll_in_s + hold_s + gap_s
    for k in range(n):
        t0 = start_s + k * period
        t1 = t0 + roll_in_s + hold_s
        rise = (t >= t0) & (t < t0 + roll_in_s)
        d[rise] = bank_deg * (t[rise] - t0) / roll_in_s
        d[(t >= t0 + roll_in_s) & (t < t1)] = bank_deg
        fall = (t >= t1) & (t < t1 + roll_in_s)
        d[fall] = bank_deg * (1.0 - (t[fall] - t1) / roll_in_s)
    return d


def cruise_input(t: np.ndarray, amplitude: float = 0.03, seed: int = 0):
    rng = np.random.default_rng(seed)
    u = np.zeros_like(t)
    for f in (0.03, 0.06, 0.11, 0.15):
        u += rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return amplitude * u / np.max(np.abs(u))


def _simulate(sys: StateSpace, u: np.ndarray, dt: float, process_noise: float = 0.0,
              seed: int = 0, x0: np.ndarray | None = None,
              gust_state: int = 1) -> np.ndarray:
    from scipy.linalg import expm

    n = sys.n_states
    U = np.asarray(u, float)
    U = U.reshape(-1, 1) if U.ndim == 1 else U
    m = U.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = sys.A
    M[:n, n:] = sys.B[:, :m]
    Md = expm(M * dt)
    Ad, Bd = Md[:n, :n], Md[:n, n:]

    rng = np.random.default_rng(seed)
    x = np.zeros((len(U), n))
    if x0 is not None:
        x[0] = np.asarray(x0, float).ravel()[:n]
    for k in range(1, len(U)):
        x[k] = Ad @ x[k - 1] + (Bd @ U[k - 1])
        if process_noise:
            # w, or v on the lateral model
            g = np.zeros(n)
            g[gust_state] = rng.standard_normal() * process_noise
            x[k] += g
    return x


def _apply_clock_offsets(channels: dict[str, Channel],
                         offsets: dict[str, float] | None) -> dict[str, float]:
    if not offsets:
        return {}
    unknown = sorted(set(offsets) - set(channels))
    if unknown:
        raise ValueError(f"clock_offsets names channels not in this log: {unknown}")
    for name, shift in offsets.items():
        ch = channels[name]
        channels[name] = Channel(ch.name, np.asarray(ch.t, float) + float(shift),
                                 ch.data, ch.nominal_rate_hz)
    return {k: float(v) for k, v in offsets.items()}


def synth_log(sys: StateSpace, u0_fps: float = 100.0, duration_s: float = 90.0,
              input_kind: str = "doublet", att_rate_hz: float = 25.0,
              imu_rate_hz: float = 50.0, aetr_rate_hz: float = 25.0,
              gyro_noise_deg_s: float = 0.3, att_noise_deg: float = 0.15,
              process_noise: float = 0.0, stagger: bool = True,
              seed: int = 0, n_doublets: int = 8,
              x0: np.ndarray | None = None,
              clock_offsets: dict[str, float] | None = None) -> FlightLog:
    """input_kind is "doublet", "cruise" or "quiet"."""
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

    channels = {"ATT": att, "IMU": imu, "AETR": aetr, "CTUN": ctun}
    planted_offsets = _apply_clock_offsets(channels, clock_offsets)

    return FlightLog(
        channels=channels,
        source=f"synthetic/{input_kind}",
        truth={
            "A": sys.A.copy(), "B": sys.B.copy(), "u0_fps": u0_fps,
            "input_kind": input_kind, "process_noise": process_noise,
            "gyro_noise_deg_s": gyro_noise_deg_s, "stagger_s": off,
            "clock_offsets": planted_offsets,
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


def _lateral_A(y_v, l_v, l_p, l_r, n_v, n_p, n_r, u0_fps, g=G_FPS2):
    return np.array([
        [y_v, 0.0, -u0_fps, g],
        [l_v, l_p, l_r, 0.0],
        [n_v, n_p, n_r, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])


def planted_lateral(wn_dr=2.5, zeta_dr=0.15, tau_roll_s=0.5, lambda_spiral_per_s=-0.02,
                    u0_fps=100.0, l_da=12.0, l_dr=1.5, n_da=-0.4, n_dr=-2.5, y_dr=12.0,
                    tol=1e-9) -> StateSpace:
    # seven unknowns for four coefficients, the guess keeps it near a real airframe
    from scipy.optimize import least_squares

    target = np.polymul(
        [1.0, 2 * zeta_dr * wn_dr, wn_dr ** 2],
        np.polymul([1.0, 1.0 / tau_roll_s], [1.0, -lambda_spiral_per_s]))

    def A_of(p):
        return _lateral_A(*p, u0_fps)

    def residual(p):
        return np.poly(A_of(p)) - target

    two_zw = 2.0 * zeta_dr * wn_dr
    y_v = -0.4 * two_zw
    n_r = -0.6 * two_zw
    n_v = (wn_dr ** 2 - y_v * n_r) / u0_fps
    guess = np.array([y_v, -2.0 * n_v, -1.0 / tau_roll_s, 0.25, n_v, -0.03, n_r])

    sol = least_squares(residual, guess, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    A = A_of(sol.x)

    worst = float(np.max(np.abs(residual(sol.x))))
    if worst > 1e-6 * max(1.0, float(np.max(np.abs(target)))):
        raise RuntimeError(
            f"could not place the requested modes (residual {worst:.2e}); "
            "the requested roots may not be reachable by this structure")

    B = np.array([[0.0, y_dr], [l_da, l_dr], [n_da, n_dr], [0.0, 0.0]])
    sys = StateSpace(A, B, state_names=("v", "p", "r", "phi"),
                     input_names=("aileron", "rudder"))

    from ..lti import pair_eigenvalues
    modes = pair_eigenvalues(sys.eig())
    osc = [m for m in modes if m.is_oscillatory]
    real = sorted((m for m in modes if not m.is_oscillatory),
                  key=lambda m: m.eigenvalue.real)
    if len(osc) != 1 or len(real) != 2:
        raise RuntimeError(
            f"expected one oscillatory pair and two real roots, got {len(osc)} and "
            f"{len(real)}; the requested roots coalesced")
    dr, (roll, spiral) = osc[0], real
    for name, got_v, want in (("wn_dr", dr.wn_rad_s, wn_dr), ("zeta_dr", dr.zeta, zeta_dr),
                              ("tau_roll_s", -1.0 / roll.eigenvalue.real, tau_roll_s),
                              ("lambda_spiral", spiral.eigenvalue.real,
                               lambda_spiral_per_s)):
        if abs(got_v - want) > max(tol, 1e-6 * abs(want)):
            raise RuntimeError(f"planted {name}={got_v:.6g}, requested {want:.6g}")

    w = np.linalg.eigvals(A)
    part = _participation(A)
    for name, lam, states, floor in (("dutch roll", dr.eigenvalue, (0, 2), 0.80),
                                     ("roll", roll.eigenvalue, (1,), 0.60),
                                     ("spiral", spiral.eigenvalue, (3,), 0.60)):
        share = _mode_participation(part, w, lam, states)
        if share < floor:
            raise RuntimeError(
                f"{name} carries only {share:.2f} of its participation in the states it is "
                f"named for, needed {floor:.2f}; the solver left the physical branch")
    return sys


def _participation(A: np.ndarray) -> np.ndarray:
    _, V = np.linalg.eig(A)
    W = np.linalg.inv(V)
    p = np.abs(V.T * W)
    return p / p.sum(axis=1, keepdims=True)


def _mode_participation(part: np.ndarray, w: np.ndarray, lam: complex,
                        states: tuple[int, ...]) -> float:
    k = int(np.argmin(np.abs(w - lam)))
    return float(sum(part[k, i] for i in states))


def _roll_tau(sys: StateSpace) -> float:
    real = sorted(w.real for w in sys.eig() if abs(w.imag) < 1e-9)
    return float(-1.0 / real[0]) if real and real[0] < 0 else float("nan")


def synth_log_lateral(sys: StateSpace, u0_fps: float = 100.0, duration_s: float = 180.0,
                      input_kind: str = "turn", att_rate_hz: float = 25.0,
                      imu_rate_hz: float = 50.0, aetr_rate_hz: float = 25.0,
                      gyro_noise_deg_s: float = 0.3, att_noise_deg: float = 0.15,
                      accel_noise_ms2: float = 0.3, process_noise: float = 0.0,
                      stagger: bool = True, seed: int = 0, n_doublets: int = 8,
                      bank_deg: float = 25.0, aileron: float | None = None,
                      rudder_coordination: float = 0.5, doublet_hold_s: float = 20.0,
                      max_bank_deg: float = 60.0, x0: np.ndarray | None = None,
                      clock_offsets: dict[str, float] | None = None) -> FlightLog:
    dt = 1.0 / max(att_rate_hz, imu_rate_hz, aetr_rate_hz) / 8.0
    t = np.arange(0.0, duration_s, dt)

    roll_in_s, hold_s, gap_s, start_s = 4.5, 8.0, 6.0, 4.0
    tau_roll = -1.0 / sys.A[1, 1]
    if aileron is None:
        # steady roll rate is L_da * tau_roll * aileron
        aileron = float(np.radians(bank_deg) / roll_in_s / (sys.B[1, 0] * tau_roll))
    demand = np.zeros_like(t)

    if input_kind == "turn":
        ail = turn_entry_train(t, n=n_doublets, amplitude=aileron, roll_in_s=roll_in_s,
                               hold_s=hold_s, gap_s=gap_s, start_s=start_s)
        # only part of it, a coordinated turn has nothing to measure
        rud = -rudder_coordination * (sys.B[2, 0] / sys.B[2, 1]) * ail
        demand = _bank_demand(t, bank_deg, n_doublets, roll_in_s, hold_s, gap_s, start_s)
    elif input_kind == "aileron":
        ail = doublet_train(t, n=n_doublets, amplitude=aileron * 4.0,
                            hold_s=doublet_hold_s)
        rud = np.zeros_like(t)
    elif input_kind == "rudder":
        ail = np.zeros_like(t)
        rud = doublet_train(t, n=n_doublets, hold_s=doublet_hold_s)
    elif input_kind == "quiet":
        ail = rud = np.zeros_like(t)
    else:
        raise ValueError(f"unknown input_kind {input_kind!r}")

    u = np.column_stack([ail, rud])
    x = _simulate(sys, u, dt, process_noise=process_noise, seed=seed, x0=x0, gust_state=0)
    rng = np.random.default_rng(seed + 1)

    bank = float(np.max(np.abs(np.degrees(x[:, 3]))))
    if bank > max_bank_deg:
        raise RuntimeError(
            f"bank reached {bank:.0f} deg, outside the small-angle range this linear model "
            f"is valid over, so the log would not be a flight. Most likely the planted "
            f"spiral is divergent and nothing is correcting it over {duration_s:.0f} s: "
            "shorten the record, plant a convergent spiral, or raise max_bank_deg if the "
            "excursion is what you are testing")

    p, r, phi = x[:, 1], x[:, 2], x[:, 3]
    # v_dot + u0*r - g*phi, what the accelerometer reads
    accy_fps2 = (x @ sys.A[0] + u @ sys.B[0]) + u0_fps * r - G_FPS2 * phi

    def sample(rate_hz, offset_s):
        grid = np.arange(offset_s, duration_s, 1.0 / rate_hz)
        idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
        return grid, idx

    off = (0.0, 0.007, 0.013) if stagger else (0.0, 0.0, 0.0)

    t_att, i_att = sample(att_rate_hz, off[0])
    yaw = np.degrees(np.cumsum(r) * dt)[i_att] % 360.0
    att = Channel("ATT", t_att, {
        "Pitch": rng.standard_normal(len(i_att)) * att_noise_deg,
        "Roll": np.degrees(phi[i_att]) + rng.standard_normal(len(i_att)) * att_noise_deg,
        "Yaw": yaw,
        "DesPitch": np.zeros(len(i_att)),
        "DesRoll": demand[i_att],
    }, att_rate_hz)

    t_imu, i_imu = sample(imu_rate_hz, off[1])
    gyro = np.radians(gyro_noise_deg_s)
    imu = Channel("IMU", t_imu, {
        "GyrX": p[i_imu] + rng.standard_normal(len(i_imu)) * gyro,
        "GyrY": rng.standard_normal(len(i_imu)) * gyro,
        "GyrZ": r[i_imu] + rng.standard_normal(len(i_imu)) * gyro,
        "AccY": accy_fps2[i_imu] * 0.3048
                + rng.standard_normal(len(i_imu)) * accel_noise_ms2,
        "AccZ": -9.80665 / np.cos(phi[i_imu])
                + rng.standard_normal(len(i_imu)) * accel_noise_ms2,
    }, imu_rate_hz)

    t_ae, i_ae = sample(aetr_rate_hz, off[2])
    aetr = Channel("AETR", t_ae, {
        "Ail": ail[i_ae],
        "Elev": np.zeros(len(i_ae)),
        "Rudd": rud[i_ae],
        "Thr": np.full(len(i_ae), 0.5),
    }, aetr_rate_hz)

    t_ct, i_ct = sample(10.0, 0.003)
    ctun = Channel("CTUN", t_ct, {
        "As": np.full(len(i_ct), u0_fps * 0.3048),
        "NavPitch": np.zeros(len(i_ct)),
        "NavRoll": np.zeros(len(i_ct)),
    }, 10.0)

    channels = {"ATT": att, "IMU": imu, "AETR": aetr, "CTUN": ctun}
    planted_offsets = _apply_clock_offsets(channels, clock_offsets)

    return FlightLog(
        channels=channels,
        source=f"synthetic-lateral/{input_kind}",
        truth={
            "A": sys.A.copy(), "B": sys.B.copy(), "u0_fps": u0_fps, "axis": "lateral",
            "input_kind": input_kind, "process_noise": process_noise,
            "gyro_noise_deg_s": gyro_noise_deg_s, "accel_noise_ms2": accel_noise_ms2,
            "stagger_s": off, "clock_offsets": planted_offsets,
            "tau_roll_s": _roll_tau(sys), "aileron": float(aileron),
            "bank_demand_deg": float(bank_deg) if input_kind == "turn" else 0.0,
            "rudder_coordination": float(rudder_coordination),
            "x0": None if x0 is None else np.asarray(x0, float).copy(),
            "regime": "transient" if (x0 is not None and not process_noise) else
                      ("ambient" if process_noise else "forced"),
        },
    )
