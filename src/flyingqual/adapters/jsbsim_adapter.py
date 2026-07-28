from __future__ import annotations

import io
import os
import sys
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import dataclass, field

import numpy as np

from ..lti import StateSpace
from ..modes import G_FPS2

# (property to set, property to read back, step)
LONGITUDINAL_AXES = (
    ("ic/u-fps", "velocities/u-fps", 0.5),
    ("ic/w-fps", "velocities/w-fps", 0.5),
    ("ic/q-rad_sec", "velocities/q-rad_sec", 5e-3),
    ("ic/theta-rad", "attitude/theta-rad", 5e-3),
)
STATE_NAMES = ("u_fps", "w_fps", "q_rad_s", "theta_rad")
LATERAL_AXES = (
    ("ic/v-fps", "velocities/v-fps", 0.5),
    ("ic/p-rad_sec", "velocities/p-rad_sec", 5e-3),
    ("ic/r-rad_sec", "velocities/r-rad_sec", 5e-3),
    ("ic/phi-rad", "attitude/phi-rad", 5e-3),
)
LATERAL_STATE_NAMES = ("v_fps", "p_rad_s", "r_rad_s", "phi_rad")
ELEVATOR = "fcs/elevator-cmd-norm"
THROTTLE = "fcs/throttle-cmd-norm[0]"
AILERON = "fcs/aileron-cmd-norm"
RUDDER = "fcs/rudder-cmd-norm"


@dataclass
class LinearizationResult:
    sys: StateSpace
    model: str
    altitude_ft: float
    kcas: float
    x0: np.ndarray
    u0: dict[str, float]
    trim_residual: float
    theta_dot_row_error: float
    augmented: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def trustworthy(self) -> bool:
        return self.trim_residual < 1e-2 and self.theta_dot_row_error < 1e-6


@dataclass
class LateralLinearizationResult:
    sys: StateSpace
    model: str
    altitude_ft: float
    kcas: float
    x0: np.ndarray
    x0_longitudinal: np.ndarray
    u0: dict[str, float]
    trim_residual: float
    phi_dot_row_error: float
    augmented: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def trustworthy(self) -> bool:
        return self.trim_residual < 1e-2 and self.phi_dot_row_error < 1e-6


@contextmanager
def _quiet_stdout():
    # FGFDMExec prints a banner in its constructor, to sys.stdout and straight to fd 1
    sys.stdout.flush()
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        with redirect_stdout(io.StringIO()):
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(devnull)
        os.close(saved)


def _fdm(model: str, debug: int = 0, quiet: bool = True):
    import jsbsim

    with _quiet_stdout() if quiet else nullcontext():
        fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(debug)
    if not fdm.load_model(model):
        raise ValueError(f"JSBSim could not load model {model!r}")
    return fdm


def available_models() -> list[str]:
    import jsbsim

    root = os.path.join(jsbsim.get_default_root_dir(), "aircraft")
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


PITCH_AUGMENTATION_HINTS = ("pitch-damper", "pitch-sas", "pitch-cas", "q-feedback",
                            "pitch-rate-feedback", "pitch-washout")
LATERAL_AUGMENTATION_HINTS = ("yaw-damper", "roll-damper", "yaw-sas", "roll-sas", "yaw-cas",
                              "roll-cas", "roll-rate-command", "yaw-scheduler")


def augmentation_report(model: str) -> dict:
    fdm = _fdm(model)
    names = [ln.split()[0] for ln in fdm.query_property_catalog("fcs/").splitlines() if ln.strip()]
    low = [n.lower() for n in names]
    pitch = sorted({n for n in low if any(h in n for h in PITCH_AUGMENTATION_HINTS)})
    lateral = sorted({n for n in low if any(h in n for h in LATERAL_AUGMENTATION_HINTS)})
    return {
        "n_fcs_properties": len(names),
        "pitch_augmentation": pitch,
        "lateral_augmentation": lateral,
        "pitch_augmented": bool(pitch),
        "lateral_augmented": bool(lateral),
    }


def trim(model: str, altitude_ft: float, kcas: float, gamma_deg: float = 0.0):
    fdm = _fdm(model)
    fdm["ic/h-sl-ft"] = altitude_ft
    fdm["ic/vc-kts"] = kcas
    fdm["ic/gamma-deg"] = gamma_deg
    fdm["propulsion/set-running"] = -1          # without this, thrust is 0 and trim fails
    fdm.run_ic()
    fdm.do_trim(1)                              # 1 = longitudinal
    x0 = np.array([fdm[p] for _, p, _ in LONGITUDINAL_AXES])
    u0 = {ELEVATOR: fdm[ELEVATOR], THROTTLE: fdm[THROTTLE]}
    return fdm, x0, u0, fdm["position/h-sl-ft"]


def _drive(fdm, axes, x, u, alt_ft, integrate_step):
    # integrate_step=True reads one run() late, an O(dt) error the tests measure
    fdm["ic/h-sl-ft"] = alt_ft
    for (icp, _, _), v in zip(axes, x, strict=True):
        fdm[icp] = float(v)
    fdm["propulsion/set-running"] = -1
    if not integrate_step:
        for k, v in u.items():
            fdm[k] = v
    fdm.run_ic()
    if integrate_step:
        for k, v in u.items():
            fdm[k] = v
        fdm.run()


def _evaluate(fdm, x, u, alt_ft, integrate_step: bool = False):
    _drive(fdm, LONGITUDINAL_AXES, x, u, alt_ft, integrate_step)
    achieved = np.array([fdm[p] for _, p, _ in LONGITUDINAL_AXES])
    phi = fdm["attitude/phi-rad"]
    xdot = np.array([
        fdm["accelerations/udot-ft_sec2"],
        fdm["accelerations/wdot-ft_sec2"],
        fdm["accelerations/qdot-rad_sec2"],
        fdm["velocities/q-rad_sec"] * np.cos(phi),
    ])
    return achieved, xdot, phi


def linearize(model: str, altitude_ft: float, kcas: float, gamma_deg: float = 0.0,
              step_scale: float = 1.0, elevator_step: float = 5e-3,
              integrate_step: bool = False) -> LinearizationResult:
    fdm, x0, u0, alt0 = trim(model, altitude_ft, kcas, gamma_deg)
    _, f0, phi0 = _evaluate(fdm, x0, u0, alt0, integrate_step)

    cols = []
    for j, (_, _, hbase) in enumerate(LONGITUDINAL_AXES):
        h = hbase * step_scale
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h
        xm[j] -= h
        ap, fp, _ = _evaluate(fdm, xp, u0, alt0, integrate_step)
        am, fm, _ = _evaluate(fdm, xm, u0, alt0, integrate_step)
        dx = ap[j] - am[j]                       # achieved, can differ from the commanded 2h
        if abs(dx) < 1e-12:
            raise RuntimeError(
                f"perturbing {LONGITUDINAL_AXES[j][0]} did not move the state; "
                "the ic round-trip is not taking effect"
            )
        cols.append((fp - fm) / dx)
    A = np.column_stack(cols)

    up = dict(u0)
    up[ELEVATOR] += elevator_step
    um = dict(u0)
    um[ELEVATOR] -= elevator_step
    _, bp, _ = _evaluate(fdm, x0, up, alt0, integrate_step)
    _, bm, _ = _evaluate(fdm, x0, um, alt0, integrate_step)
    B = ((bp - bm) / (2 * elevator_step)).reshape(4, 1)

    notes = []
    rep = augmentation_report(model)
    aug = rep["pitch_augmented"]
    if aug:
        notes.append(f"pitch augmentation detected ({', '.join(rep['pitch_augmentation'])}); "
                     "this is airframe + augmentation, not bare airframe")
    if rep["lateral_augmentation"]:
        notes.append(f"lateral augmentation present ({', '.join(rep['lateral_augmentation'])}); "
                     "does not affect the longitudinal result")
    resid = float(np.linalg.norm(f0[:3]))
    if resid > 1e-2:
        notes.append(f"trim residual {resid:.3g} after ic round-trip; likely a prop/piston "
                     "model whose engine state does not survive re-initialisation")

    return LinearizationResult(
        sys=StateSpace(A, B, state_names=STATE_NAMES, input_names=("elevator_cmd",)),
        model=model, altitude_ft=altitude_ft, kcas=kcas, x0=x0, u0=u0,
        trim_residual=resid,
        theta_dot_row_error=float(abs(A[3, 2] - np.cos(phi0))),
        augmented=aug, notes=notes,
    )


def _evaluate_lateral(fdm, x_long, x_lat, u, alt_ft, integrate_step: bool = False):
    # set u, w, q, theta again as well, their drift would count as lateral
    _drive(fdm, LONGITUDINAL_AXES + LATERAL_AXES, np.concatenate([x_long, x_lat]), u,
           alt_ft, integrate_step)
    achieved = np.array([fdm[p] for _, p, _ in LATERAL_AXES])
    p, r, phi = achieved[1], achieved[2], achieved[3]
    theta = fdm["attitude/theta-rad"]
    q = fdm["velocities/q-rad_sec"]
    xdot = np.array([
        fdm["accelerations/vdot-ft_sec2"],
        fdm["accelerations/pdot-rad_sec2"],
        fdm["accelerations/rdot-rad_sec2"],
        p + np.tan(theta) * (q * np.sin(phi) + r * np.cos(phi)),
    ])
    return achieved, xdot, theta


def linearize_lateral(model: str, altitude_ft: float, kcas: float, gamma_deg: float = 0.0,
                      step_scale: float = 1.0, aileron_step: float = 5e-3,
                      rudder_step: float = 5e-3,
                      integrate_step: bool = False) -> LateralLinearizationResult:
    fdm, xl0, u0, alt0 = trim(model, altitude_ft, kcas, gamma_deg)
    u0 = dict(u0)
    u0[AILERON] = fdm[AILERON]
    u0[RUDDER] = fdm[RUDDER]
    x0 = np.array([fdm[p] for _, p, _ in LATERAL_AXES])
    x0, f0, theta0 = _evaluate_lateral(fdm, xl0, x0, u0, alt0, integrate_step)

    cols = []
    for j, (_, _, hbase) in enumerate(LATERAL_AXES):
        h = hbase * step_scale
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h
        xm[j] -= h
        ap, fp, _ = _evaluate_lateral(fdm, xl0, xp, u0, alt0, integrate_step)
        am, fm, _ = _evaluate_lateral(fdm, xl0, xm, u0, alt0, integrate_step)
        dx = ap[j] - am[j]                       # achieved, can differ from the commanded 2h
        if abs(dx) < 1e-12:
            raise RuntimeError(
                f"perturbing {LATERAL_AXES[j][0]} did not move the state; "
                "the ic round-trip is not taking effect"
            )
        cols.append((fp - fm) / dx)
    A = np.column_stack(cols)

    bcols = []
    for surface, step in ((AILERON, aileron_step), (RUDDER, rudder_step)):
        up, um = dict(u0), dict(u0)
        up[surface] += step
        um[surface] -= step
        _, bp, _ = _evaluate_lateral(fdm, xl0, x0, up, alt0, integrate_step)
        _, bm, _ = _evaluate_lateral(fdm, xl0, x0, um, alt0, integrate_step)
        bcols.append((bp - bm) / (2 * step))
    B = np.column_stack(bcols)

    notes = []
    rep = augmentation_report(model)
    aug = rep["lateral_augmented"]
    if aug:
        notes.append(f"lateral augmentation detected ({', '.join(rep['lateral_augmentation'])}); "
                     "this is airframe + augmentation, not bare airframe, and a yaw damper "
                     "lands directly on the dutch roll")
    if rep["pitch_augmented"]:
        notes.append(f"pitch augmentation present ({', '.join(rep['pitch_augmentation'])}); "
                     "does not affect the lateral result")
    resid = float(np.linalg.norm(f0[:3]))
    if resid > 1e-2:
        notes.append(f"lateral trim residual {resid:.3g} after ic round-trip; the "
                     "linearization is about a point the model is not actually at")
    gravity_row = float(abs(A[0, 3] - G_FPS2 * np.cos(theta0)))
    if gravity_row > 0.05 * G_FPS2:
        notes.append(f"A[0,3] = {A[0, 3]:.4g} against g cos(theta0) = "
                     f"{G_FPS2 * np.cos(theta0):.4g}; the phi column is not behaving like "
                     "gravity and the perturbation is suspect")

    return LateralLinearizationResult(
        sys=StateSpace(A, B, state_names=LATERAL_STATE_NAMES,
                       input_names=("aileron_cmd", "rudder_cmd")),
        model=model, altitude_ft=altitude_ft, kcas=kcas, x0=x0, x0_longitudinal=xl0, u0=u0,
        trim_residual=resid,
        phi_dot_row_error=float(abs(A[3, 1] - 1.0)),
        augmented=aug, notes=notes,
    )


def richardson_check(model: str, altitude_ft: float, kcas: float,
                     scales=(4.0, 2.0, 1.0, 0.5, 0.25)) -> dict:
    out = {}
    for s in scales:
        out[s] = linearize(model, altitude_ft, kcas, step_scale=s).sys.A
    ref = out[min(scales)]
    spread = {s: float(np.max(np.abs(out[s] - ref))) for s in scales}
    return {"A_by_scale": out, "max_abs_diff_vs_finest": spread}
