from __future__ import annotations

__version__ = "0.3.0"

from . import specdb
from .classify import (
    Classification,
    Verdict,
    boundary_crossing_width,
    classify_point,
    classify_scalar,
    combine,
)
from .lti import Mode, StateSpace, pair_eigenvalues, zeros_of
from .metrics import Bandwidth, Dropback, bandwidth_and_phase_delay, cap, gibson_dropback
from .modes import (
    LateralIndex,
    LateralModes,
    LongitudinalIndex,
    LongitudinalModes,
    ModePair,
    identify_lateral,
    identify_longitudinal,
    n_per_alpha,
    spiral_time_to_double_s,
    t_theta2,
    tau_roll_s,
)
from .specdb import ScalarRequirement, TracedBoundary, scalar_ladder

__all__ = [
    "Bandwidth", "Classification", "Dropback", "LateralIndex", "LateralModes",
    "LongitudinalIndex", "LongitudinalModes", "Mode", "ModePair", "ScalarRequirement",
    "StateSpace", "TracedBoundary", "Verdict", "__version__", "bandwidth_and_phase_delay",
    "boundary_crossing_width", "cap", "classify_point", "classify_scalar", "combine",
    "gibson_dropback", "identify_lateral", "identify_longitudinal", "n_per_alpha",
    "pair_eigenvalues", "scalar_ladder", "specdb", "spiral_time_to_double_s", "t_theta2",
    "tau_roll_s", "zeros_of",
]
