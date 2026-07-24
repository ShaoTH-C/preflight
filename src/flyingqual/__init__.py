from __future__ import annotations

__version__ = "0.2.0"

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
    LongitudinalIndex,
    LongitudinalModes,
    ModePair,
    identify_longitudinal,
    n_per_alpha,
    t_theta2,
)
from .specdb import ScalarRequirement, TracedBoundary, scalar_ladder

__all__ = [
    "Bandwidth", "Classification", "Dropback", "LongitudinalIndex", "LongitudinalModes",
    "Mode", "ModePair", "ScalarRequirement", "StateSpace", "TracedBoundary", "Verdict",
    "__version__", "bandwidth_and_phase_delay", "boundary_crossing_width", "cap",
    "classify_point", "classify_scalar", "combine", "gibson_dropback",
    "identify_longitudinal", "n_per_alpha", "pair_eigenvalues", "scalar_ladder", "specdb",
    "t_theta2", "zeros_of",
]
