# Architecture

Two front ends, a JSBSim model and a flight log, each produce a `StateSpace` and a statement of
how far to trust it. Everything after that is shared.

```
  adapters/jsbsim_adapter   trim, perturb ic/*, central-difference Jacobian
                                                                        \
                                                                         > StateSpace
                                                                        /
  log/read -> resample -> audit -> identify   output-error fit of a short-period model

  StateSpace -> modes -> metrics -> classify -> Verdict
                            specdb ---^
```

| module | owns | does not know |
|---|---|---|
| `lti` | state space, eigenvalues, frequency response, zeros | what an aircraft is |
| `modes` | which eigenvalue is which mode, both axes | what a Level is |
| `metrics` | CAP, dropback, bandwidth | what a Level is |
| `specdb` | thresholds with paragraph and page, boundary geometry | any model |
| `classify` | the verdict and its uncertainty | where a number came from |
| `adapters/` | JSBSim | |
| `log/` | logs, from bytes to a `StateSpace` | |
| `cli` | arguments, formatting, exit codes | any of the maths |

`adapters/` and `log/` are imported on first use, so the core runs on numpy and scipy alone.

## Units and axes

- US customary in the state space, like MIL-F-8785C and JSBSim: ft/s, rad/s, rad,
  `g = 32.174 ft/s²`. ArduPilot logs m/s and degrees, `log/resample.py` converts on the way in.
- n/alpha is g per radian.
- Longitudinal states are [u, w, q, theta] with w positive down, lateral ones [v, p, r, phi] with
  inputs [aileron, rudder]. `LongitudinalIndex` and `LateralIndex` name them.
- Category (A, B, C) is the flight phase, Class (I, II-L, II-C, III, IV) is the airframe. Where the
  specification splits Class II, a bare `II` is refused.
- Level 1 lies inside Level 2 inside Level 3.

## Refusals

An estimator that cannot support a number returns `log.contract.Unavailable` with the metric, the
reason and what would fix it. It is falsy, so it cannot be mistaken for a measurement.

- The specification states no requirement: a coupled roll-spiral in Category A, for example.
  `model` exits 2.
- The mode is not in the spectrum: a coupled roll-spiral has no `tau_R` and no spiral `T2`.
- The log does not excite it. `log` exits 2 when nothing is supported on either axis. The spiral
  always comes from a model.

## Fitting a log

`log/audit.py` measures the achieved sample rate, the gaps, the power in 0.3 to 5 Hz and the
coherence between elevator and pitch rate. `log/identify.py` then fits every doublet on its own by
output error, and the scatter between the fits is the sigma. `log/freefit.py` fits a free response,
`log/passive.py` takes trim, saturation, tracking and the roll mode from ordinary flying.

`log/synth.py` writes logs from models with planted roots on both axes, and the tests recover them.

## JSBSim

- Set the state through `ic/*` and `run_ic()`. Writing `velocities/u-fps` has no effect.
- Read the derivative at the initial condition. One `run()` later the Z_de of the B747 is 22% low.
- `propulsion/set-running = -1` before the trim, or it stops at "udot doesn't appear to be
  trimmable".
