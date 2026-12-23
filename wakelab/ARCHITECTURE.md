# Architecture

Two implementations of the same solver. `contract/` is the only thing they share.

```
contract/              CaseSpec and Result
  contracts.py         Python side
  contract.ts          TypeScript side, same fields

wakelab/               Python solver
  solver.py            MAC grid, projection, penalisation, actuator discs
  poisson.py           direct DCT solve
  forces.py            control-volume momentum balance
  geometry.py          shapes, NACA sections, coordinate files, SDF, volume fraction
  validity.py          the checks
  analysis.py          window statistics, Strouhal, recirculation bubble
  cases.py             CaseSpec -> Result
  refdata.py           literature values, each with a source
  app/                 desktop window (PySide6, optional)

web/                   WebGPU solver and page
  src/solver/          WGSL kernels, GPU orchestration, field rendering
  src/ui/              controls, canvas, result panel, page text in English and Chinese
  src/geometry/        mirror of geometry.py
  src/validity.ts      mirror of validity.py

bench/                 benchmark cases and the source of the thresholds
```

`tests/test_crosscheck.py` compares every field and string of every check between the two sides,
`bench/compare_impls.py` compares the velocity fields and the forces.

## Numerics

Projection method (Chorin) on a uniform staggered grid.

```
u* = u^n + Δt(-N(u^n) + νL(u^n))        AB2 time advance
∇²p = ∇·u*/Δt                            pressure Poisson
u^{n+1} = u* - Δt∇p                      projection
```

- Convection is second-order central blended with upwind, diffusion is explicit.
- Pressure is Neumann at the inlet and the walls and Dirichlet at the outlet. Python solves it
  directly, the browser runs red-black SOR with a fixed number of sweeps.
- Bodies are Brinkman volume penalisation, `-χ(x)(u - u_s)/η`, integrated exactly over the step.
- `penalty_iters` repeats projection and penalisation. Going from 1 to 4 takes the velocity left
  inside a body from 4.7% to 0.28% of the free stream (`bench/ib.py`).
- The measured order in time is 2.02 to 2.07 in the cavity and 1.0 to 1.2 with a body, where the
  penalisation is Lie-split and the outflow is a convective condition.
- A symmetric case is nudged into shedding by `numerics.trigger_t` and `trigger_amp`.

## Units and signs

- `d = 1`, `u_inf = 1`, `rho = 1`, so `nu = 1/Re`, time is in `d/u_inf` and the Strouhal number is
  the shedding frequency itself.
- `Cd = Fx / (0.5 * u_inf^2 * H)` with `H` the projected height. A circle has `H = d`, a square at
  45° has `H = sqrt(2) d`. NACA sections use the chord.
- `u` is `(nx+1, ny)`, `v` is `(nx, ny+1)`, `p` is `(nx, ny)` with density divided out.
- A positive `angle_deg` is nose up and gives positive Cl.
- The thrust coefficient of a disc is a 2D one. `Disk.momentum_to_2d` converts from momentum theory.

## Forces

The momentum that the penalisation removes, and a momentum balance over a box around the body. The
two come out 0.006% to 0.07% apart in a developed vortex street.

## Checks

Each one returns `{id, status, measured, threshold, note, ref}`.

| id | what it measures |
|---|---|
| `resolution_body`, `resolution_bl` | cells across the narrowest body dimension, and across δ≈D/√Re |
| `blockage` | D/H |
| `domain_upstream`, `domain_downstream` | length ahead of and behind the body in diameters |
| `cfl`, `diffusion_number` | max\|u\|Δt/h, and νΔt/h² (AB2 ceiling 0.125) |
| `divergence` | max\|∇·u\| after projection, Python |
| `pressure_residual` | what SOR leaves behind, browser |
| `body_leakage` | velocity left inside the solid |
| `statistics`, `shedding_peak` | shedding cycles in the window, share of the lift spectrum in the peak |
| `geometry` | rasterised area against the nominal one |
| `force_consistency` | the gap between the two force routes |
| `multi_body` | more than one body, look at the per-body numbers |
| `actuator_disc`, `disc_resolution` | a propeller is in the case, and cells across it |
| `plan_view` | what holds in a top slice and what does not |
| `section_regime`, `physics_regime` | whether the 2D assumption holds for this shape at this Re |

A threshold or text that changes in `validity.py` changes in `web/src/validity.ts` too, or
`tests/test_crosscheck.py` fails. A new field in `contracts.py` goes into `contract.ts` with a new
`SCHEMA_VERSION`.

## Geometry

```
circle, square, ellipse, rect          ┐
NACA 4- and 5-digit                    ├─→ SDF → volume fraction χ → solver
coordinate files (Selig, Lednicer)     ┘
```

Several bodies are the min of their SDFs. The ellipse distance is exact, by Newton: at aspect 0.1
the area is 0.61% out, against 11.25% with a scaled circle. NACA sections have a closed trailing
edge, a4 = -0.1036.
