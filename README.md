<div align="center">

# preflight

A 2D wind tunnel in the browser and a MIL-F-8785C flying-qualities check.

[Live demo](https://shaoth-c.github.io/preflight/) | [Wind tunnel](wakelab) | [Flying qualities](flyingqual)

<img src="wakelab/docs/street.webp" width="900" alt="vortex street behind a cylinder at Re = 100, vorticity in blue and red">

</div>

Two tools for an aircraft that is still on paper. The wind tunnel shows what the parts do to each
other's flow. The flying-qualities check says whether the airframe meets the handling requirements.

<table>
<tr>
<td width="50%"><img src="wakelab/docs/wing-tail.webp" alt="vortices from a wing rolling over a tail"></td>
<td width="50%"><img src="wakelab/docs/propeller.png" alt="propeller wash around a fuselage"></td>
</tr>
<tr>
<td>NACA 0012 tail behind a NACA 2412 wing, Re = 800</td>
<td>propeller wash over a fuselage, Re = 400</td>
</tr>
</table>

## Wind tunnel

2D Navier-Stokes on the GPU, live in the page. Put a wing ahead of a tail, drag either of them, and
the flow starts over from there.

- cylinders, squares, ellipses, rectangles, NACA 4- and 5-digit sections, or any `.dat` from
  [airfoiltools.com](http://airfoiltools.com)
- propellers as actuator discs
- drag and lift for each body and the shedding frequency, while the flow runs
- nineteen checks on the grid, the domain, the time step and the averaging, shown next to the numbers
- the setup is in the address bar, so a run can be sent as a link

[preflight](https://shaoth-c.github.io/preflight/) needs a browser with WebGPU, which current
Chrome, Edge and Safari have. From source, with Node:

```bash
cd wakelab/web
npm install
npm run dev
```

The same solver in Python, with a desktop window, is in [wakelab/](wakelab).

## Flying-qualities check

From a [JSBSim](https://github.com/JSBSim-Team/jsbsim) model or a flight log to a Level 1, 2 or 3
for both axes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="flyingqual/docs/img/envelope_dark.png">
  <img src="flyingqual/docs/img/envelope_light.png" alt="B747 short-period damping and Level over altitude and airspeed">
</picture>

- short period and phugoid, Dutch roll, roll mode and spiral
- 60 requirements from the 1980 text, each with its paragraph and page
- error bars go through to the Level, so a borderline aircraft comes out as borderline
- ArduPilot `.log` and `.bin`, or a CSV with a column mapping

```bash
cd flyingqual
pip install -e ".[jsbsim,ardupilot,plot]"
flyingqual model B747 --alt 20000 --kcas 350
python examples/log_demo.py --write flight.log    # a synthetic flight
flyingqual log flight.log
```

Python 3.10 or newer, numpy and scipy, nothing to compile. More in [flyingqual/](flyingqual).

## Validation

| | |
|---|---|
| wind tunnel, cavity profiles of [Ghia et al. (1982)](https://doi.org/10.1016/0021-9991(82)90058-4) at Re = 100, 400 and 1000, one misprinted point left out | within 0.014 of the lid speed |
| wind tunnel, Python and WebGPU after 20 steps, 400 pressure sweeps | velocity to 6e-6, force to 3e-6 |
| wind tunnel, force on the body and momentum balance around it | 0.006% to 0.07% apart |
| flying qualities, modes of 5 systems in 24 state orders | 120 of 120 identified |
| flying qualities, short period out of a synthetic log at 25 to 100 Hz | within 2% |
| flying qualities, B747 modes and the ranges in Etkin & Reid | inside |

[MIT](LICENSE). Not for certification or airworthiness release.
