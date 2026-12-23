# wakelab

The wind tunnel of preflight. 2D and in real time in the browser on WebGPU, with a Python solver for
the same cases.

[Open preflight](https://shaoth-c.github.io/preflight/)

![vortices leaving a stalled NACA 2412 wing at 18 degrees and Re = 1000](docs/stall.webp)

- Incompressible Navier-Stokes by [Chorin's projection method](https://doi.org/10.1090/S0025-5718-1968-0242392-2)
  on a staggered grid, in compute shaders
- Bodies by [volume penalisation](https://doi.org/10.1007/s002110050401), so there is no mesh to
  rebuild when one is dragged somewhere else
- Cylinders, squares, ellipses, rectangles, NACA 4- and 5-digit sections, and Selig or Lednicer
  `.dat` files from [airfoiltools.com](http://airfoiltools.com)
- Propellers as [actuator discs](https://doi.org/10.5194/wes-8-1853-2023), side view or top view
- Drag and lift of every body, shedding frequency from the spectrum of the lift
- Nineteen checks on grid, domain, time step and averaging, each with its threshold

![the page on a cylinder at Re = 100, with drag, lift and shedding frequency](docs/hero.png)

## How to run

The page needs a browser with WebGPU:

```bash
cd web
npm install
npm run dev
```

Drag bodies and propellers on the canvas or set them in the sidebar. The address bar follows along,
so a run can be sent as a link. On Windows, set the browser to High performance under Settings,
System, Display, Graphics if it picks the integrated GPU.

The Python solver runs on the CPU and needs Python 3.11 or newer:

```bash
pip install -e .          # numpy and scipy
pip install -e ".[app]"   # and Qt
wakelab-app               # the tunnel in a desktop window
```

```python
import wakelab

spec = wakelab.CaseSpec(
    name="cylinder",
    domain=wakelab.Domain(lx=20.0, ly=12.0, nx=320, ny=192),
    body=wakelab.Body(kind="circle", x=6.0, y=6.0, d=1.0),
    flow=wakelab.Flow(re=100.0),
    time=wakelab.Time(t_end=200.0, t_stats_start=120.0),
)
result = wakelab.run(spec)
print(result.scalars.cd_mean, result.validity.verdict)   # 1.3840 MARGINAL, after a few minutes
```

## The verdict

`result.validity.checks` lists what was measured against which threshold, and the verdict is the
worst of them. `python bench/checks.py` prints the table.

| | |
|---|---|
| `OK` | every check passes |
| `MARGINAL` | the value still moves with the grid or the domain |
| `INVALID` | a check failed |
| `UNVALIDATED` | the grid is fine and the case is outside what a 2D laminar solver predicts, a cylinder at Re = 5000 for example |

## Benchmarks

Lid-driven cavity against the centreline profiles of [Ghia, Ghia and Shin
(1982)](https://doi.org/10.1016/0021-9991(82)90058-4), largest deviation in lid speeds, from
`python bench/cavity.py 100:128 400:128 1000:192`:

| Re | grid | u | v |
|---|---|---|---|
| 100 | 128² | 0.0042 | 0.0087 |
| 400 | 128² | 0.0059 | 0.0053 |
| 1000 | 192² | 0.0042 | 0.0136 |

The table of 1982 has a misprint at Re = 400, x = 0.9063. It reads -0.23827, [Marchi, Suero and
Araki (2009)](https://doi.org/10.1590/S1678-58782009000300004) have -0.385 there and this solver
-0.382, so that station is left out.

Python against the browser, from `python bench/compare_impls.py` with `npm run dev -- --port 5177`
running:

| | |
|---|---|
| velocity after 20 steps, 400 pressure sweeps | 6e-6 |
| force after 20 steps, 400 pressure sweeps | 3e-6 |
| cylinder drag in a developed vortex street, 24 sweeps | 1.3550 and 1.3560 |

Steps per second in the browser, 240x160 cells, 24 sweeps:

| GeForce RTX 4060 | Intel UHD |
|---|---|
| 553 | 33 |

The scheme, the units and the layout of the code are in [ARCHITECTURE.md](ARCHITECTURE.md).

[MIT](../LICENSE)
