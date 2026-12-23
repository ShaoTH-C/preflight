# flyingqual

## Introduction

flyingqual checks an aircraft against MIL-F-8785C, the US military specification for the flying
qualities of piloted airplanes. It takes a [JSBSim](https://github.com/JSBSim-Team/jsbsim) model or
a flight log, finds the modes of the airframe and gives each of them a Level, from 1 (clearly
adequate) to 3 (still controllable).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/envelope_dark.png">
  <img src="docs/img/envelope_light.png" alt="B747 over altitude and airspeed, short-period damping on the left and its Level on the right">
</picture>
</p>

Features include:

* Short period and phugoid, Dutch roll, roll mode, spiral and the coupled roll-spiral
* 60 requirements for flight phase Categories A to C and all aircraft Classes, each with its
  paragraph and page
* Control anticipation parameter, Gibson dropback, bandwidth and phase delay
* Error bars that carry through to the Level
* ArduPilot `.log` and `.bin`, and CSV with a column mapping
* Sweeps over altitude and airspeed
* `--json` on every command, and exit codes a Makefile can use

## Installation

Python 3.10 or newer. Every dependency is a wheel, so there is nothing to compile.

```bash
pip install -e ".[jsbsim,ardupilot,plot]"
```

numpy and scipy are always installed. The extras add JSBSim, `.bin` logs and the figures.

## Usage

### A JSBSim model

```bash
flyingqual model B747 --alt 20000 --kcas 350
flyingqual model B747 --alt 20000 --kcas 350 --axis lat --json
flyingqual envelope B747
flyingqual spec --category B --class I
```

`--sigma` is the model error on the damping ratios. When it is large enough to decide the answer,
the verdict is `WITHIN_DIGITIZATION_UNCERTAINTY` instead of a Level. This is part of
`python examples/demo.py`:

```
B747 at 20000 ft, 350 KCAS
  short period : wn = 1.7145 rad/s, zeta = 0.4384

  the same aircraft, classified with three assumptions about model error:
    assume no model error      -> LEVEL_1
    model error sigma = 0.02   -> LEVEL_1
    model error sigma = 0.1    -> WITHIN_DIGITIZATION_UNCERTAINTY
```

The exit code is 1 for an uncertain verdict or a bad trim, and 2 when there is nothing to classify.
Piston and propeller models lose their engine state in the trim and exit with 1 too.

### A flight log

```bash
python examples/log_demo.py --write flight.log    # synthetic, 90 s of elevator doublets
flyingqual log flight.log
```

The log is checked for excitation before anything is fitted. A mode it cannot show is left out,
with the reason and the manoeuvre to fly for it:

| fly | and get |
|---|---|
| anything | trim against airspeed, surface saturation, autopilot tracking, phugoid, roll mode from turn entries |
| 90 s of elevator doublets | short period, with a sigma from the scatter between them |
| a rudder doublet | Dutch roll |

`ATT`, `IMU` and `AETR` need 25 Hz or more for the short period.

### Python

```python
from flyingqual import classify_scalar, identify_longitudinal, scalar_ladder
from flyingqual.adapters.jsbsim_adapter import linearize

lon = identify_longitudinal(linearize("B747", 20000, 350).sys)
ladder = scalar_ladder("zeta_sp", category="B", aircraft_class="I")
print(classify_scalar(lon.short_period.zeta, ladder, value_sigma=0.10).verdict)
```

## Results

| | |
|---|---|
| B747 modes against the ranges in Etkin & Reid | inside |
| CAP identity `wn²/(n/alpha)` on planted values | 1.8e-16 |
| modes of 5 systems in 24 state orders | 120 of 120 |
| short period from a synthetic log at 25 to 100 Hz | within 2% |
| Dutch roll from a synthetic log | wn within 2%, zeta within 8% |
| 95% interval on the short period: calm, light and moderate turbulence | covers 100%, 95%, 89% |

The short period comes from an output-error fit. The closed-form regression is about 300 times
faster and reads 107% high at 25 Hz.

## The requirements

Read off the [everyspec.com scan of MIL-F-8785C](https://everyspec.com/MIL-SPECS/MIL-SPECS-MIL-F/MIL-F-8785C_5295/)
(5 November 1980): short-period damping (Table IV), phugoid (3.2.1.2), Dutch roll (Table VI), roll
mode (Table VII), spiral (Table VIII) and coupled roll-spiral (3.3.1.4). The CAP regions of figure 2
are rectangles through Table IV and the values printed on the figure.

[ARCHITECTURE.md](ARCHITECTURE.md) has the modules, units and axes.

## License

[MIT](../LICENSE). Not for certification or airworthiness release.
