import type { Body, CaseSpec, Check, Validity } from '@contract';
import { bodies, cellSize, lRef, worst } from '@contract';
import { contour } from './geometry/shapes';
import { CYLINDER_3D_ONSET_RE, GHIA_CITE } from './refdata';

// python pads the exponent to two digits
function exponential(x: number): string {
  return x.toExponential(2).replace(/e([+-])(\d)$/, 'e$10$2');
}

function band(
  value: number | null | undefined, ok: number, marginal: number, higherIsBetter: boolean,
): Check['status'] {
  if (value === null || value === undefined) return 'UNVALIDATED';
  if (!Number.isFinite(value)) return 'INVALID';
  if (higherIsBetter) {
    if (value >= ok) return 'OK';
    return value >= marginal ? 'MARGINAL' : 'INVALID';
  }
  if (value <= ok) return 'OK';
  return value <= marginal ? 'MARGINAL' : 'INVALID';
}

function narrowest(body: Body): [number, number] {
  const poly = contour(body);
  if (poly === null) return [body.d, body.d];
  let xlo = Infinity;
  let xhi = -Infinity;
  let ylo = Infinity;
  let yhi = -Infinity;
  for (const [px, py] of poly) {
    xlo = Math.min(xlo, px);
    xhi = Math.max(xhi, px);
    ylo = Math.min(ylo, py);
    yhi = Math.max(yhi, py);
  }
  return [Math.min(xhi - xlo, yhi - ylo) * body.d, body.d];
}

function resolution(spec: CaseSpec, h: number): Check[] {
  if (!spec.body) return [];
  const d = spec.body.d;
  const all = bodies(spec);
  let [span, ownD] = narrowest(all[0]);
  for (const b of all.slice(1)) {
    const [s, o] = narrowest(b);
    if (s < span) {
      span = s;
      ownD = o;
    }
  }
  const nBody = span / h;
  const thin = span < 0.5 * ownD;
  const which = all.length === 1 ? '' : ' (the narrowest body, not the first)';
  const delta = d / Math.sqrt(spec.flow.re);
  return [
    {
      id: 'resolution_body',
      status: band(nBody, 20.0, 10.0, true),
      measured: nBody,
      threshold: '>=20 cells across the narrowest part of the body (>=10 marginal)',
      note: thin
        ? 'the thickness, not the chord: this section is '
          + `${(span / ownD).toFixed(3)} of its nominal size across${which}`
        : `a staircased body is a different body${which}`,
      ref: 'PROVISIONAL: replace with the value the grid study earns',
    },
    {
      id: 'resolution_bl',
      status: band(delta / h, 3.0, 1.5, true),
      measured: delta / h,
      threshold: '>=3 cells in delta ~ d/sqrt(Re)',
      note: 'under ~1 cell the wall layer is not resolved and Cd is decided by the grid',
      ref: 'PROVISIONAL',
    },
  ];
}

function domain(spec: CaseSpec): Check[] {
  if (!spec.body) return [];
  const dom = spec.domain;
  const all = bodies(spec);
  const blockage = Math.max(...all.map((b) => b.d / dom.ly));
  const upstream = Math.min(...all.map((b) => b.x / b.d));
  const downstream = Math.min(...all.map((b) => (dom.lx - b.x) / b.d));
  const worst = all.length === 1 ? '' : ' (the worst body, not the first)';

  return [
    {
      id: 'blockage',
      status: band(blockage, 0.05, 0.10, false),
      measured: blockage,
      threshold: '<=5% of the channel height (<=10% marginal)',
      note: 'confinement accelerates the flow past the body and inflates Cd' + worst,
      ref: 'standard wind-tunnel blockage practice',
    },
    {
      id: 'domain_upstream',
      status: band(upstream, 8.0, 6.0, true),
      measured: upstream,
      threshold: '>=8 d ahead of the body (>=6 marginal)',
      note: "the inlet must sit outside the body's upstream influence; moving it "
        + 'from 4 d to 8 d moved Cd by 7.9% at Re=40, which is larger than any '
        + 'other domain effect measured here' + worst,
      ref: 'bench, Re=40 12 cells/d ly=16: Cd 1.788 at 4 d vs 1.646 at 8 d. Only '
        + 'those two distances were tried, so 8 d is where it was measured, not '
        + 'where it was shown to stop mattering',
    },
    {
      id: 'domain_downstream',
      status: band(downstream, 10.0, 8.0, true),
      measured: downstream,
      threshold: '>=10 d behind the body (>=8 marginal)',
      note: 'a short tail lets the outflow condition reach back into the wake' + worst,
      ref: 'bench/converge.py length study, Re=100 16 cells/d: Cd 1.3830 / 1.3840 / '
        + '1.3839 / 1.3839 at 10 / 14 / 22 / 34 d, identical past 14 d and within '
        + '0.07% at 10 d. Steady Re=40 is looser still, 0.03% at 8 d',
    },
  ];
}

function numerics(
  maxCfl: number | null, maxDiv: number | null, diffusionNumber: number,
  uInf: number, d: number,
): Check[] {
  const scaled = maxDiv === null ? null : (maxDiv * d) / uInf;
  return [
    {
      id: 'cfl',
      status: band(maxCfl, 0.5, 0.7, false),
      measured: maxCfl,
      threshold: '<=0.5 (<=0.7 marginal)',
      note: 'measured over the run, not the value requested. The margin above 0.7 '
        + 'is narrow: the solver blows up before it gets much past it',
      ref: 'bench, Re=100 8 cells/d: stable at a measured 0.665 with Cd 0.27% off, '
        + 'divergent two steps of cfl_target later. The marginal band used to end '
        + 'at 0.9, which nothing could reach',
    },
    {
      id: 'diffusion_number',
      status: band(diffusionNumber, 0.1, 0.125, false),
      measured: diffusionNumber,
      threshold: 'nu*dt/h^2 <= 0.1 (hard limit 0.125)',
      note: 'AB2 with explicit diffusion; crossing 0.125 does not degrade, it diverges',
      ref: 'AB2 real-axis stability interval (-1,0) with lambda_max = 8/h^2',
    },
    // replaces python's divergence check, SOR never gets to 1e-9
    {
      id: 'pressure_residual',
      status: band(scaled, 1e-2, 5e-2, false),
      measured: scaled,
      threshold: '<=1e-2 d/u after projection (<=5e-2 marginal); SOR runs to a '
        + 'budget, not to convergence',
      note: "this constrains the pressure field's own consistency, not accuracy: "
        + 'no residual in the range tested (3.6e-15 to 1.1e-2) moved the '
        + 'time-averaged Cd by more than 0.07%. The threshold sits at the top of '
        + 'that range; nothing here establishes what happens above it',
      ref: 'two comparisons, not a sweep: the python direct solve against the '
        + 'browser at 24 sweeps on the same case run to a saturated street '
        + '(3.6e-15 vs 2.6e-3, Cd 1.3550 vs 1.3560), and the browser at 24 '
        + 'against 12 sweeps (2.35e-3 vs 1.13e-2, Cd 1.400 vs 1.399). '
        + 'bench/pressure_residual.py draws the finer curve and has not been run',
    },
  ];
}

function geometry(areaRaster: number, areaNominal: number, h: number): Check[] {
  if (!(areaNominal > h * h)) {
    return [{
      id: 'geometry',
      status: 'INVALID',
      measured: null,
      threshold: '<=1% area error vs the nominal shape',
      note: 'the outline encloses no area to compare against - under one cell '
        + 'of it. An outline that crosses itself cancels its own area, and a '
        + 'shape smaller than a cell was never going to be resolved; either '
        + 'way the shape the solver sees is not the shape that was asked for',
      ref: 'own discretisation',
    }];
  }
  const err = Math.abs(areaRaster - areaNominal) / areaNominal;
  return [{
    id: 'geometry',
    status: band(err, 0.01, 0.05, false),
    measured: err,
    threshold: '<=1% area error vs the nominal shape',
    note: 'what the solver actually sees, not what was asked for',
    ref: 'own discretisation',
  }];
}

function statistics(cycles: number, peakFraction: number, steady: boolean): Check[] {
  if (steady) {
    return [{
      id: 'statistics',
      status: 'OK',
      measured: null,
      threshold: 'steady case, no shedding statistics needed',
      note: '',
      ref: '',
    }];
  }
  return [
    {
      id: 'statistics',
      status: band(cycles, 10.0, 4.0, true),
      measured: cycles,
      threshold: '>=10 shedding cycles inside the averaging window',
      note: 'a short window aliases the mean as much as the frequency',
      ref: 'PROVISIONAL',
    },
    {
      id: 'shedding_peak',
      status: band(peakFraction, 0.80, 0.40, true),
      measured: peakFraction,
      threshold: 'peak and its two neighbours hold >=80% of the lift spectrum '
        + '(>=40% marginal)',
      note: 'says the reported St is not the argmax of noise, and nothing more: '
        + "a clean but short oscillation scores high here and is statistics' "
        + 'job to reject',
      ref: 'bench/peakfrac.py',
    },
  ];
}

function forceConsistency(cdPen: number | null, cdCv: number | null): Check[] {
  if (cdCv === null || cdPen === null || cdPen === 0) {
    return [{
      id: 'force_consistency',
      status: 'UNVALIDATED',
      measured: null,
      threshold: 'two independent force routes within 5%',
      note: 'control volume estimate unavailable for this run',
      ref: 'own discretisation',
    }];
  }
  const rel = Math.abs(cdPen - cdCv) / Math.abs(cdPen);
  return [{
    id: 'force_consistency',
    status: band(rel, 0.05, 0.15, false),
    measured: rel,
    threshold: '<=5% between penalisation and control-volume force',
    note: 'the two routes share almost no numerics, so agreement is evidence',
    ref: 'own discretisation',
  }];
}

function physicsRegime(spec: CaseSpec): Check[] {
  const re = spec.flow.re;
  if (spec.kind === 'cavity') {
    return [{
      id: 'physics_regime',
      status: re <= 10000 ? 'OK' : 'UNVALIDATED',
      measured: re,
      threshold: 'Re<=10000 for the 2D cavity',
      note: 'above this the published 2D steady solutions stop being the whole story',
      ref: GHIA_CITE,
    }];
  }

  const onset = CYLINDER_3D_ONSET_RE;
  if (!spec.body) {
    return [{
      id: 'physics_regime',
      status: 'UNVALIDATED',
      measured: re,
      threshold: 'no 3D transition Re for a plane actuator disc is on file',
      note: 'a real rotor wake is three-dimensional at every Re, and nothing here '
        + 'says at what Re a plane disc\'s wake stops being a two-dimensional '
        + 'question. actuator_disc already holds this case down for the model '
        + 'itself; this one is about the flow it is put in',
      ref: 'none',
    }];
  }

  let status: Check['status'];
  let note: string;
  if (spec.body.kind === 'circle') {
    status = re < onset ? 'OK' : 'UNVALIDATED';
    note = 'the real wake becomes three-dimensional above this Re, so a converged '
      + '2D answer here is answering a different question';
  } else {
    status = re > onset ? 'UNVALIDATED' : 'OK';
    note = '3D transition Re for this shape is not in the reference set';
  }
  return [{
    id: 'physics_regime',
    status,
    measured: re,
    threshold: `Re<${onset.toFixed(0)} for a 2D circular cylinder wake`,
    note,
    ref: 'mode A transition of the circular cylinder wake',
  }];
}

function leakage(
  spec: CaseSpec, leakMax: number | null, leakMean: number | null, uInf: number,
): Check[] {
  if (bodies(spec).length === 0) return [];

  let meanNote = '';
  if (leakMean !== null) {
    meanNote = `; mean inside the body is ${exponential(leakMean / uInf)}`
      + ', the smoother of the two';
  }
  const rel = leakMax === null ? null : leakMax / uInf;
  return [{
    id: 'body_leakage',
    status: band(rel, 0.005, 0.02, false),
    measured: rel,
    threshold: '<=0.5% of u_inf left inside the body (<=2% marginal), bounding '
      + 'the Cd bias at 0.25% and 1%',
    note: leakMax === null
      ? 'nothing has been sampled inside the body yet'
      : 'the projection puts back what the penalisation removed. Cd bias is at '
        + 'most half the leak, so this is the one check that converts to an error in '
        + 'the answer, as a bound rather than an estimate. penalty_iters is the knob; '
        + 'eta does nothing and a smaller time step helps' + meanNote,
    ref: 'bench/ib.py for the leak. The bound from Cd bias against leak on three '
      + 'grids over a 400x range: 12 of 12 points fall under 0.5 and the ratio '
      + 'drops as the leak drops, so 0.5 bounds it and is not a coefficient. eta '
      + 'measured flat from 1e-3 to 1e-8; leak measured proportional to dt',
  }];
}

export interface AssessArgs {
  spec: CaseSpec;
  maxCfl: number | null;
  maxDiv: number | null;
  diffusionNumber: number;
  areaRaster?: number | null;
  areaNominal?: number | null;
  cycles?: number;
  peakFraction?: number;
  steady?: boolean;
  cdPen?: number | null;
  cdCv?: number | null;
  leakMax?: number | null;
  leakMean?: number | null;
}

// python's %.2g rounds halves to even
function twoSigFigs(x: number): string {
  if (!Number.isFinite(x)) return String(x);
  if (x === 0) return '0';
  // 9.95 is 9.9499... as a double, scaling it by ten would make it a tie
  const [mantissa, e10] = x.toExponential(19).split('e');
  const digits = mantissa.replace('-', '').replace('.', '');
  let value: number;
  if (/^50*$/.test(digits.slice(2))) {
    let two = Number(digits.slice(0, 2));
    if (two % 2 !== 0) two += 1;
    value = Math.sign(x) * two * 10 ** (Number(e10) - 1);
  } else {
    value = Number(x.toExponential(1));
  }
  // 99.5 rounds to 100 and changes form
  const exp = Math.floor(Math.log10(Math.abs(value)));
  if (exp < -4 || exp >= 2) {
    return value.toExponential(1).replace(/\.?0+e/, 'e').replace(/e([+-])(\d)$/, 'e$10$2');
  }
  return String(Number(value.toPrecision(2)));
}

function actuatorDisc(spec: CaseSpec, h: number): Check[] {
  const disks = spec.disks ?? [];
  if (disks.length === 0) return [];
  const span = Math.min(...disks.map((k) => k.span)) / h;
  const thickness = Math.min(...disks.map((k) => k.thickness)) / h;
  return [
    {
      id: 'actuator_disc',
      status: 'UNVALIDATED',
      measured: disks.length,
      threshold: 'no resolution clears this; the model is the limit, not the grid',
      note: 'a uniform body force over a segment: no swirl, no blade count, no tip '
        + 'vortices, nothing that knows a rotor has blades. Plane 2D induction is '
        + 'not the axisymmetric momentum-theory induction either, which is why ct '
        + 'here is a 2D coefficient and Disk.momentum_to_2d exists to convert one '
        + 'to the other. The thrust that goes in is exact; the wake it makes has '
        + 'not been compared against anything',
      ref: 'Madsen 2023 WES 8:1853',
    },
    {
      id: 'disc_resolution',
      status: band(span, 12.0, 6.0, true),
      measured: span,
      threshold: ">=12 cells across the shortest disc's span (>=6 marginal)",
      note: 'a segment this short is a handful of point forces, and the induction '
        + 'depends on where those points fall inside a cell by roughly 0.2/N of '
        + 'itself at a span of N cells - measured between 19 and 22% over N, '
        + 'worst at the widest disc. The total thrust does not move - the source '
        + 'is scaled to it - so this is the shape of the loading and nothing '
        + `else. The thinnest disc here is ${twoSigFigs(thickness)} cells thick; under `
        + 'one cell the force spreads over about a cell whatever thickness was '
        + 'asked for',
      ref: 'own study, bench/disc.py span and phase, a ct=0.4 disc at Re=200 in a 16x10 d '
        + 'channel run to steady, slid through one cell while watching the '
        + 'induction at it. At a fixed 16 cells per d the spread is 4.9 / 3.2 / '
        + '2.4 / 1.6 / 1.2 / 0.9% of the induction at a span of 4 / 6 / 8 / 12 / '
        + '16 / 24 cells. Times the span that is 0.196 / 0.192 / 0.190 / 0.193 / '
        + '0.199 / 0.216, so it is not one constant over N: shallowest around 8 to '
        + '12 cells and rising at both ends. The spread is a max minus a min over '
        + 'the sub-cell offset, so sampling can only understate it; these are 32 '
        + 'offsets per span, where 16 offsets sit up to 2.5% lower and 4 and 8 '
        + 'offsets agree with each other to the digit while sitting 7 to 11% lower '
        + 'still, which is what a plateau that is not convergence looks like. No '
        + 'knee anywhere in the range, so 12 is the choice that 1.6% is tolerable '
        + 'and 6 that 3.2% is not. Refining the grid at fixed span instead leaves '
        + 'the induction 5.3 / 1.9 / 0.94 / 0.37% off the 32-cell value at 4 / 6 / '
        + '8 / 12 cells, but that moves h and the span in cells together and its '
        + 'own placement scatter comes out unordered',
    },
  ];
}

function sectionRegime(spec: CaseSpec): Check[] {
  const body = spec.body;
  if (!body || (body.kind !== 'naca' && body.kind !== 'polygon')) return [];
  const poly = contour(body)!;
  let lo = Infinity;
  let hi = -Infinity;
  for (const [, py] of poly) {
    lo = Math.min(lo, py);
    hi = Math.max(hi, py);
  }
  const thickness = hi - lo;
  const ratio = thickness > 0 ? 1 / (Math.sqrt(spec.flow.re) * thickness) : Infinity;
  return [{
    id: 'section_regime',
    status: band(ratio, 0.3, 1.0, false),
    measured: ratio,
    threshold: 'boundary layer thinner than 0.3 of the section (1.0 is buried)',
    note: 'c/sqrt(Re) against the section thickness. Past 1 the layer is thicker '
      + 'than the aerofoil, there is no trailing-edge Kutta condition, and the '
      + "numbers are bluff-body forces wearing an aerofoil's units",
    ref: 'laminar boundary layer scaling; the 0.3 and 1.0 are where the argument '
      + 'stops and where it inverts, not measured transition points',
  }];
}

function planView(spec: CaseSpec): Check[] {
  if (spec.view !== 'top') return [];
  return [{
    id: 'plan_view',
    status: 'UNVALIDATED',
    measured: null,
    threshold: 'a top slice is a picture; no coefficient out of it is a '
      + 'configuration coefficient',
    note: 'fuselage width, a fin section and the shape of the prop wash are all '
      + 'in this plane and are worth looking at. A wing\'s lift is not - it acts '
      + 'out of plane here - so nothing in a top view is the aircraft\'s lift or '
      + 'drag. The fin is the trap: 2D is an infinite span, a fin runs an aspect '
      + 'ratio of about 1.2 to 1.8, and the 2D side-force slope is 3.6 to 2.6 '
      + 'times too high across that range. No Cn_beta and no directional '
      + 'stability verdict comes out of here',
    ref: "Helmbold's low-aspect-ratio slope, 2*pi*A/(2 + sqrt(A^2 + 4)), against "
      + 'the 2D 2*pi: 3.61 at A=1.2 and 2.61 at A=1.8, recomputed in '
      + 'tests/test_checks.py. A fuselage and a tailplane end-plate the fin and '
      + 'raise its effective A, so that range is a ceiling and not an estimate. '
      + 'Strip theory, the usual way of stacking 2D sections into a surface, is '
      + 'held to the same limit - unswept and high aspect ratio - and its '
      + 'accuracy there is attributed in part to cancelling errors',
  }];
}

function multiBody(spec: CaseSpec): Check[] {
  const n = bodies(spec).length;
  if (n <= 1) return [];
  return [{
    id: 'multi_body',
    status: 'UNVALIDATED',
    measured: n,
    threshold: 'one body, or per-body coefficients read in place of the total',
    note: 'the flow is solved over the union and the picture is right. Each body '
      + 'reports its own Cd and Cl over its own reference length, in '
      + 'scalars.per_body and series.cd_body, and those are the numbers to '
      + 'read. The top-level pair is the summed force over the primary body\'s '
      + 'reference length, which is not a quantity to compare against anything '
      + 'and is kept because it is what the force history is',
    ref: 'own limitation. Each cell of the penalisation goes to the body it is '
      + 'furthest inside, which is unambiguous while the bodies are apart and '
      + 'arbitrary where they overlap; tests/test_perbody.py pins both. No '
      + 'two-body configuration here has been held against a published one',
  }];
}

export function assess(a: AssessArgs): Validity {
  const spec = a.spec;
  const checks: Check[] = [];
  checks.push(...numerics(a.maxCfl, a.maxDiv, a.diffusionNumber, spec.flow.u_inf, lRef(spec)));
  checks.push(...physicsRegime(spec));
  if (spec.kind === 'cavity') return { verdict: worst(checks), checks };

  // same order as validity.py, test_crosscheck.py compares by position
  checks.push(...planView(spec));
  checks.push(...multiBody(spec));
  checks.push(...actuatorDisc(spec, cellSize(spec)));
  checks.push(...sectionRegime(spec));
  checks.push(...resolution(spec, cellSize(spec)));
  checks.push(...domain(spec));
  // 0 is a degenerate outline and still needs the check
  if (a.areaNominal != null && spec.body != null) {
    checks.push(...geometry(a.areaRaster ?? NaN, a.areaNominal, cellSize(spec)));
  }
  checks.push(...leakage(spec, a.leakMax ?? null, a.leakMean ?? null, spec.flow.u_inf));
  checks.push(...statistics(a.cycles ?? 0.0, a.peakFraction ?? 0.0, a.steady ?? false));
  checks.push(...forceConsistency(a.cdPen ?? null, a.cdCv ?? null));
  return { verdict: worst(checks), checks };
}
