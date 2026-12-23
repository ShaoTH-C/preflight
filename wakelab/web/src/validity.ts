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
  const which = all.length === 1 ? '' : ' (the narrowest body)';
  const delta = d / Math.sqrt(spec.flow.re);
  return [
    {
      id: 'resolution_body',
      status: band(nBody, 20.0, 10.0, true),
      measured: nBody,
      threshold: '>=20 cells across the narrowest part of the body (>=10 marginal)',
      note: thin
        ? `counted across the thickness, ${(span / ownD).toFixed(3)} of the nominal size${which}`
        : `cells across the body${which}`,
      ref: 'common practice',
    },
    {
      id: 'resolution_bl',
      status: band(delta / h, 3.0, 1.5, true),
      measured: delta / h,
      threshold: '>=3 cells in delta ~ d/sqrt(Re)',
      note: 'cells in the wall layer',
      ref: 'common practice',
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
  const worst = all.length === 1 ? '' : ' (the worst body)';

  return [
    {
      id: 'blockage',
      status: band(blockage, 0.05, 0.10, false),
      measured: blockage,
      threshold: '<=5% of the channel height (<=10% marginal)',
      note: 'confinement speeds up the flow past the body and raises Cd' + worst,
      ref: 'wind tunnel practice',
    },
    {
      id: 'domain_upstream',
      status: band(upstream, 8.0, 6.0, true),
      measured: upstream,
      threshold: '>=8 d ahead of the body (>=6 marginal)',
      note: "keeps the inlet outside the body's upstream influence" + worst,
      ref: 'Cd 1.788 at 4 d and 1.646 at 8 d, Re=40, 12 cells/d',
    },
    {
      id: 'domain_downstream',
      status: band(downstream, 10.0, 8.0, true),
      measured: downstream,
      threshold: '>=10 d behind the body (>=8 marginal)',
      note: 'keeps the outflow condition out of the wake' + worst,
      ref: 'bench/converge.py: Cd 1.3830 / 1.3840 / 1.3839 / 1.3839 at 10 / 14 / 22 / 34 d, '
        + 'Re=100, 16 cells/d',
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
      note: 'the largest value of the run',
      ref: 'stable up to a measured 0.665, Re=100, 8 cells/d',
    },
    {
      id: 'diffusion_number',
      status: band(diffusionNumber, 0.1, 0.125, false),
      measured: diffusionNumber,
      threshold: 'nu*dt/h^2 <= 0.1 (hard limit 0.125)',
      note: 'AB2 with explicit diffusion diverges above 0.125',
      ref: 'AB2 real-axis stability interval (-1,0) with lambda_max = 8/h^2',
    },
    // replaces python's divergence check, SOR never gets to 1e-9
    {
      id: 'pressure_residual',
      status: band(scaled, 1e-2, 5e-2, false),
      measured: scaled,
      threshold: '<=1e-2 d/u after projection (<=5e-2 marginal)',
      note: 'divergence left by the fixed number of SOR sweeps',
      ref: 'Cd 1.3550 at 3.6e-15 and 1.3560 at 2.6e-3, 1.400 at 2.4e-3 and 1.399 at 1.1e-2',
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
      note: 'the outline encloses no area: it crosses itself or is smaller than a cell',
      ref: 'area of the outline',
    }];
  }
  const err = Math.abs(areaRaster - areaNominal) / areaNominal;
  return [{
    id: 'geometry',
    status: band(err, 0.01, 0.05, false),
    measured: err,
    threshold: '<=1% area error vs the nominal shape',
    note: 'area on the grid against the area of the outline',
    ref: 'area of the outline',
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
      note: 'shedding cycles behind the averages',
      ref: 'common practice',
    },
    {
      id: 'shedding_peak',
      status: band(peakFraction, 0.80, 0.40, true),
      measured: peakFraction,
      threshold: 'peak and its two neighbours hold >=80% of the lift spectrum '
        + '(>=40% marginal)',
      note: 'how much of the lift spectrum sits at the reported St',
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
      note: 'no control-volume estimate for this run',
      ref: 'momentum balance',
    }];
  }
  const rel = Math.abs(cdPen - cdCv) / Math.abs(cdPen);
  return [{
    id: 'force_consistency',
    status: band(rel, 0.05, 0.15, false),
    measured: rel,
    threshold: '<=5% between penalisation and control-volume force',
    note: 'the same force from two routes',
    ref: 'momentum balance',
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
      note: 'the last Reynolds number of the reference tables',
      ref: GHIA_CITE,
    }];
  }

  const onset = CYLINDER_3D_ONSET_RE;
  if (!spec.body) {
    return [{
      id: 'physics_regime',
      status: 'UNVALIDATED',
      measured: re,
      threshold: 'the wake of a rotor disc is three-dimensional at every Re',
      note: 'a plane section through the propeller wash',
      ref: 'Madsen 2023 WES 8:1853',
    }];
  }

  let status: Check['status'];
  let note: string;
  if (spec.body.kind === 'circle') {
    status = re < onset ? 'OK' : 'UNVALIDATED';
    note = 'the wake is three-dimensional above this Re';
  } else {
    status = re > onset ? 'UNVALIDATED' : 'OK';
    note = 'the value for a cylinder, used for every shape';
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
    meanNote = `. Mean ${exponential(leakMean / uInf)}`;
  }
  const rel = leakMax === null ? null : leakMax / uInf;
  return [{
    id: 'body_leakage',
    status: band(rel, 0.005, 0.02, false),
    measured: rel,
    threshold: '<=0.5% of u_inf left inside the body (<=2% marginal), bounding '
      + 'the Cd bias at 0.25% and 1%',
    note: 'largest velocity inside the body. More penalty_iters or a smaller time step '
      + 'lowers it' + meanNote,
    ref: 'bench/ib.py, Cd bias against leak on three grids',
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
      threshold: 'a model of the propeller at any resolution',
      note: 'a uniform body force over a segment, without swirl, blades or tip vortices. '
        + 'ct is a 2D coefficient, Disk.momentum_to_2d converts from momentum theory',
      ref: 'Madsen 2023 WES 8:1853',
    },
    {
      id: 'disc_resolution',
      status: band(span, 12.0, 6.0, true),
      measured: span,
      threshold: ">=12 cells across the shortest disc's span (>=6 marginal)",
      note: 'over N cells the induction moves by between 19 and 22% / N with the position of '
        + `the disc inside a cell. The thinnest disc here is ${twoSigFigs(thickness)} cells thick`,
      ref: 'bench/disc.py: 4.9 / 3.2 / 2.4 / 1.6 / 1.2 / 0.9% of the induction at a span of '
        + '4 / 6 / 8 / 12 / 16 / 24 cells, ct=0.4, Re=200',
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
    note: 'c/sqrt(Re) over the section thickness. Above 1 the section behaves like a '
      + 'bluff body',
    ref: 'laminar boundary layer scaling',
  }];
}

function planView(spec: CaseSpec): Check[] {
  if (spec.view !== 'top') return [];
  return [{
    id: 'plan_view',
    status: 'UNVALIDATED',
    measured: null,
    threshold: 'coefficients of a top slice belong to the slice, not the aircraft',
    note: "the wing's lift acts out of this plane. A fin with an aspect ratio of 1.2 to 1.8 "
      + 'has a 2D side-force slope 3.6 to 2.6 times the 3D one',
    ref: "Helmbold's low-aspect-ratio slope, 2*pi*A/(2 + sqrt(A^2 + 4)), against "
      + 'the 2D 2*pi: 3.61 at A=1.2 and 2.61 at A=1.8',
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
    note: 'each body has its own Cd and Cl over its own reference length, in '
      + 'scalars.per_body and series.cd_body. The top-level pair is the summed force '
      + 'over the reference length of the first body',
    ref: 'each cell of the penalisation goes to the body it is furthest inside',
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
