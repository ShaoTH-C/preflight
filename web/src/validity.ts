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
  const d = spec.body!.d;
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
  const d = spec.body!.d;
  const dom = spec.domain;
  const downstream = (dom.lx - spec.body!.x) / d;
  return [
    {
      id: 'blockage',
      status: band(d / dom.ly, 0.05, 0.10, false),
      measured: d / dom.ly,
      threshold: '<=5% of the channel height (<=10% marginal)',
      note: 'confinement accelerates the flow past the body and inflates Cd',
      ref: 'standard wind-tunnel blockage practice',
    },
    {
      id: 'domain_upstream',
      status: band(spec.body!.x / d, 8.0, 6.0, true),
      measured: spec.body!.x / d,
      threshold: '>=8 d ahead of the body (>=6 marginal)',
      note: "the inlet must sit outside the body's upstream influence; moving it "
        + 'from 4 d to 8 d moved Cd by 7.9% at Re=40, which is larger than any '
        + 'other domain effect measured here',
      ref: 'bench, Re=40 12 cells/d ly=16: Cd 1.788 at 4 d vs 1.646 at 8 d. Only '
        + 'those two distances were tried, so 8 d is where it was measured, not '
        + 'where it was shown to stop mattering',
    },
    {
      id: 'domain_downstream',
      status: band(downstream, 10.0, 8.0, true),
      measured: downstream,
      threshold: '>=10 d behind the body (>=8 marginal)',
      note: 'a short tail lets the outflow condition reach back into the wake',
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

function geometry(areaRaster: number, areaNominal: number): Check[] {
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
  let status: Check['status'];
  let note: string;
  if (spec.body!.kind === 'circle') {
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

function leakage(leakMax: number | null, leakMean: number | null, uInf: number): Check[] {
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

function multiBody(spec: CaseSpec): Check[] {
  const n = bodies(spec).length;
  if (n <= 1) return [];
  return [{
    id: 'multi_body',
    status: 'UNVALIDATED',
    measured: n,
    threshold: 'one body, or per-body forces which are not implemented',
    note: 'the flow is solved over the union and the picture is right; the '
      + "coefficients are the summed force over the primary body's reference "
      + 'length, which is not a quantity to compare against anything',
    ref: 'own limitation',
  }];
}

export function assess(a: AssessArgs): Validity {
  const spec = a.spec;
  const checks: Check[] = [];
  checks.push(...numerics(a.maxCfl, a.maxDiv, a.diffusionNumber, spec.flow.u_inf, lRef(spec)));
  checks.push(...physicsRegime(spec));
  if (spec.kind === 'cavity') return { verdict: worst(checks), checks };

  checks.push(...resolution(spec, cellSize(spec)));
  checks.push(...domain(spec));
  if (a.areaNominal) checks.push(...geometry(a.areaRaster ?? NaN, a.areaNominal));
  checks.push(...leakage(a.leakMax ?? null, a.leakMean ?? null, spec.flow.u_inf));
  checks.push(...multiBody(spec));
  checks.push(...statistics(a.cycles ?? 0.0, a.peakFraction ?? 0.0, a.steady ?? false));
  checks.push(...forceConsistency(a.cdPen ?? null, a.cdCv ?? null));
  return { verdict: worst(checks), checks };
}
