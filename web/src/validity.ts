import type { CaseSpec, Check, Validity } from '@contract';
import { cellSize, lRef, worst } from '@contract';
import { CYLINDER_3D_ONSET_RE, GHIA_CITE } from './refdata';

function band(
  value: number | null, ok: number, marginal: number, higherIsBetter: boolean,
): Check['status'] {
  if (value === null || !Number.isFinite(value)) return 'INVALID';
  if (higherIsBetter) {
    if (value >= ok) return 'OK';
    return value >= marginal ? 'MARGINAL' : 'INVALID';
  }
  if (value <= ok) return 'OK';
  return value <= marginal ? 'MARGINAL' : 'INVALID';
}

function resolution(spec: CaseSpec, h: number): Check[] {
  const d = spec.body!.d;
  const nBody = d / h;
  const delta = d / Math.sqrt(spec.flow.re);
  return [
    {
      id: 'resolution_body',
      status: band(nBody, 20.0, 10.0, true),
      measured: nBody,
      threshold: '>=20 cells across the body (>=10 marginal)',
      note: 'a staircased body is a different body',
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
      status: band(spec.body!.x / d, 8.0, 4.0, true),
      measured: spec.body!.x / d,
      threshold: '>=8 d ahead of the body',
      note: "the inlet must sit outside the body's upstream influence",
      ref: 'PROVISIONAL',
    },
    {
      id: 'domain_downstream',
      status: band((dom.lx - spec.body!.x) / d, 15.0, 8.0, true),
      measured: (dom.lx - spec.body!.x) / d,
      threshold: '>=15 d behind the body',
      note: 'a short tail lets the outflow condition reach back into the wake',
      ref: 'PROVISIONAL',
    },
  ];
}

function numerics(
  maxCfl: number, maxDiv: number, diffusionNumber: number, uInf: number, d: number,
): Check[] {
  const scaled = (maxDiv * d) / uInf;
  return [
    {
      id: 'cfl',
      status: band(maxCfl, 0.5, 0.9, false),
      measured: maxCfl,
      threshold: '<=0.5 (<=0.9 marginal)',
      note: 'measured over the run, not the value requested',
      ref: 'explicit convective stability limit',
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
      status: band(scaled, 1e-4, 1e-3, false),
      measured: scaled,
      threshold: '<=1e-4 d/u after projection (SOR runs to a budget, not to convergence)',
      note: 'the shader solves the pressure equation iteratively; python inverts it '
        + 'exactly. this is the gap.',
      ref: 'own discretisation',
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

function statistics(cycles: number, prominence: number, steady: boolean): Check[] {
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
      status: band(prominence, 20.0, 5.0, true),
      measured: prominence,
      threshold: 'lift spectrum peak >=20x the median',
      note: 'without a clear peak the reported St is the argmax of noise',
      ref: 'own discretisation',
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

function leakage(leakMax: number, uInf: number): Check[] {
  const rel = leakMax / uInf;
  return [{
    id: 'body_leakage',
    status: band(rel, 0.005, 0.02, false),
    measured: rel,
    threshold: '<=0.5% of u_inf left inside the body',
    note: 'the projection puts back what the penalisation removed; '
      + 'numerics.penalty_iters is the knob, eta is not',
    ref: 'bench/ib.py',
  }];
}

export interface AssessArgs {
  spec: CaseSpec;
  maxCfl: number;
  maxDiv: number;
  diffusionNumber: number;
  areaRaster?: number | null;
  areaNominal?: number | null;
  cycles?: number;
  prominence?: number;
  steady?: boolean;
  cdPen?: number | null;
  cdCv?: number | null;
  leakMax?: number | null;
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
  if (a.leakMax !== undefined && a.leakMax !== null) {
    checks.push(...leakage(a.leakMax, spec.flow.u_inf));
  }
  checks.push(...statistics(a.cycles ?? 0.0, a.prominence ?? 0.0, a.steady ?? false));
  checks.push(...forceConsistency(a.cdPen ?? null, a.cdCv ?? null));
  return { verdict: worst(checks), checks };
}
