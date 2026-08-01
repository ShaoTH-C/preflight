// mirror of contracts.py

export const SCHEMA_VERSION = 3;

export type Status = 'OK' | 'MARGINAL' | 'UNVALIDATED' | 'INVALID';

export const STATUS_ORDER: Status[] = ['OK', 'MARGINAL', 'UNVALIDATED', 'INVALID'];

export type BodyKind = 'circle' | 'square' | 'naca' | 'polygon' | 'ellipse' | 'rect';

export interface Domain {
  lx: number; // in units of d
  ly: number;
  nx: number;
  ny: number;
}

export interface Body {
  kind: BodyKind;
  x: number;
  y: number;
  d: number;
  angle_deg: number; // positive is nose up
  naca?: string | null;
  points?: number[][] | null;
  ref?: 'frontal' | 'chord' | null;
  aspect: number;
}

export function refKind(body: Body): 'frontal' | 'chord' {
  return body.ref ?? (body.kind === 'naca' ? 'chord' : 'frontal');
}

export interface Flow {
  re: number;
  u_inf: number;
  inlet: 'uniform' | 'parabolic';
  walls: 'slip' | 'noslip';
}

export interface Time {
  t_end: number;
  t_stats_start: number;
  dt?: number | null;
  cfl_target: number;
}

export interface Numerics {
  convection: 'central' | 'upwind' | 'blend';
  blend: number;
  ib: 'brinkman' | 'none';
  eta: number;
  poisson_tol: number;
  poisson_max_iter: number;
  penalty_iters: number;
  trigger_t: number;
  trigger_amp: number;
}

export interface Disk {
  x: number;
  y: number;
  span: number;
  angle_deg: number;
  // 2D convention, momentumToTwoD converts
  ct: number;
  thickness: number;
}

// Madsen, Wind Energy Science 8:1853 (2023)
export function momentumToTwoD(ctM: number): number {
  if (!(ctM >= 0 && ctM < 1)) throw new Error(`momentum theory needs 0 <= ct < 1, got ${ctM}`);
  const aM = (1 - Math.sqrt(1 - ctM)) / 2;
  return ctM / (1 - aM);
}

export interface CaseSpec {
  name: string;
  kind: 'external' | 'cavity';
  view: 'side' | 'top';
  domain: Domain;
  flow: Flow;
  time: Time;
  body?: Body | null;
  extra?: Body[] | null;
  disks?: Disk[] | null;
  numerics: Numerics;
  version: number;
}

export function bodies(spec: CaseSpec): Body[] {
  return [...(spec.body ? [spec.body] : []), ...(spec.extra ?? [])];
}

export interface Check {
  id: string;
  status: Status;
  measured: number | null;
  threshold: string;
  note: string;
  ref: string;
}

export interface Validity {
  verdict: Status;
  checks: Check[];
}

export interface BodyScalars {
  cd_mean: number | null;
  cd_rms: number | null;
  cl_mean: number | null;
  cl_rms: number | null;
  cl_max: number | null;
  ref: string;
  h_ref: number;
}

export interface Scalars {
  cd_mean: number | null;
  cd_rms: number | null;
  cd_max: number | null;
  cl_mean: number | null;
  cl_rms: number | null;
  cl_max: number | null;
  st: number | null;
  recirc_len: number | null;
  sep_angle_deg: number | null;
  per_body?: BodyScalars[] | null;
}

export interface Result {
  spec_hash: string;
  solver: { name: string; version: string; backend: string };
  scalars: Scalars;
  series: {
    t: number[]; cd: number[]; cl: number[]; div_max: number[];
    cd_body?: number[][] | null; cl_body?: number[][] | null;
  };
  validity: Validity;
  perf: Record<string, number>;
  version: number;
}

export const COMPARE_TOL: Record<string, number> = {
  cd_mean: 0.02,
  st: 0.03,
  cl_rms: 0.05,
};

export const DEFAULT_NUMERICS: Numerics = {
  convection: 'blend',
  blend: 0.1,
  ib: 'brinkman',
  eta: 1e-4,
  poisson_tol: 1e-9,
  poisson_max_iter: 2000,
  penalty_iters: 4,
  trigger_t: 2.0,
  trigger_amp: 0.1,
};

export function worst(checks: Check[]): Status {
  let out: Status = 'OK';
  for (const c of checks) {
    if (STATUS_ORDER.indexOf(c.status) > STATUS_ORDER.indexOf(out)) out = c.status;
  }
  return out;
}

export function lRef(spec: CaseSpec): number {
  if (spec.kind === 'cavity') return spec.domain.lx;
  return spec.body ? spec.body.d : spec.disks![0].span;
}

export function nu(spec: CaseSpec): number {
  return (spec.flow.u_inf * lRef(spec)) / spec.flow.re;
}

export function cellSize(spec: CaseSpec): number {
  return spec.domain.lx / spec.domain.nx;
}
