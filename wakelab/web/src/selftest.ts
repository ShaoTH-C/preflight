import type { CaseSpec } from '@contract';
import { DEFAULT_NUMERICS, SCHEMA_VERSION } from '@contract';
import { assess } from './validity';
import { cyclesInWindow, recirculationLength, strouhal, summarise } from './analysis';

function external(
  name: string, re: number,
  dom: { lx: number; ly: number; nx: number; ny: number },
  body: { kind: 'circle' | 'square'; x: number; y: number; d: number; angle_deg: number },
): CaseSpec {
  return {
    name,
    kind: 'external',
    view: 'side',
    domain: dom,
    flow: { re, u_inf: 1.0, inlet: 'uniform', walls: 'slip' },
    time: { t_end: 60.0, t_stats_start: 20.0, dt: null, cfl_target: 0.4 },
    body: { ...body, naca: null, points: null, aspect: 1 },
    numerics: DEFAULT_NUMERICS,
    version: SCHEMA_VERSION,
  };
}

function cavity(name: string, re: number): CaseSpec {
  return {
    name,
    kind: 'cavity',
    view: 'side',
    domain: { lx: 1.0, ly: 1.0, nx: 64, ny: 64 },
    flow: { re, u_inf: 1.0, inlet: 'uniform', walls: 'noslip' },
    time: { t_end: 30.0, t_stats_start: 20.0, dt: null, cfl_target: 0.4 },
    body: null,
    numerics: DEFAULT_NUMERICS,
    version: SCHEMA_VERSION,
  };
}

const SPECS: Record<string, CaseSpec> = {
  A: external('A_re100', 100, { lx: 40, ly: 20, nx: 800, ny: 400 },
    { kind: 'circle', x: 10, y: 10, d: 1.0, angle_deg: 0 }),
  B: external('B_re5000', 5000, { lx: 20, ly: 10, nx: 200, ny: 100 },
    { kind: 'circle', x: 3, y: 5, d: 1.0, angle_deg: 0 }),
  C: external('C_square190', 190, { lx: 30, ly: 15, nx: 300, ny: 150 },
    { kind: 'square', x: 12, y: 7.5, d: 1.5, angle_deg: 45 }),
  D: cavity('D_cavity10000', 10000),
  E: cavity('E_cavity10001', 10001),
  F: external('F_circle190', 190, { lx: 64, ly: 40, nx: 1280, ny: 800 },
    { kind: 'circle', x: 8, y: 20, d: 2.0, angle_deg: 0 }),
  // sits exactly on every band, so a moved band flips a status
  EDGE: external('EDGE_re100', 100, { lx: 18, ly: 20, nx: 360, ny: 400 },
    { kind: 'circle', x: 8, y: 10, d: 1.0, angle_deg: 0 }),
  // just past every one of them
  PAST: external('PAST_re100', 100, { lx: 17.8, ly: 19, nx: 356, ny: 380 },
    { kind: 'circle', x: 7.9, y: 9.5, d: 0.995, angle_deg: 0 }),
  TAIL: {
    ...external('TAIL_re200', 200, { lx: 24, ly: 12, nx: 480, ny: 240 },
      { kind: 'circle', x: 8, y: 6, d: 1.0, angle_deg: 0 }),
    extra: [{
      kind: 'naca', x: 12, y: 6, d: 0.5, angle_deg: -2, naca: '0012',
      points: null, ref: null, aspect: 1,
    }],
  },
  DISC: {
    ...external('DISC_re200', 200, { lx: 24, ly: 12, nx: 480, ny: 240 },
      { kind: 'circle', x: 8, y: 6, d: 1.0, angle_deg: 0 }),
    disks: [{ x: 14, y: 6, span: 0.4, angle_deg: 0, ct: 0.85, thickness: 0.0625 }],
  },
  // the outline crosses itself, so its area cancels
  CROSSED: {
    ...external('CROSSED_re100', 100, { lx: 20, ly: 12, nx: 400, ny: 240 },
      { kind: 'circle', x: 8, y: 6, d: 1.0, angle_deg: 0 }),
    body: {
      kind: 'polygon', x: 8, y: 6, d: 1.0, angle_deg: 0, naca: null,
      points: [[-0.5, -0.25], [0.5, 0.2500001], [0.5, -0.25], [-0.5, 0.25]],
      ref: null, aspect: 1,
    },
  },
  // the first body is not the worst one here
  TANDEM: {
    ...external('TANDEM_re100', 100, { lx: 20, ly: 12, nx: 400, ny: 240 },
      { kind: 'circle', x: 8, y: 6, d: 0.5, angle_deg: 0 }),
    extra: [{
      kind: 'circle', x: 6, y: 6, d: 1.5, angle_deg: 0, naca: null,
      points: null, ref: null, aspect: 1,
    }],
  },
  DISCONLY: {
    ...external('DISCONLY_re200', 200, { lx: 16, ly: 10, nx: 320, ny: 200 },
      { kind: 'circle', x: 5, y: 5, d: 1.0, angle_deg: 0 }),
    body: null,
    disks: [{ x: 5, y: 5, span: 1.0, angle_deg: 0, ct: 0.735, thickness: 0.1 }],
  },
  PLAN: {
    ...external('PLAN_re100', 100, { lx: 24, ly: 12, nx: 480, ny: 240 },
      { kind: 'circle', x: 8, y: 6, d: 1.0, angle_deg: 0 }),
    view: 'top',
  },
  SECTION: external('SECTION_re200', 200, { lx: 24, ly: 12, nx: 480, ny: 240 },
    { kind: 'circle', x: 8, y: 6, d: 1.0, angle_deg: 0 }),
};
SPECS.SECTION = {
  ...SPECS.SECTION,
  body: {
    kind: 'naca', x: 8, y: 6, d: 1.0, angle_deg: 4, naca: '2412',
    points: null, ref: null, aspect: 1,
  },
};

function ramp(n: number, dt: number): Float64Array {
  const t = new Float64Array(n);
  for (let i = 0; i < n; i++) t[i] = i * dt;
  return t;
}

function signals() {
  const s1t = ramp(1024, 0.05);
  const s1 = new Float64Array(1024);
  for (let i = 0; i < 1024; i++) s1[i] = Math.sin(2 * Math.PI * 0.2 * s1t[i]);

  const s2t = ramp(777, 0.037);
  const s2 = new Float64Array(777);
  for (let i = 0; i < 777; i++) {
    s2[i] = 2.0 + 1.3 * Math.sin(2 * Math.PI * 0.23 * s2t[i])
      + 0.4 * Math.sin(2 * Math.PI * 0.61 * s2t[i] + 0.7);
  }

  const s3t = ramp(64, 0.1);
  const s3 = new Float64Array(64);
  for (let i = 0; i < 64; i++) s3[i] = Math.sin(2 * Math.PI * 0.5 * s3t[i]);

  const s4t = ramp(63, 0.1);
  const s4 = new Float64Array(63);
  for (let i = 0; i < 63; i++) s4[i] = Math.sin(2 * Math.PI * 0.15 * s4t[i]);

  const s5t = ramp(256, 0.02);
  const s5 = new Float64Array(256).fill(3.0);

  const s6t = ramp(128, 0.04);
  const s6 = new Float64Array(128);
  for (let i = 0; i < 128; i++) s6[i] = 0.01 * i;

  const s7t = ramp(512, 0.25);
  const s7 = new Float64Array(512);
  for (let i = 0; i < 512; i++) s7[i] = 2.0 * Math.exp(-s7t[i] / 20.0);

  const s8t = ramp(512, 0.25);
  const s8 = new Float64Array(512);
  for (let i = 0; i < 512; i++) s8[i] = 1.3 + 0.004 * s8t[i] + 0.1 * Math.sin(2 * Math.PI * 0.17 * s8t[i]);

  return { s1t, s1, s2t, s2, s3t, s3, s4t, s4, s5t, s5, s6t, s6, s7t, s7, s8t, s8 };
}

function history() {
  const n = 512;
  const t = ramp(n, 0.05);
  const cd = new Float64Array(n);
  const cl = new Float64Array(n);
  const mask: boolean[] = [];
  for (let i = 0; i < n; i++) {
    cd[i] = 1.35 + 0.02 * Math.sin(2 * Math.PI * 0.4 * t[i]);
    cl[i] = 0.8 * Math.sin(2 * Math.PI * 0.2 * t[i]);
    mask.push(t[i] >= 10.0);
  }
  return { t, cd, cl, mask };
}

const WAKE_FIELDS = {
  r1: { nx: 200, ny: 120, h: 0.1, bodyX: 6, bodyY: 6, d: 1, zero: 8.37, jref: 60 },
  r2: { nx: 160, ny: 97, h: 0.125, bodyX: 6, bodyY: 9.125, d: 1, zero: 8.37, jref: 72 },
  r3: { nx: 200, ny: 120, h: 0.1, bodyX: 6, bodyY: 6, d: 1, zero: -1.0, jref: 60 },
  r4: { nx: 200, ny: 120, h: 0.1, bodyX: 6, bodyY: 6, d: 1, zero: 5.0, jref: 60 },
};

function wakeField(f: { nx: number; ny: number; h: number; zero: number; jref: number }) {
  const u = new Float64Array((f.nx + 1) * f.ny);
  for (let i = 0; i <= f.nx; i++) {
    for (let j = 0; j < f.ny; j++) {
      u[i * f.ny + j] = 0.3 * (i * f.h - f.zero) + 0.002 * (j - f.jref);
    }
  }
  return u;
}

interface Args {
  spec: string;
  max_cfl?: number | null;
  max_div?: number | null;
  diffusion_number?: number;
  area_raster?: number | null;
  area_nominal?: number | null;
  cycles?: number;
  peak_fraction?: number;
  steady?: boolean;
  cd_pen?: number | null;
  cd_cv?: number | null;
  leak_max?: number | null;
  leak_mean?: number | null;
}

const CASES: Record<string, Args> = {
  A: { spec: 'A', max_cfl: 0.4, max_div: 1e-2, diffusion_number: 0.08,
    cycles: 12.0, peak_fraction: 0.95, cd_pen: 1.35, cd_cv: 1.36 },
  B: { spec: 'B', max_cfl: 0.7, max_div: 5e-2, diffusion_number: 0.11,
    cycles: 3.0, peak_fraction: 0.10, cd_pen: 1.2, cd_cv: 1.5 },
  C: { spec: 'C', max_cfl: 0.5, max_div: 5e-2, diffusion_number: 0.1,
    steady: true, cd_pen: 1.0, cd_cv: null },
  D: { spec: 'D', max_cfl: 0.45, max_div: 1e-11, diffusion_number: 0.09 },
  E: { spec: 'E', max_cfl: 0.45, max_div: 1e-11, diffusion_number: 0.09 },
  F: { spec: 'F', max_cfl: 0.3, max_div: 4e-10, diffusion_number: 0.125,
    area_raster: 101, area_nominal: 100, leak_max: 0.005, leak_mean: 0.0012,
    cycles: 10.0, peak_fraction: 0.40, cd_pen: 1.0, cd_cv: 1.05 },
  // never sampled
  G: { spec: 'A', max_cfl: null, max_div: null, diffusion_number: 0.08,
    cycles: 0.0, peak_fraction: 0.0, cd_pen: null, cd_cv: null },
  // blew up
  H: { spec: 'A', max_cfl: Infinity, max_div: NaN, diffusion_number: 0.05,
    cycles: NaN, peak_fraction: 0.95, cd_pen: 1.35, cd_cv: 1.36 },
  I: { spec: 'A', max_cfl: 0.4, max_div: 1.5e-5, diffusion_number: 0.08,
    cycles: 12.0, peak_fraction: 0.95, cd_pen: 1.35, cd_cv: 1.36 },
  EDGE_OK: { spec: 'EDGE', max_cfl: 0.5, max_div: 1e-2, diffusion_number: 0.1,
    area_raster: 101, area_nominal: 100, leak_max: 0.005, leak_mean: 0.001,
    cycles: 10.0, peak_fraction: 0.80, cd_pen: 1.0, cd_cv: 1.05 },
  EDGE_MARGINAL: { spec: 'EDGE', max_cfl: 0.7, max_div: 5e-2, diffusion_number: 0.125,
    area_raster: 105, area_nominal: 100, leak_max: 0.02, leak_mean: 0.001,
    cycles: 4.0, peak_fraction: 0.40, cd_pen: 1.0, cd_cv: 1.15 },
  EDGE_PAST: { spec: 'PAST', max_cfl: 0.51, max_div: 1.01e-2, diffusion_number: 0.1005,
    area_raster: 101.1, area_nominal: 100, leak_max: 0.00505, leak_mean: 0.001,
    cycles: 9.9, peak_fraction: 0.79, cd_pen: 1.0, cd_cv: 1.051 },
  TAIL: { spec: 'TAIL', max_cfl: 0.4, max_div: 1e-3, diffusion_number: 0.08,
    cycles: 12.0, peak_fraction: 0.9, cd_pen: 1.3, cd_cv: 1.31 },
  DISC: { spec: 'DISC', max_cfl: 0.4, max_div: 1e-3, diffusion_number: 0.08,
    cycles: 12.0, peak_fraction: 0.9, cd_pen: 1.3, cd_cv: 1.31 },
  CROSSED: { spec: 'CROSSED', max_cfl: 0.4, max_div: 1e-3, diffusion_number: 0.08,
    area_raster: 0.25, area_nominal: 5e-8,
    cycles: 12.0, peak_fraction: 0.9, cd_pen: 1.3, cd_cv: 1.31 },
  TANDEM: { spec: 'TANDEM', max_cfl: 0.4, max_div: 1e-3, diffusion_number: 0.08,
    cycles: 12.0, peak_fraction: 0.9, cd_pen: 1.3, cd_cv: 1.31 },
  DISCONLY: { spec: 'DISCONLY', max_cfl: 0.4, max_div: 1e-3, diffusion_number: 0.08,
    cycles: 12.0, peak_fraction: 0.9, cd_pen: 1.3, cd_cv: 1.31,
    area_raster: 0.0, area_nominal: 0.0, leak_max: 0.0, leak_mean: 0.0 },
  PLAN: { spec: 'PLAN', max_cfl: 0.4, max_div: 1e-3, diffusion_number: 0.08,
    cycles: 12.0, peak_fraction: 0.9, cd_pen: 1.3, cd_cv: 1.31 },
  SECTION: { spec: 'SECTION', max_cfl: 0.4, max_div: 1e-3, diffusion_number: 0.08,
    cycles: 12.0, peak_fraction: 0.9, cd_pen: 1.3, cd_cv: 1.31 },
};

function run(a: Args) {
  return assess({
    spec: SPECS[a.spec],
    maxCfl: a.max_cfl ?? null,
    maxDiv: a.max_div ?? null,
    diffusionNumber: a.diffusion_number ?? 0,
    areaRaster: a.area_raster ?? null,
    areaNominal: a.area_nominal ?? null,
    cycles: a.cycles ?? 0,
    peakFraction: a.peak_fraction ?? 0,
    steady: a.steady ?? false,
    cdPen: a.cd_pen ?? null,
    cdCv: a.cd_cv ?? null,
    leakMax: a.leak_max ?? null,
    leakMean: a.leak_mean ?? null,
  });
}

export function selfTest() {
  const sig = signals();
  const hist = history();

  const validity = Object.fromEntries(
    Object.entries(CASES).map(([k, a]) => [k, run(a)]),
  );

  return {
    specs: SPECS,
    cases: CASES,
    signals: Object.fromEntries(
      Object.entries(sig).map(([k, v]) => [k, Array.from(v)]),
    ),
    history: {
      t: Array.from(hist.t), cd: Array.from(hist.cd), cl: Array.from(hist.cl),
      mask: hist.mask,
    },
    validity,
    strouhal: {
      s1: strouhal(sig.s1t, sig.s1),
      s2: strouhal(sig.s2t, sig.s2),
      s3: strouhal(sig.s3t, sig.s3),
      s4: strouhal(sig.s4t, sig.s4),
      s5: strouhal(sig.s5t, sig.s5),
      s6: strouhal(sig.s6t, sig.s6),
      s7: strouhal(sig.s7t, sig.s7),
      s8: strouhal(sig.s8t, sig.s8),
      s1_scaled: strouhal(sig.s1t, sig.s1, 2.5, 0.75),
    },
    cycles: {
      c1: cyclesInWindow(sig.s1t, 0.2),
      c2: cyclesInWindow(sig.s1t, null),
      c3: cyclesInWindow(sig.s1t, 0),
      c4: cyclesInWindow(sig.s1t, -0.3),
      c5: cyclesInWindow([1.0], 0.2),
      c6: cyclesInWindow(sig.s2t, 0.23, 2.0, 0.5),
    },
    summarise: {
      windowed: summarise(hist.t, hist.cd, hist.cl, hist.mask),
      empty: summarise(hist.t, hist.cd, hist.cl, hist.mask.map(() => false)),
    },
    recirc: Object.fromEntries(
      Object.entries(WAKE_FIELDS).map(([k, f]) => [
        k, recirculationLength(wakeField(f), f.ny, f.h, f.bodyX, f.bodyY, f.d),
      ]),
    ),
  };
}
