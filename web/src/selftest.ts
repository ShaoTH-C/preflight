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
    domain: dom,
    flow: { re, u_inf: 1.0, inlet: 'uniform', walls: 'slip' },
    time: { t_end: 60.0, t_stats_start: 20.0, dt: null, cfl_target: 0.4 },
    body: { ...body, naca: null, points: null },
    numerics: DEFAULT_NUMERICS,
    version: SCHEMA_VERSION,
  };
}

function cavity(name: string, re: number): CaseSpec {
  return {
    name,
    kind: 'cavity',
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

export function selfTest() {
  const sig = signals();
  const hist = history();

  const validity = {
    A: assess({
      spec: SPECS.A, maxCfl: 0.4, maxDiv: 1e-2, diffusionNumber: 0.08,
      cycles: 12.0, peakFraction: 0.95, cdPen: 1.35, cdCv: 1.36,
    }),
    B: assess({
      spec: SPECS.B, maxCfl: 0.7, maxDiv: 5e-2, diffusionNumber: 0.11,
      cycles: 3.0, peakFraction: 0.10, cdPen: 1.2, cdCv: 1.5,
    }),
    C: assess({
      spec: SPECS.C, maxCfl: 0.5, maxDiv: 5e-2, diffusionNumber: 0.1,
      steady: true, cdPen: 1.0, cdCv: null,
    }),
    D: assess({ spec: SPECS.D, maxCfl: 0.45, maxDiv: 1e-11, diffusionNumber: 0.09 }),
    E: assess({ spec: SPECS.E, maxCfl: 0.45, maxDiv: 1e-11, diffusionNumber: 0.09 }),
    F: assess({
      spec: SPECS.F, maxCfl: 0.3, maxDiv: 4e-10, diffusionNumber: 0.125,
      areaRaster: 101, areaNominal: 100, leakMax: 0.005,
      cycles: 10.0, peakFraction: 0.40, cdPen: 1.0, cdCv: 1.05,
    }),
    G: assess({
      spec: SPECS.A, maxCfl: Infinity, maxDiv: NaN, diffusionNumber: 0.05,
      cycles: NaN, peakFraction: 0.95, cdPen: 1.35, cdCv: 1.36,
    }),
    H: assess({
      spec: SPECS.A, maxCfl: 0.4, maxDiv: 1.5e-5, diffusionNumber: 0.08,
      cycles: 12.0, peakFraction: 0.95, cdPen: 1.35, cdCv: 1.36,
    }),
  };

  return {
    specs: SPECS,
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
