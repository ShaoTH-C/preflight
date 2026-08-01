import type { CaseSpec } from '@contract';
import { DEFAULT_NUMERICS, SCHEMA_VERSION, bodies } from '@contract';
import { axis, volumeFraction } from './geometry/shapes';
import { GpuSolver } from './solver/gpu';
import { FieldRenderer } from './solver/render';

declare global {
  interface Window {
    leakcheck(steps: number, cellsPerD?: number): Promise<unknown>;
  }
}

function spec(cellsPerD: number): CaseSpec {
  const lx = 12;
  const ly = 6;
  return {
    name: 'leakcheck',
    kind: 'external',
    view: 'side',
    domain: { lx, ly, nx: lx * cellsPerD, ny: ly * cellsPerD },
    flow: { re: 200, u_inf: 1, inlet: 'uniform', walls: 'slip' },
    time: { t_end: 1e6, t_stats_start: 0, dt: null, cfl_target: 0.5 },
    body: {
      kind: 'naca', x: 4, y: 3, d: 1, angle_deg: 4, naca: '2412', points: null, ref: null,
      aspect: 1,
    },
    extra: [{
      kind: 'naca', x: 6.5, y: 3, d: 0.6, angle_deg: -4, naca: '0012', points: null, ref: null,
      aspect: 1,
    }],
    numerics: DEFAULT_NUMERICS,
    version: SCHEMA_VERSION,
  };
}

function exactMean(u: Float32Array, v: Float32Array, chiU: Float32Array, chiV: Float32Array) {
  let sum = 0;
  let count = 0;
  for (let k = 0; k < u.length; k++) {
    if (chiU[k] > 0.5) {
      sum += Math.abs(u[k]);
      count++;
    }
  }
  for (let k = 0; k < v.length; k++) {
    if (chiV[k] > 0.5) {
      sum += Math.abs(v[k]);
      count++;
    }
  }
  return { mean: count > 0 ? sum / count : 0, count };
}

window.leakcheck = async (steps: number, cellsPerD = 16) => {
  const s = spec(cellsPerD);
  const { nx, ny } = s.domain;
  const h = s.domain.lx / nx;
  const all = bodies(s);
  const chi = {
    centre: volumeFraction(all, axis(nx, h, false), axis(ny, h, false), h),
    u: volumeFraction(all, axis(nx + 1, h, true), axis(ny, h, false), h),
    v: volumeFraction(all, axis(nx, h, false), axis(ny + 1, h, true), h),
  };

  const solver = await GpuSolver.create(s, steps);
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 320;
  const renderer = new FieldRenderer(canvas, solver.handles(), s, chi);

  await solver.run(steps);
  renderer.draw('vorticity', { x: 0, y: 0, scale: 40 }, 0);
  const gpu = await renderer.readStats();

  const [u, v] = await Promise.all([solver.field('u'), solver.field('v')]);
  const cpu = exactMean(u, v, chi.u, chi.v);

  const rel = cpu.mean === 0 ? 0 : Math.abs(gpu!.leakMean - cpu.mean) / cpu.mean;
  return {
    grid: `${nx} x ${ny}`,
    facesInsideBody: cpu.count,
    gpuMean: gpu!.leakMean,
    cpuMeanFloat64: cpu.mean,
    relativeError: rel,
    errors: solver.errors,
  };
};

document.title = 'leakcheck ready';
