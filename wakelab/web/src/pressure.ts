import type { CaseSpec } from '@contract';
import { GpuSolver } from './solver/gpu';

declare global {
  interface Window {
    wakelabPressure: {
      run(spec: CaseSpec, steps: number, sorSweeps: number, sampleEvery?: number):
        Promise<unknown>;
    };
  }
}

const BATCH = 256;

export async function run(spec: CaseSpec, steps: number, sorSweeps: number,
                          sampleEvery = 4) {
  const s = await GpuSolver.create(spec, BATCH);
  s.sorSweeps = sorSweeps;

  const t: number[] = [];
  const cd: number[] = [];
  const cl: number[] = [];
  const started = performance.now();
  let done = 0;
  let diverged = false;

  let maxDiv = 0;

  while (done < steps && !diverged) {
    const hist = await s.run(Math.min(BATCH, steps - done));
    maxDiv = Math.max(maxDiv, await s.maxDivergence());
    for (let i = 0; i < hist.length; i++) {
      const [a, b] = s.coefficients(hist[i].fx, hist[i].fy);
      if (!Number.isFinite(a) || !Number.isFinite(b)) {
        diverged = true;
        break;
      }
      if ((done + i) % sampleEvery === 0) {
        t.push(hist[i].t);
        cd.push(a);
        cl.push(b);
      }
    }
    done += hist.length;
    if (s.errors.length > 0) break;
  }

  return {
    sweeps: sorSweeps,
    diverged,
    errors: s.errors,
    dt: s.dt,
    steps: s.steps,
    wall_ms: performance.now() - started,
    max_div: maxDiv,
    max_div_final: await s.maxDivergence(),
    t,
    cd,
    cl,
  };
}

window.wakelabPressure = { run };
