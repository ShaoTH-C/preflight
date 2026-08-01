import type { CaseSpec } from '@contract';
import { GpuSolver } from './solver/gpu';

declare global {
  interface Window {
    wakelab: {
      run(spec: CaseSpec, steps: number, sorSweeps?: number): Promise<unknown>;
    };
  }
}

window.wakelab = {
  async run(spec: CaseSpec, steps: number, sorSweeps = 24) {
    const s = await GpuSolver.create(spec, steps);
    s.sorSweeps = sorSweeps;
    const hist = await s.run(steps);
    const [u, v, p] = await Promise.all([s.field('u'), s.field('v'), s.field('p')]);
    const last = hist[hist.length - 1];
    const [cd, cl] = s.coefficients(last.fx, last.fy);
    return {
      errors: s.errors,
      dt: s.dt,
      t: s.t,
      steps: s.steps,
      cd,
      cl,
      max_div: await s.maxDivergence(),
      fx: hist.map((x) => x.fx),
      fy: hist.map((x) => x.fy),
      u: Array.from(u),
      v: Array.from(v),
      p: Array.from(p),
    };
  },
};

document.title = 'wakelab verify ready';
