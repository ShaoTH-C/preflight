import './style.css';

import type { CaseSpec } from '@contract';
import { cellSize } from '@contract';
import { axis, nominalArea, volumeFraction } from './geometry/shapes';
import { GpuSolver } from './solver/gpu';
import { assess } from './validity';
import { FieldView } from './ui/canvas';
import { Controls, SOR_DIVERGES_BELOW, autostart, buildSpec } from './ui/controls';
import { Panel } from './ui/panel';
import { Series, stats } from './ui/series';

const BATCH = 32;

interface Rig {
  solver: GpuSolver;
  chiC: Float32Array;
  chiU: Float32Array;
  chiV: Float32Array;
  areaRaster: number;
  areaNominal: number;
}

const canvas = document.getElementById('field') as HTMLCanvasElement;
const legend = document.getElementById('legend')!;
const statusEl = document.getElementById('status')!;

const view = new FieldView(canvas, legend);
const controls = new Controls(document.getElementById('controls')!);
const panel = new Panel(document.getElementById('panel')!, document.getElementById('verdict')!);
const series = new Series();

let rig: Rig | null = null;
let generation = 0;
let running = false;
let maxCfl = 0;
let maxDiv = 0;
let leakMax = 0;
let stepsPerSecond = 0;
let failure = '';

function maxAbs(a: Float32Array): number {
  let m = 0;
  for (const x of a) {
    const v = Math.abs(x);
    if (v > m) m = v;
  }
  return m;
}

function maxAbsInside(a: Float32Array, chi: Float32Array): number {
  let m = 0;
  for (let k = 0; k < a.length; k++) {
    if (chi[k] <= 0.5) continue;
    const v = Math.abs(a[k]);
    if (v > m) m = v;
  }
  return m;
}

async function assemble(spec: CaseSpec): Promise<Rig> {
  const { nx, ny } = spec.domain;
  const h = cellSize(spec);
  const body = spec.body!;
  const chiC = volumeFraction(body, axis(nx, h, false), axis(ny, h, false), h);
  let cells = 0;
  for (const c of chiC) cells += c;
  return {
    solver: await GpuSolver.create(spec, BATCH),
    chiC,
    chiU: volumeFraction(body, axis(nx + 1, h, true), axis(ny, h, false), h),
    chiV: volumeFraction(body, axis(nx, h, false), axis(ny + 1, h, true), h),
    areaRaster: cells * h * h,
    areaNominal: nominalArea(body),
  };
}

function halt(message: string) {
  failure = message;
  running = false;
  controls.setRunning(false);
  status();
}

function status() {
  const s = rig?.solver;
  statusEl.dataset.error = failure ? '1' : '0';
  statusEl.dataset.t = s ? s.t.toFixed(4) : '';
  statusEl.dataset.steps = s ? String(s.steps) : '';
  statusEl.dataset.running = running ? '1' : '0';
  if (failure) {
    statusEl.textContent = failure;
    return;
  }
  if (!s) {
    statusEl.textContent = 'building';
    return;
  }
  statusEl.textContent = `t = ${s.t.toFixed(3)} · step ${s.steps}`
    + ` · ${stepsPerSecond > 0 ? `${stepsPerSecond.toFixed(0)} steps/s` : 'idle'}`
    + ` · ${running ? 'running' : 'paused'}`;
}

function refresh() {
  if (!rig) return;
  const { solver } = rig;
  const tStatsStart = solver.spec.time.t_stats_start;
  const summary = stats(series, tStatsStart);
  panel.render({
    validity: assess({
      spec: solver.spec,
      maxCfl,
      maxDiv,
      diffusionNumber: (solver.nu * solver.dt) / solver.h ** 2,
      areaRaster: rig.areaRaster,
      areaNominal: rig.areaNominal,
      cycles: summary?.cycles ?? 0,
      peakFraction: summary?.peakFraction ?? 0,
      steady: summary?.steady ?? false,
      cdPen: summary?.cdMean ?? series.last?.cd ?? null,
      cdCv: null,
      leakMax: solver.steps > 0 ? leakMax : null,
    }),
    stats: summary,
    series,
    tStatsStart,
    t: solver.t,
    maxDiv,
    maxCfl,
    triggerT: solver.spec.numerics.trigger_t,
    keepsImpulsiveStart: series.length > 0 && series.from(tStatsStart) === 0
      && series.t[0] <= 1.5 * solver.dt,
    keepsTrigger: tStatsStart < solver.spec.numerics.trigger_t,
  });
  status();
}

async function paint() {
  if (!rig) return;
  const { solver, chiU, chiV } = rig;
  const [u, v, p] = await Promise.all([solver.field('u'), solver.field('v'), solver.field('p')]);
  maxCfl = Math.max(maxCfl, (Math.max(maxAbs(u), maxAbs(v)) * solver.dt) / solver.h);
  leakMax = Math.max(maxAbsInside(u, chiU), maxAbsInside(v, chiV)) / solver.spec.flow.u_inf;
  view.draw(u, v, p, controls.settings.field);
}

async function frame() {
  const mine = generation;
  const active = rig;
  if (!running || !active) return;
  const started = performance.now();

  try {
    const samples = await active.solver.run(BATCH);
    if (mine !== generation) return;
    for (const s of samples) {
      const [cd, cl] = active.solver.coefficients(s.fx, s.fy);
      if (!Number.isFinite(cd) || !Number.isFinite(cl)) {
        halt(`solve diverged at t = ${s.t.toFixed(3)}; ${active.solver.sorSweeps < SOR_DIVERGES_BELOW
          ? `${active.solver.sorSweeps} pressure sweeps is below ${SOR_DIVERGES_BELOW}, which diverges on its own`
          : 'no cause is measured here — more pressure sweeps or a finer grid is the usual fix'}`);
        return;
      }
      series.push(s.t, cd, cl);
    }
    maxDiv = Math.max(maxDiv, await active.solver.maxDivergence());
    if (mine !== generation) return;
    await paint();
  } catch (e) {
    halt(String(e instanceof Error ? e.message : e));
    return;
  }
  if (mine !== generation) return;

  const rate = (BATCH / Math.max(1, performance.now() - started)) * 1000;
  stepsPerSecond = stepsPerSecond === 0 ? rate : 0.8 * stepsPerSecond + 0.2 * rate;
  refresh();

  if (active.solver.errors.length > 0) {
    halt(`WebGPU: ${active.solver.errors.join(' | ')}`);
    return;
  }
  if (running) requestAnimationFrame(() => void frame());
}

async function rebuild() {
  const mine = ++generation;
  running = false;
  controls.setRunning(false);
  failure = '';
  series.clear();
  maxCfl = 0;
  maxDiv = 0;
  leakMax = 0;
  stepsPerSecond = 0;
  rig = null;
  status();

  const spec = buildSpec(controls.settings);
  let next: Rig;
  try {
    next = await assemble(spec);
  } catch (e) {
    halt(String(e instanceof Error ? e.message : e));
    return;
  }
  if (mine !== generation) return;
  rig = next;
  next.solver.sorSweeps = controls.settings.sorSweeps;

  view.setSpec(spec, next.chiC);
  controls.setDerived([
    `grid  ${spec.domain.nx} x ${spec.domain.ny} = ${spec.domain.nx * spec.domain.ny} cells`,
    `h     ${cellSize(spec).toExponential(3)} d`,
    `dt    ${next.solver.dt.toExponential(3)} d/u`,
    `nu    ${next.solver.nu.toExponential(3)}`,
    `body  x = ${spec.body!.x} d, ${spec.domain.lx - spec.body!.x} d of wake`,
    `spec  angle_deg = ${spec.body!.angle_deg}`,
  ]);
  await paint();
  refresh();
}

function toggle() {
  if (failure) return;
  running = !running;
  controls.setRunning(running);
  status();
  if (running) void frame();
}

controls.onChange = (change) => {
  if (change === 'rebuild') {
    void rebuild();
    return;
  }
  if (change === 'restat' && rig) {
    rig.solver.sorSweeps = controls.settings.sorSweeps;
    series.clear();
    maxCfl = 0;
    maxDiv = 0;
  }
  void paint();
  refresh();
};

controls.onCommand = (cmd) => {
  if (cmd === 'reset') void rebuild();
  else toggle();
};

if (!navigator.gpu) {
  const blocked = document.createElement('p');
  blocked.className = 'blocked';
  blocked.textContent = 'This browser has no WebGPU. wakelab needs it to solve anything, and'
    + ' a picture without a solve behind it would not be a number you could use.';
  canvas.replaceWith(blocked);
  legend.remove();
  halt('no WebGPU adapter');
} else {
  void rebuild().then(() => {
    if (autostart() && !failure) toggle();
  });
}
