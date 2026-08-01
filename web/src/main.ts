import './style.css';

import type { Body, CaseSpec } from '@contract';
import { bodies, cellSize, refKind } from '@contract';
import { axis, nominalArea, volumeFraction } from './geometry/shapes';
import { GpuSolver } from './solver/gpu';
import type { Chi } from './solver/render';
import { assess } from './validity';
import { FieldView } from './ui/canvas';
import { Controls, SOR_DIVERGES_BELOW, autostart, buildSpec } from './ui/controls';
import { showDevice } from './ui/device';
import { advanceText, duration, untilOpen } from './ui/pace';
import { Panel } from './ui/panel';
import type { PerBodyRow } from './ui/panel';
import { Series, bodyStats, stats } from './ui/series';

declare global {
  interface Window {
    wakelabAlive?: boolean;
    wakelabReady?: boolean;
    wakelabFail?: (what: string) => void;
  }
}

// index.html waits for this
window.wakelabAlive = true;

const BATCH = 32;

const STATS_EVERY = 4;

interface BodyRef {
  label: string;
  refKind: 'frontal' | 'chord';
  refLength: number;
}

interface Rig {
  solver: GpuSolver;
  chi: Chi;
  areaRaster: number;
  areaNominal: number;
  refs: BodyRef[];
}

function describeBody(b: Body, k: number): string {
  const what = b.kind === 'naca' ? `naca ${b.naca}` : b.kind;
  return `body ${k + 1}, ${what}`;
}

const pick = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = pick<HTMLCanvasElement>('field');
const legend = pick('legend');
const statusEl = pick('status');
const deviceEl = pick('device');
const rawEl = pick('raw');
const dlTxt = pick<HTMLAnchorElement>('dl-txt');
const dlCsv = pick<HTMLAnchorElement>('dl-csv');

const view = new FieldView(canvas, pick<HTMLCanvasElement>('ghost'), legend);
const controls = new Controls(pick('controls'));
const panel = new Panel(
  { run: pick('run'), results: pick('results'), checks: pick('checks'), verdict: pick('verdict') },
  pick<HTMLCanvasElement>('trace'),
  pick('trace-caption'),
);
const series = new Series();

let rig: Rig | null = null;
let generation = 0;
let running = false;
// null until the GPU was read once, 0 would count as a pass
let maxCfl: number | null = null;
let maxDiv: number | null = null;
let leakMax: number | null = null;
let leakMean: number | null = null;
let stepsPerSecond = 0;
let failure = '';

async function assemble(spec: CaseSpec): Promise<Rig> {
  const { nx, ny } = spec.domain;
  const h = cellSize(spec);
  const all = bodies(spec);
  const centre = volumeFraction(all, axis(nx, h, false), axis(ny, h, false), h);
  let cells = 0;
  for (const c of centre) cells += c;
  const solver = await GpuSolver.create(spec, BATCH);
  if (solver.hRefBody.length !== all.length) {
    solver.destroy();
    throw new Error(`the solver divides ${solver.hRefBody.length} bodies and the spec asks`
      + ` for ${all.length}; the per-body forces would be attributed to the wrong body`);
  }
  return {
    solver,
    chi: {
      centre,
      u: volumeFraction(all, axis(nx + 1, h, true), axis(ny, h, false), h),
      v: volumeFraction(all, axis(nx, h, false), axis(ny + 1, h, true), h),
    },
    areaRaster: cells * h * h,
    areaNominal: all.reduce((sum, b) => sum + nominalArea(b), 0),
    refs: all.map((b, k) => ({
      label: describeBody(b, k),
      refKind: refKind(b),
      refLength: solver.hRefBody[k],
    })),
  };
}

function halt(message: string) {
  failure = message;
  running = false;
  controls.setRunning(false);
  window.wakelabReady = true;
  status();
  if (!rig) window.wakelabFail?.(message);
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
  const advance = stepsPerSecond * s.dt;
  const wait = untilOpen(s.t, s.spec.time.t_stats_start, running ? advance : 0);
  statusEl.textContent = `t = ${s.t.toFixed(3)} · step ${s.steps}`
    + ` · ${stepsPerSecond > 0 ? `${stepsPerSecond.toFixed(0)} steps/s, ${advanceText(advance)}`
      : 'idle'}`
    + (wait === null ? '' : ` · window opens in about ${duration(wait)}`)
    + ` · ${running ? 'running' : 'paused'}`
    + ` · on ${s.adapterName}`;
}

function rawReport(summary: ReturnType<typeof stats>): string {
  if (!rig) return '';
  const { solver } = rig;
  const s = solver.spec;
  const b = s.body;
  const pad = (k: string) => k.padEnd(16, ' ');
  const lines = [
    `case            ${s.name}`,
    `solver          wakelab webgpu, red-black SOR to a fixed budget`,
    `adapter         ${solver.adapterName}`,
    '',
    `${pad('grid')}${s.domain.nx} x ${s.domain.ny} = ${s.domain.nx * s.domain.ny} cells`,
    `${pad('h')}${cellSize(s).toExponential(4)} d`,
    `${pad('domain')}${s.domain.lx} x ${s.domain.ly} d`,
    ...bodies(s).map((body, k) => `${pad(k === 0 ? 'body' : `body ${k + 1}`)}`
      + `${body.kind}${body.naca ? ` ${body.naca}` : ''} chord ${body.d} d`
      + ` at x = ${body.x} d, y = ${body.y} d, angle_deg ${body.angle_deg}`),
    ...(s.disks ?? []).flatMap((k, n) => [
      `${pad(s.disks!.length > 1 ? `disc ${n + 1}` : 'disc')}`
        + `x = ${k.x} d, y = ${k.y} d, span ${k.span} d, thickness ${k.thickness} d,`
        + ` angle_deg ${k.angle_deg}`,
      `${pad('')}ct ${k.ct.toFixed(6)} in the 2D convention,`
        + ` thrust ${(0.5 * s.flow.u_inf ** 2 * k.ct * k.span).toFixed(6)},`
        + ` ${(k.span / cellSize(s)).toFixed(1)} x ${(k.thickness / cellSize(s)).toFixed(1)} cells`,
    ]),
    `${pad('view')}${s.view === 'top' ? 'top, a horizontal slice: no wing lift in plane'
      : 'side, a vertical slice'}`,
    `${pad('angles')}${s.view === 'top' ? 'positive is nose left (yaw)' : 'positive is nose up'}`,
    `${pad('reference')}${b ? `${refKind(b)} = ${solver.hRef.toFixed(6)} d`
      + `${s.extra?.length ? ', the primary body only' : ''}`
      : `disc span = ${solver.hRef.toFixed(6)} d, there being no body`}`,
    ...(rig.refs.length > 1 ? rig.refs.map((r, k) => `${pad(k === 0 ? '  per body' : '')}`
      + `${r.label}: ${r.refKind} = ${r.refLength.toFixed(6)} d`) : []),
    '',
    `${pad('re')}${s.flow.re}`,
    `${pad('nu')}${solver.nu.toExponential(4)}`,
    `${pad('u_inf')}${s.flow.u_inf}`,
    `${pad('walls')}${s.flow.walls}`,
    `${pad('dt')}${solver.dt.toExponential(4)} d/u`,
    `${pad('diffusion')}${((solver.nu * solver.dt) / solver.h ** 2).toExponential(4)}`,
    `${pad('sor sweeps')}${solver.sorSweeps}`,
    `${pad('penalty iters')}${s.numerics.penalty_iters}`,
    `${pad('eta')}${s.numerics.eta}`,
    '',
    `${pad('step')}${solver.steps}`,
    `${pad('t')}${solver.t.toFixed(4)} d/u`,
    `${pad('rate')}${stepsPerSecond > 0
      ? `${stepsPerSecond.toFixed(0)} steps/s, ${advanceText(stepsPerSecond * solver.dt)}`
      : 'not measured yet'}`,
    `${pad('max cfl')}${maxCfl === null ? 'not sampled yet' : maxCfl.toFixed(4)}`,
    `${pad('max |div u|')}${maxDiv === null ? 'not sampled yet' : maxDiv.toExponential(4)}`,
    `${pad('body leak')}${leakMax === null
      ? 'not sampled yet' : `${(100 * leakMax).toFixed(3)} % of u_inf`}`,
  ];
  if (summary) {
    lines.push(
      '',
      `${pad('window')}t ${summary.tFrom.toFixed(3)} .. ${summary.tTo.toFixed(3)}`
        + `, n = ${summary.n}`,
      `${pad('cd_mean')}${summary.cdMean.toFixed(6)}`,
      `${pad('cd_rms')}${summary.cdRms.toFixed(6)}`,
      `${pad('cd_max')}${summary.cdMax.toFixed(6)}`,
      `${pad('cl_mean')}${summary.clMean.toFixed(6)}`,
      `${pad('cl_rms')}${summary.clRms.toFixed(6)}`,
      `${pad('cl_max')}${summary.clMax.toFixed(6)}`,
      `${pad('st')}${summary.st === null ? 'none' : summary.st.toFixed(6)}`,
      `${pad('cycles')}${summary.cycles.toFixed(2)}`,
    );
    if (rig.refs.length > 1) {
      lines.push('');
      for (const [k, r] of rig.refs.entries()) {
        const w = bodyStats(series, s.time.t_stats_start, k);
        lines.push(`${pad(k === 0 ? 'per body' : '')}${r.label}: `
          + (w
            ? `cd_mean ${w.cdMean.toFixed(6)}, cd_rms ${w.cdRms.toFixed(6)},`
              + ` cl_mean ${w.clMean.toFixed(6)}, cl_rms ${w.clRms.toFixed(6)}`
            : 'not reported by this solver'));
      }
    }
  } else {
    lines.push('', 'no averaging window yet');
  }
  return lines.join('\n');
}

function seriesCsv(): string {
  const rows = ['t,cd,cl'];
  for (let i = 0; i < series.length; i++) {
    rows.push(`${series.t[i]},${series.cd[i]},${series.cl[i]}`);
  }
  return rows.join('\n');
}

function attach(link: HTMLAnchorElement, text: string, type: string) {
  if (link.dataset.url) URL.revokeObjectURL(link.dataset.url);
  const url = URL.createObjectURL(new Blob([text], { type }));
  link.dataset.url = url;
  link.href = url;
}

function perBodyRows(tStatsStart: number): { rows: PerBodyRow[] | null; why: string } {
  if (!rig || rig.refs.length < 2) return { rows: null, why: '' };
  const rows = rig.refs.map((r, k) => ({ ...r, stats: bodyStats(series, tStatsStart, k) }));
  if (rows.every((r) => r.stats === null)) {
    return { rows, why: `Filled in once the averaging window opens at t = ${tStatsStart}.` };
  }
  return { rows, why: '' };
}

function refresh() {
  if (!rig) return;
  const { solver } = rig;
  const tStatsStart = solver.spec.time.t_stats_start;
  const summary = stats(series, tStatsStart);
  const split = perBodyRows(tStatsStart);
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
      leakMean: solver.steps > 0 ? leakMean : null,
    }),
    stats: summary,
    series,
    tStatsStart,
    t: solver.t,
    maxDiv,
    maxCfl,
    advance: stepsPerSecond * solver.dt,
    stepsPerSecond,
    running,
    triggerT: solver.spec.numerics.trigger_t,
    refKind: solver.spec.body ? refKind(solver.spec.body) : null,
    refLength: solver.hRef,
    keepsImpulsiveStart: series.length > 0 && series.from(tStatsStart) === 0
      && series.t[0] <= 1.5 * solver.dt,
    keepsTrigger: tStatsStart < solver.spec.numerics.trigger_t,
    perBody: split.rows,
    perBodyWhy: split.why,
  });
  controls.setRate(stepsPerSecond);
  const raw = rawReport(summary);
  rawEl.textContent = raw;
  attach(dlTxt, raw, 'text/plain');
  attach(dlCsv, seriesCsv(), 'text/csv');
  status();
}

function paint() {
  if (!rig) return;
  view.draw(controls.settings.field);
}

async function collectStats() {
  if (!rig) return;
  const { solver } = rig;
  const s = await view.readStats();
  if (!s) return;
  maxCfl = Math.max(maxCfl ?? 0, (s.maxVel * solver.dt) / solver.h);
  // before the first step the body is full of free stream
  if (solver.steps > 0) {
    leakMax = Math.max(leakMax ?? 0, s.leak / solver.spec.flow.u_inf);
    leakMean = s.leakMean / solver.spec.flow.u_inf;
  }
}

let loop: Promise<void> | null = null;

function frame(): Promise<void> {
  if (!loop) loop = drive().finally(() => { loop = null; });
  return loop;
}

async function drive() {
  while (running && rig) {
    const mine = generation;
    const active = rig;
    const started = performance.now();
    try {
      const samples = await active.solver.run(BATCH);
      // continue and not return, this is the only loop
      if (mine !== generation) continue;
      if (active.solver.steps === BATCH) await view.readStats();
      if (mine !== generation) continue;
      for (const s of samples) {
        const [cd, cl] = active.solver.coefficients(s.fx, s.fy);
        if (!Number.isFinite(cd) || !Number.isFinite(cl)) {
          halt(`solve diverged at t = ${s.t.toFixed(3)}; ${active.solver.sorSweeps < SOR_DIVERGES_BELOW
            ? `${active.solver.sorSweeps} pressure sweeps is below ${SOR_DIVERGES_BELOW}, which diverges on its own`
            : 'no cause is measured here — more pressure sweeps or a finer grid is the usual fix'}`);
          return;
        }
        const own = active.solver.bodyCoefficients(s.fxBody, s.fyBody);
        series.push(s.t, cd, cl, own.map((c) => c[0]), own.map((c) => c[1]));
      }
      maxDiv = Math.max(maxDiv ?? 0, await active.solver.maxDivergence());
      if (mine !== generation) continue;
      paint();
      if (active.solver.steps % (STATS_EVERY * BATCH) < BATCH) await collectStats();
    } catch (e) {
      halt(String(e instanceof Error ? e.message : e));
      return;
    }
    if (mine !== generation) continue;

    const rate = (BATCH / Math.max(1, performance.now() - started)) * 1000;
    stepsPerSecond = stepsPerSecond === 0 ? rate : 0.8 * stepsPerSecond + 0.2 * rate;
    refresh();

    if (active.solver.errors.length > 0) {
      halt(`WebGPU: ${active.solver.errors.join(' | ')}`);
      return;
    }
    // a hidden tab never gets another animation frame, so end here
    if (!running || !rig) return;
    await new Promise((r) => requestAnimationFrame(r));
  }
}

async function rebuild() {
  const mine = ++generation;
  running = false;
  controls.setRunning(false);
  failure = '';
  series.clear();
  maxCfl = null;
  maxDiv = null;
  leakMax = null;
  leakMean = null;
  stepsPerSecond = 0;
  const previous = rig;
  rig = null;
  showDevice(deviceEl, '');
  status();
  // a running batch still maps the buffers destroy() frees
  await loop;
  if (mine !== generation) return;

  try {
    const spec = buildSpec(controls.settings);
    const next = await assemble(spec);
    if (mine !== generation) {
      next.solver.destroy();
      return;
    }
    rig = next;
    next.solver.sorSweeps = controls.settings.sorSweeps;
    showDevice(deviceEl, next.solver.adapterName);

    // before destroy(), a dead device reads back zeros
    view.setSpec(spec, next.solver.handles(), next.chi);
    previous?.solver.destroy();
    controls.setDerived([
      `grid  ${spec.domain.nx} x ${spec.domain.ny} = ${spec.domain.nx * spec.domain.ny} cells`,
      `h     ${cellSize(spec).toExponential(3)} d`,
      `dt    ${next.solver.dt.toExponential(3)} d/u`,
      `nu    ${next.solver.nu.toExponential(3)}`,
      ...bodies(spec).map((b, k) => `b${k + 1}    x = ${b.x} d,`
        + ` ${+(spec.domain.lx - b.x).toFixed(2)} d of wake, angle_deg = ${b.angle_deg}`),
      ...(spec.disks ?? []).map((k, n) => `d${n + 1}    ct = ${k.ct.toFixed(3)} 2D,`
        + ` span ${(k.span / cellSize(spec)).toFixed(1)} cells`),
    ]);
    paint();
    await collectStats();
    if (mine !== generation) return;
    refresh();
    // headless tools wait for this
    window.wakelabReady = true;
    if (running) void frame();
  } catch (e) {
    view.clear();
    previous?.solver.destroy();
    halt(String(e instanceof Error ? e.message : e));
  }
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
    maxCfl = null;
    maxDiv = null;
  }
  paint();
  refresh();
  if (!running) void collectStats().then(refresh);
};

controls.onCommand = (cmd) => {
  if (cmd === 'reset') void rebuild();
  else toggle();
};

view.onMove = (target, x, y) => controls.moveItem(target.kind, target.index, x, y);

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
    if (autostart() && !failure && !running) toggle();
  });
}
