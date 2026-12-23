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
import { advanceText } from './ui/pace';
import { Panel } from './ui/panel';
import type { PerBodyRow } from './ui/panel';
import { Series, bodyStats, stats } from './ui/series';
import { T, lang, switchLang } from './ui/text';

declare global {
  interface Window {
    wakelabAlive?: boolean;
    wakelabReady?: boolean;
    wakelabFail?: (what: string) => void;
  }
}

// index.html waits for this
window.wakelabAlive = true;

const FRAME_MS = 15;
const MAX_BATCH = 32;

// frames between readbacks
const STATS_EVERY = 4;

// the impulsive start has ten times the residual, keep it out of the maxima
const SETTLE_STEPS = 32;

const REFRESH_MS = 200;

const CASES: [string, string][] = [
  [T.cases.cylinder, '?'],
  [T.cases.wing, '?re=1000&cells=14&lx=26&ly=12&b1=naca_2412_4_6.5_6_18_1'],
  [T.cases.tail, '?re=800&cells=14&lx=28&ly=12&b1=naca_2412_4_6_6.5_10_1&b2=naca_0012_2_14_5.5_-4_1'],
  [T.cases.disc, '?re=400&lx=26&ly=12&b1=ellipse_-_4_13_6_0_0.3&k1=0.7_2.4_7_6_0'],
];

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
  const what = b.kind === 'naca' ? `NACA ${b.naca}`
    : b.kind === 'polygon' ? T.shapes.section : T.shapes[b.kind];
  return `${T.body(k + 1)}, ${what}`;
}

const pick = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = pick<HTMLCanvasElement>('field');
const legend = pick('legend');
const statusEl = pick('status');
const deviceEl = pick('device');
const rawEl = pick('raw');
const dlTxt = pick<HTMLAnchorElement>('dl-txt');
const dlCsv = pick<HTMLAnchorElement>('dl-csv');

const toggleBtn = pick<HTMLButtonElement>('toggle');

document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
for (const node of document.querySelectorAll<HTMLElement>('[data-t]')) {
  node.textContent = String(T[node.dataset.t as keyof typeof T]);
}
if (matchMedia('(pointer: coarse)').matches) pick('hint').textContent = T.hintTouch;
pick('lang').textContent = T.other;
pick('lang').onclick = switchLang;
pick('cases').append(...CASES.map(([label, href]) => {
  const a = document.createElement('a');
  a.href = href;
  a.textContent = label;
  return a;
}));

const view = new FieldView(canvas, pick<HTMLCanvasElement>('ghost'), legend);
const controls = new Controls(pick('controls'), pick<HTMLSelectElement>('field-pick'));
const panel = new Panel(
  {
    readouts: pick('readouts'),
    perBody: pick('per-body'),
    verdict: pick('verdict'),
    checks: pick('checks'),
    all: pick('all'),
  },
  pick<HTMLCanvasElement>('trace'),
);
const series = new Series();

let rig: Rig | null = null;
let generation = 0;
let wanted = autostart();
let running = false;
let batch = 4;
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
  const solver = await GpuSolver.create(spec, MAX_BATCH);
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
  toggleBtn.textContent = wanted && !failure ? T.pause : T.start;
  toggleBtn.disabled = failure !== '';
  if (failure) {
    statusEl.textContent = failure;
    return;
  }
  if (!s) {
    statusEl.textContent = T.building;
    return;
  }
  statusEl.textContent = [
    running ? T.running : T.paused,
    `t = ${s.t.toFixed(1)}`,
    stepsPerSecond > 0 ? T.steps(stepsPerSecond.toFixed(0)) : '',
    T.gpu(s.adapterName),
  ].filter(Boolean).join(T.comma);
}

function rawReport(summary: ReturnType<typeof stats>): string {
  if (!rig) return '';
  const { solver } = rig;
  const s = solver.spec;
  const b = s.body;
  const pad = (k: string) => k.padEnd(16, ' ');
  const lines = [
    `case            ${s.name}`,
    `solver          preflight webgpu, red-black SOR to a fixed budget`,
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

function download(link: HTMLAnchorElement, type: string, make: () => string) {
  link.onclick = () => {
    if (link.dataset.url) URL.revokeObjectURL(link.dataset.url);
    const url = URL.createObjectURL(new Blob([make()], { type }));
    link.dataset.url = url;
    link.href = url;
  };
}
download(dlTxt, 'text/plain', () => rawEl.textContent ?? '');
download(dlCsv, 'text/csv', seriesCsv);

function perBodyRows(tStatsStart: number): PerBodyRow[] | null {
  if (!rig || rig.refs.length < 2) return null;
  return rig.refs.map((r, k) => ({ ...r, stats: bodyStats(series, tStatsStart, k) }));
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
    perBody: perBodyRows(tStatsStart),
  });
  controls.setRate(stepsPerSecond);
  rawEl.textContent = rawReport(summary);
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

// two loops would map the same readback buffer
let loop: Promise<void> | null = null;

function frame(): Promise<void> {
  if (!loop) loop = drive().finally(() => { loop = null; });
  return loop;
}

async function drive() {
  let last = 0;
  let ran = 0;
  let refreshed = 0;
  let frames = 0;
  let divergenceAt = 0;
  while (running && rig) {
    const mine = generation;
    const active = rig;
    const started = performance.now();
    const steps = batch;
    // more than a second is a hidden tab
    if (last > 0 && started - last < 1000) {
      const rate = (ran / (started - last)) * 1000;
      stepsPerSecond = stepsPerSecond === 0 ? rate : 0.9 * stepsPerSecond + 0.1 * rate;
    }
    last = started;
    ran = steps;
    const before = active.solver.steps;
    try {
      const samples = await active.solver.run(steps);
      // continue and not return, this is the only loop
      if (mine !== generation) continue;
      const settled = active.solver.steps >= SETTLE_STEPS;
      if (settled && before < SETTLE_STEPS) await view.readStats();
      if (mine !== generation) continue;
      for (const s of samples) {
        const [cd, cl] = active.solver.coefficients(s.fx, s.fy);
        if (!Number.isFinite(cd) || !Number.isFinite(cl)) {
          halt(T.diverged(s.t.toFixed(2), active.solver.sorSweeps < SOR_DIVERGES_BELOW
            ? active.solver.sorSweeps : null));
          return;
        }
        const own = active.solver.bodyCoefficients(s.fxBody, s.fyBody);
        series.push(s.t, cd, cl, own.map((c) => c[0]), own.map((c) => c[1]));
      }
      if (active.solver.steps >= divergenceAt + SETTLE_STEPS || active.solver.steps < divergenceAt) {
        divergenceAt = active.solver.steps;
        maxDiv = Math.max(maxDiv ?? 0, await active.solver.maxDivergence());
      }
      if (mine !== generation) continue;
      paint();
      if (settled && (frames += 1) % STATS_EVERY === 1) await collectStats();
    } catch (e) {
      halt(String(e instanceof Error ? e.message : e));
      return;
    }
    if (mine !== generation) continue;

    const now = performance.now();
    batch = Math.min(MAX_BATCH, Math.max(1,
      Math.round(0.5 * batch * (1 + FRAME_MS / Math.max(1, now - started)))));
    if (now - refreshed > REFRESH_MS || !running) {
      refresh();
      refreshed = now;
    }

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
    paint();
    await collectStats();
    if (mine !== generation) return;
    refresh();
    // headless tools wait for this
    window.wakelabReady = true;
    // a click during the build may have changed it
    running = wanted;
    status();
    if (running) void frame();
  } catch (e) {
    view.clear();
    previous?.solver.destroy();
    halt(String(e instanceof Error ? e.message : e));
  }
}

function toggle() {
  if (failure) return;
  wanted = !wanted;
  running = wanted && rig !== null;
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

toggleBtn.onclick = toggle;
pick('reset').onclick = () => void rebuild();

view.onMove = (target, x, y) => controls.moveItem(target.kind, target.index, x, y);

function showRecording() {
  const note = document.createElement('p');
  note.textContent = T.noGpu;
  const clip = document.createElement('video');
  clip.src = './wake.mp4';
  clip.poster = './wake.jpg';
  clip.muted = true;
  clip.loop = true;
  clip.autoplay = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  clip.playsInline = true;
  clip.controls = true;
  pick('stage').replaceChildren(clip);
  pick('stage').before(note);
  document.body.classList.add('still');
  window.wakelabReady = true;
}

// navigator.gpu exists even where the driver is blocked
if (navigator.gpu && await navigator.gpu.requestAdapter()) void rebuild();
else showRecording();
