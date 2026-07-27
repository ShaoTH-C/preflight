import type { BodyKind, CaseSpec } from '@contract';
import { DEFAULT_NUMERICS, SCHEMA_VERSION } from '@contract';

export type FieldName = 'vorticity' | 'speed' | 'pressure';
export type Shape = Extract<BodyKind, 'circle' | 'square' | 'naca'>;

// restat keeps the flow and restarts the averages
export type Change = 'rebuild' | 'restat' | 'redraw';

export interface Settings {
  re: number;
  shape: Shape;
  naca: string;
  angleDeg: number;
  cellsPerD: number;
  lx: number;
  ly: number;
  sorSweeps: number;
  tStats: number;
  field: FieldName;
}

const DEFAULTS: Settings = {
  re: 100,
  shape: 'circle',
  naca: '0012',
  angleDeg: 0,
  cellsPerD: 12,
  lx: 30,
  ly: 20,
  sorSweeps: 24,
  tStats: 40,
  field: 'vorticity',
};

export const SOR_DIVERGES_BELOW = 8;

const UPSTREAM_FRACTION = 0.3;

export function buildSpec(s: Settings): CaseSpec {
  const nx = Math.round(s.lx * s.cellsPerD);
  const ny = Math.round(s.ly * s.cellsPerD);
  return {
    name: `${s.shape}-re${s.re}`,
    kind: 'external',
    domain: { lx: s.lx, ly: s.ly, nx, ny },
    flow: { re: s.re, u_inf: 1, inlet: 'uniform', walls: 'slip' },
    time: { t_end: 1e6, t_stats_start: s.tStats, dt: null, cfl_target: 0.5 },
    body: {
      kind: s.shape,
      x: Math.round(s.lx * UPSTREAM_FRACTION),
      y: s.ly / 2,
      d: 1,
      angle_deg: s.shape === 'circle' ? 0 : -s.angleDeg,
      naca: s.shape === 'naca' ? s.naca : null,
      points: null,
    },
    numerics: DEFAULT_NUMERICS,
    version: SCHEMA_VERSION,
  };
}

function clamp(v: number, lo: number, hi: number) {
  return Math.min(hi, Math.max(lo, v));
}

function niceRe(x: number): number {
  if (x < 100) return Math.round(x / 5) * 5;
  if (x < 500) return Math.round(x / 10) * 10;
  return Math.round(x / 50) * 50;
}

const RE_MIN = 10;
const RE_MAX = 3000;
const reSlider = (re: number) => Math.round(Math.log10(re) * 200);
const reValue = (v: number) => clamp(niceRe(10 ** (v / 200)), RE_MIN, RE_MAX);

function fromQuery(): Settings {
  const q = new URLSearchParams(location.search);
  const num = (key: string, fallback: number, lo: number, hi: number) => {
    const raw = Number(q.get(key));
    return q.has(key) && Number.isFinite(raw) ? clamp(raw, lo, hi) : fallback;
  };
  const shape = q.get('shape');
  const field = q.get('field');
  const naca = q.get('naca');
  return {
    re: reValue(reSlider(num('re', DEFAULTS.re, RE_MIN, RE_MAX))),
    shape: shape === 'square' || shape === 'naca' ? shape : DEFAULTS.shape,
    naca: naca && /^\d{4}$/.test(naca) ? naca : DEFAULTS.naca,
    angleDeg: num('angle', DEFAULTS.angleDeg, -45, 45),
    cellsPerD: Math.round(num('cells', DEFAULTS.cellsPerD, 4, 32) / 2) * 2,
    lx: Math.round(num('lx', DEFAULTS.lx, 8, 60) / 2) * 2,
    ly: Math.round(num('ly', DEFAULTS.ly, 4, 40) / 2) * 2,
    sorSweeps: Math.round(num('sor', DEFAULTS.sorSweeps, 4, 128) / 4) * 4,
    tStats: num('tstats', DEFAULTS.tStats, 0, 200),
    field: field === 'speed' || field === 'pressure' ? field : DEFAULTS.field,
  };
}

export function autostart(): boolean {
  return new URLSearchParams(location.search).get('run') === '1';
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, cls?: string, text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

interface Row {
  root: HTMLDivElement;
  readout: HTMLSpanElement;
  note: HTMLParagraphElement;
}

function row(host: HTMLElement, label: string, control: HTMLElement): Row {
  const root = el('div', 'field');
  const head = el('div', 'field-head');
  const tag = el('label', undefined, label);
  const readout = el('span', 'readout');
  head.append(tag, readout);
  const note = el('p', 'field-note');
  note.hidden = true;
  root.append(head, control, note);
  host.append(root);
  return { root, readout, note };
}

function group(host: HTMLElement, title: string): HTMLDivElement {
  const g = el('div', 'group');
  g.append(el('h2', undefined, title));
  host.append(g);
  return g;
}

function slider(min: number, max: number, step: number, value: number) {
  const s = el('input');
  s.type = 'range';
  s.min = String(min);
  s.max = String(max);
  s.step = String(step);
  s.value = String(value);
  return s;
}

export class Controls {
  readonly settings: Settings;
  onChange: (change: Change) => void = () => {};
  onCommand: (cmd: 'toggle' | 'reset') => void = () => {};

  private toggleBtn: HTMLButtonElement;
  private angleRow: Row;
  private nacaRow: Row;
  private sweepRow: Row;
  private derived: HTMLDivElement;
  private readouts = new Map<keyof Settings, HTMLSpanElement>();

  constructor(host: HTMLElement) {
    this.settings = fromQuery();
    const s = this.settings;

    const run = group(host, 'run');
    const buttons = el('div', 'buttons');
    this.toggleBtn = el('button', 'primary', 'Start');
    const resetBtn = el('button', undefined, 'Reset');
    buttons.append(this.toggleBtn, resetBtn);
    run.append(buttons);
    this.toggleBtn.onclick = () => this.onCommand('toggle');
    resetBtn.onclick = () => this.onCommand('reset');

    const flow = group(host, 'flow');
    const re = slider(reSlider(RE_MIN), reSlider(RE_MAX), 1, reSlider(s.re));
    const reRow = row(flow, 'Reynolds number', re);
    this.readouts.set('re', reRow.readout);
    re.oninput = () => {
      s.re = reValue(Number(re.value));
      this.paint();
    };
    re.onchange = () => this.commit('rebuild');

    const body = group(host, 'body');
    const shape = el('select');
    for (const [value, label] of [
      ['circle', 'circular cylinder'], ['square', 'square cylinder'], ['naca', 'NACA 4-digit'],
    ] as const) {
      const opt = el('option', undefined, label);
      opt.value = value;
      shape.append(opt);
    }
    shape.value = s.shape;
    row(body, 'shape', shape);
    shape.onchange = () => {
      s.shape = shape.value as Shape;
      this.commit('rebuild');
    };

    const naca = el('input');
    naca.type = 'text';
    naca.value = s.naca;
    naca.maxLength = 4;
    naca.spellcheck = false;
    this.nacaRow = row(body, 'NACA code', naca);
    naca.oninput = () => {
      const ok = /^\d{4}$/.test(naca.value);
      naca.classList.toggle('bad', !ok);
      if (!ok) return;
      s.naca = naca.value;
      this.commit('rebuild');
    };

    const angle = slider(-45, 45, 1, s.angleDeg);
    this.angleRow = row(body, 'angle of attack', angle);
    this.readouts.set('angleDeg', this.angleRow.readout);
    angle.oninput = () => {
      s.angleDeg = Number(angle.value);
      this.paint();
    };
    angle.onchange = () => this.commit('rebuild');

    const grid = group(host, 'discretisation');
    const cells = slider(4, 32, 2, s.cellsPerD);
    const cellsRow = row(grid, 'cells per diameter', cells);
    this.readouts.set('cellsPerD', cellsRow.readout);
    cells.oninput = () => {
      s.cellsPerD = Number(cells.value);
      this.paint();
    };
    cells.onchange = () => this.commit('rebuild');

    const lx = slider(8, 60, 2, s.lx);
    const lxRow = row(grid, 'domain length', lx);
    this.readouts.set('lx', lxRow.readout);
    lx.oninput = () => {
      s.lx = Number(lx.value);
      this.paint();
    };
    lx.onchange = () => this.commit('rebuild');

    const ly = slider(4, 40, 2, s.ly);
    const lyRow = row(grid, 'domain height', ly);
    this.readouts.set('ly', lyRow.readout);
    ly.oninput = () => {
      s.ly = Number(ly.value);
      this.paint();
    };
    ly.onchange = () => this.commit('rebuild');

    const sor = slider(4, 128, 4, s.sorSweeps);
    this.sweepRow = row(grid, 'pressure sweeps per step', sor);
    this.readouts.set('sorSweeps', this.sweepRow.readout);
    sor.oninput = () => {
      s.sorSweeps = Number(sor.value);
      this.paint();
    };
    sor.onchange = () => this.commit('restat');

    const stats = group(host, 'output');
    const tStats = slider(0, 200, 2, s.tStats);
    const tStatsRow = row(stats, 'discard transient until', tStats);
    this.readouts.set('tStats', tStatsRow.readout);
    tStats.oninput = () => {
      s.tStats = Number(tStats.value);
      this.paint();
    };
    tStats.onchange = () => this.commit('redraw');

    const field = el('select');
    for (const [value, label] of [
      ['vorticity', 'vorticity'], ['speed', 'speed |u|'], ['pressure', 'pressure'],
    ] as const) {
      const opt = el('option', undefined, label);
      opt.value = value;
      field.append(opt);
    }
    field.value = s.field;
    row(stats, 'field', field);
    field.onchange = () => {
      s.field = field.value as FieldName;
      this.commit('redraw');
    };

    this.derived = el('div', 'derived');
    host.append(this.derived);

    this.paint();
  }

  setRunning(running: boolean) {
    this.toggleBtn.textContent = running ? 'Pause' : 'Start';
    this.toggleBtn.classList.toggle('primary', !running);
  }

  setDerived(lines: string[]) {
    this.derived.textContent = lines.join('\n');
    this.derived.style.whiteSpace = 'pre';
  }

  private commit(change: Change) {
    this.paint();
    this.writeQuery();
    this.onChange(change);
  }

  private paint() {
    const s = this.settings;
    const set = (k: keyof Settings, text: string) => {
      const node = this.readouts.get(k);
      if (node) node.textContent = text;
    };
    set('re', String(s.re));
    set('angleDeg', `${s.angleDeg}°`);
    set('cellsPerD', `${s.cellsPerD}/d`);
    set('lx', `${s.lx} d → ${Math.round(s.lx * s.cellsPerD)} cells`);
    set('ly', `${s.ly} d → ${Math.round(s.ly * s.cellsPerD)} cells`);
    set('sorSweeps', `${s.sorSweeps} sweeps`);
    set('tStats', `t = ${s.tStats}`);
    const starved = s.sorSweeps < SOR_DIVERGES_BELOW;
    this.sweepRow.note.hidden = false;
    this.sweepRow.note.dataset.bad = starved ? '1' : '0';
    this.sweepRow.note.textContent = starved
      ? `below ${SOR_DIVERGES_BELOW} this diverges — measured, not a safety margin`
      : 'the picture barely changes as this drops; the residual behind it does';
    this.angleRow.root.classList.toggle('off', s.shape === 'circle');
    this.angleRow.root.querySelector('input')!.disabled = s.shape === 'circle';
    this.nacaRow.root.classList.toggle('off', s.shape !== 'naca');
    this.nacaRow.root.querySelector('input')!.disabled = s.shape !== 'naca';
  }

  private writeQuery() {
    const s = this.settings;
    const q = new URLSearchParams({
      re: String(s.re),
      shape: s.shape,
      angle: String(s.angleDeg),
      cells: String(s.cellsPerD),
      lx: String(s.lx),
      ly: String(s.ly),
      sor: String(s.sorSweeps),
      tstats: String(s.tStats),
      field: s.field,
    });
    if (s.shape === 'naca') q.set('naca', s.naca);
    history.replaceState(null, '', `${location.pathname}?${q}`);
  }
}
