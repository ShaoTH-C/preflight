import type { Body, BodyKind, CaseSpec, Disk } from '@contract';
import { DEFAULT_NUMERICS, SCHEMA_VERSION, momentumToTwoD } from '@contract';
import { parseDesignation } from '../geometry/shapes';
import type { AirfoilInput } from './airfoil-input';
import { createAirfoilInput } from './airfoil-input';

export type FieldName = 'vorticity' | 'speed' | 'pressure';
export type Shape = BodyKind;

const isSection = (s: Shape) => s === 'naca' || s === 'polygon';

// restat keeps the flow and restarts the averages
export type Change = 'rebuild' | 'restat' | 'redraw';

export interface Settings {
  re: number;
  shape: Shape;
  naca: string;
  points: number[][] | null;
  sectionName: string;
  angleDeg: number;
  cellsPerD: number;
  lx: number;
  ly: number;
  sorSweeps: number;
  tStats: number;
  field: FieldName;
  tail: boolean;
  tailGap: number;
  tailRise: number;
  tailChord: number;
  tailAngleDeg: number;
  disc: boolean;
  // momentum theory, the spec gets the 2D value
  discCtM: number;
  discSpan: number;
  discGap: number;
  discRise: number;
  discAngleDeg: number;
}

const DEFAULTS: Settings = {
  re: 100,
  shape: 'circle',
  naca: '0012',
  points: null,
  sectionName: '',
  angleDeg: 0,
  cellsPerD: 12,
  lx: 30,
  ly: 20,
  sorSweeps: 24,
  tStats: 40,
  field: 'vorticity',
  tail: false,
  tailGap: 4,
  tailRise: 0,
  tailChord: 0.4,
  tailAngleDeg: -2,
  disc: false,
  discCtM: 0.6,
  discSpan: 1,
  discGap: 3,
  discRise: 0,
  discAngleDeg: 0,
};

const DISC_THICKNESS = 0.1;

// momentum theory takes the root of 1 - ct
const CT_M_MAX = 0.95;

export const SOR_DIVERGES_BELOW = 8;

const UPSTREAM_FRACTION = 0.3;

export function buildSpec(s: Settings): CaseSpec {
  const nx = Math.round(s.lx * s.cellsPerD);
  const ny = Math.round(s.ly * s.cellsPerD);
  const x = Math.round(s.lx * UPSTREAM_FRACTION);
  const y = s.ly / 2;
  const extra: Body[] | null = s.tail ? [{
    kind: 'naca',
    x: x + s.tailGap,
    y: y + s.tailRise,
    d: s.tailChord,
    angle_deg: s.tailAngleDeg,
    naca: '0012',
    points: null,
    ref: null,
    aspect: 1,
  }] : null;
  const disks: Disk[] | null = s.disc ? [{
    x: x + s.discGap,
    y: y + s.discRise,
    span: s.discSpan,
    angle_deg: s.discAngleDeg,
    ct: momentumToTwoD(s.discCtM),
    thickness: DISC_THICKNESS,
  }] : null;
  return {
    name: `${s.shape === 'polygon' ? s.sectionName || 'section' : s.shape}`
      + `${s.tail ? '-tail' : ''}${s.disc ? '-disc' : ''}-re${s.re}`,
    kind: 'external',
    view: 'side',
    domain: { lx: s.lx, ly: s.ly, nx, ny },
    flow: { re: s.re, u_inf: 1, inlet: 'uniform', walls: 'slip' },
    time: { t_end: 1e6, t_stats_start: s.tStats, dt: null, cfl_target: 0.5 },
    extra,
    disks,
    body: {
      kind: s.shape,
      x,
      y,
      d: 1,
      angle_deg: s.shape === 'circle' ? 0 : s.angleDeg,
      naca: s.shape === 'naca' ? s.naca : null,
      points: s.shape === 'polygon' ? s.points : null,
      // polygon would default to its projected height
      ref: s.shape === 'polygon' ? 'chord' : null,
      aspect: 1,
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
  const code = naca && parseDesignation(naca) ? naca : DEFAULTS.naca;
  return {
    re: reValue(reSlider(num('re', DEFAULTS.re, RE_MIN, RE_MAX))),
    shape: shape === 'square' || shape === 'naca' ? shape : DEFAULTS.shape,
    naca: code,
    points: null,
    sectionName: shape === 'naca' ? `NACA ${code}` : '',
    angleDeg: num('angle', DEFAULTS.angleDeg, -45, 45),
    cellsPerD: Math.round(num('cells', DEFAULTS.cellsPerD, 4, 32) / 2) * 2,
    lx: Math.round(num('lx', DEFAULTS.lx, 8, 60) / 2) * 2,
    ly: Math.round(num('ly', DEFAULTS.ly, 4, 40) / 2) * 2,
    sorSweeps: Math.round(num('sor', DEFAULTS.sorSweeps, 4, 128) / 4) * 4,
    tStats: num('tstats', DEFAULTS.tStats, 0, 200),
    field: field === 'speed' || field === 'pressure' ? field : DEFAULTS.field,
    tail: q.get('tail') === '1',
    tailGap: num('tgap', DEFAULTS.tailGap, 1, 12),
    tailRise: num('trise', DEFAULTS.tailRise, -4, 4),
    tailChord: num('tchord', DEFAULTS.tailChord, 0.1, 1),
    tailAngleDeg: num('tangle', DEFAULTS.tailAngleDeg, -20, 20),
    disc: q.get('disc') === '1',
    discCtM: num('dct', DEFAULTS.discCtM, 0, CT_M_MAX),
    discSpan: num('dspan', DEFAULTS.discSpan, 0.2, 3),
    discGap: num('dgap', DEFAULTS.discGap, -6, 12),
    discRise: num('drise', DEFAULTS.discRise, -4, 4),
    discAngleDeg: num('dangle', DEFAULTS.discAngleDeg, -90, 90),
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
  const root = el('div', 'ctl');
  const note = el('p', 'hint');
  note.hidden = true;
  root.append(el('span', 'val'), el('label', undefined, label), control, note);
  host.append(root);
  return { root, readout: root.querySelector('.val')!, note };
}

function group(host: HTMLElement, title: string): HTMLDivElement {
  const g = el('div');
  g.append(el('h3', undefined, title));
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
  private shapeSelect!: HTMLSelectElement;
  private section!: AirfoilInput;
  private tailRows: Row[] = [];
  private discRows: Row[] = [];
  private ctRow: Row;
  private spanRow: Row;
  private sweepRow: Row;
  private derived: HTMLDivElement;
  private readouts = new Map<keyof Settings, HTMLSpanElement>();

  constructor(host: HTMLElement) {
    this.settings = fromQuery();
    const s = this.settings;

    const run = group(host, 'Run');
    const buttons = el('div', 'buttons');
    this.toggleBtn = el('button', undefined, 'Start');
    const resetBtn = el('button', undefined, 'Reset');
    buttons.append(this.toggleBtn, resetBtn);
    run.append(buttons);
    this.toggleBtn.onclick = () => this.onCommand('toggle');
    resetBtn.onclick = () => this.onCommand('reset');

    const flow = group(host, 'Flow');
    const re = slider(reSlider(RE_MIN), reSlider(RE_MAX), 1, reSlider(s.re));
    const reRow = row(flow, 'Reynolds number', re);
    this.readouts.set('re', reRow.readout);
    re.oninput = () => {
      s.re = reValue(Number(re.value));
      this.paint();
    };
    re.onchange = () => this.commit('rebuild');

    const body = group(host, 'Body');
    const shape = el('select');
    for (const [value, label] of [
      ['circle', 'circular cylinder'], ['square', 'square cylinder'],
      ['section', 'section (from the box below)'],
    ] as const) {
      const opt = el('option', undefined, label);
      opt.value = value;
      shape.append(opt);
    }
    this.shapeSelect = shape;
    row(body, 'shape', shape);
    shape.onchange = () => {
      if (shape.value === 'section') {
        if (!isSection(s.shape)) s.shape = s.points ? 'polygon' : 'naca';
        if (s.shape === 'naca') this.section.show(s.naca);
      } else {
        s.shape = shape.value as Shape;
      }
      this.commit('rebuild');
    };

    this.section = createAirfoilInput((pick) => {
      if (pick.kind === 'naca') {
        s.shape = 'naca';
        s.naca = pick.code;
        s.points = null;
        s.sectionName = `NACA ${pick.code}`;
      } else {
        s.shape = 'polygon';
        s.points = pick.points;
        s.sectionName = pick.name;
      }
      this.commit('rebuild');
    });
    body.append(this.section.root);
    if (s.shape === 'naca') this.section.show(s.naca);

    const angle = slider(-45, 45, 1, s.angleDeg);
    this.angleRow = row(body, 'angle of attack', angle);
    this.readouts.set('angleDeg', this.angleRow.readout);
    angle.oninput = () => {
      s.angleDeg = Number(angle.value);
      this.paint();
    };
    angle.onchange = () => this.commit('rebuild');

    const tail = group(host, 'Second body');
    const on = el('input');
    on.type = 'checkbox';
    on.id = 'tail-on';
    on.checked = s.tail;
    const onLabel = el('label', undefined, ' a body behind the first');
    onLabel.htmlFor = on.id;
    const onRow = el('div', 'ctl');
    onRow.append(on, onLabel);
    tail.append(onRow);
    on.onchange = () => {
      s.tail = on.checked;
      this.commit('rebuild');
    };

    const tailKnobs: [keyof Settings, string, HTMLInputElement, (v: number) => void][] = [
      ['tailGap', 'gap behind', slider(1, 12, 0.5, s.tailGap), (v) => { s.tailGap = v; }],
      ['tailRise', 'rise above', slider(-4, 4, 0.25, s.tailRise), (v) => { s.tailRise = v; }],
      ['tailChord', 'chord', slider(0.1, 1, 0.05, s.tailChord), (v) => { s.tailChord = v; }],
      ['tailAngleDeg', 'incidence', slider(-20, 20, 1, s.tailAngleDeg), (v) => {
        s.tailAngleDeg = v;
      }],
    ];
    this.tailRows = tailKnobs.map(([key, label, input, set]) => {
      const r = row(tail, label, input);
      this.readouts.set(key, r.readout);
      input.oninput = () => {
        set(Number(input.value));
        this.paint();
      };
      input.onchange = () => this.commit('rebuild');
      return r;
    });

    const disc = group(host, 'Propeller');
    const discOn = el('input');
    discOn.type = 'checkbox';
    discOn.id = 'disc-on';
    discOn.checked = s.disc;
    const discLabel = el('label', undefined, ' an actuator disc in the flow');
    discLabel.htmlFor = discOn.id;
    const discOnRow = el('div', 'ctl');
    discOnRow.append(discOn, discLabel);
    disc.append(discOnRow);
    discOn.onchange = () => {
      s.disc = discOn.checked;
      this.commit('rebuild');
    };

    const ct = slider(0, CT_M_MAX, 0.05, s.discCtM);
    this.ctRow = row(disc, 'thrust, as a momentum-theory ct', ct);
    this.readouts.set('discCtM', this.ctRow.readout);
    ct.oninput = () => {
      s.discCtM = Number(ct.value);
      this.paint();
    };
    ct.onchange = () => this.commit('rebuild');

    const discKnobs: [keyof Settings, string, HTMLInputElement, (v: number) => void][] = [
      ['discSpan', 'span', slider(0.2, 3, 0.1, s.discSpan), (v) => { s.discSpan = v; }],
      ['discGap', 'behind the body', slider(-6, 12, 0.5, s.discGap), (v) => { s.discGap = v; }],
      ['discRise', 'rise above', slider(-4, 4, 0.25, s.discRise), (v) => { s.discRise = v; }],
      ['discAngleDeg', 'thrust direction', slider(-90, 90, 5, s.discAngleDeg), (v) => {
        s.discAngleDeg = v;
      }],
    ];
    this.discRows = discKnobs.map(([key, label, input, set]) => {
      const r = row(disc, label, input);
      this.readouts.set(key, r.readout);
      input.oninput = () => {
        set(Number(input.value));
        this.paint();
      };
      input.onchange = () => this.commit('rebuild');
      return r;
    });
    this.spanRow = this.discRows[0];

    const grid = group(host, 'Grid');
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
    this.sweepRow = row(grid, 'pressure sweeps', sor);
    this.readouts.set('sorSweeps', this.sweepRow.readout);
    sor.oninput = () => {
      s.sorSweeps = Number(sor.value);
      this.paint();
    };
    sor.onchange = () => this.commit('restat');

    const stats = group(host, 'Output');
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
  }

  setDerived(lines: string[]) {
    this.derived.textContent = lines.join('\n');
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
    set('tailGap', `${s.tailGap} c`);
    set('tailRise', `${s.tailRise} c`);
    set('tailChord', `${s.tailChord} c`);
    set('tailAngleDeg', `${s.tailAngleDeg}°`);
    const ct2d = momentumToTwoD(s.discCtM);
    set('discCtM', `ct_m ${s.discCtM.toFixed(2)} → 2D ct ${ct2d.toFixed(3)}`);
    this.ctRow.note.hidden = false;
    this.ctRow.note.textContent = 'a plane disc induces less than momentum theory does at'
      + ' the same ct, so what is asked for here is converted rather than run as it stands.'
      + ` Thrust ${(0.5 * ct2d * s.discSpan).toFixed(4)} per unit density at u∞ = 1, exact`
      + ' through the step; the wake it makes is compared against nothing';
    const spanCells = s.discSpan * s.cellsPerD;
    set('discSpan', `${s.discSpan} d = ${spanCells.toFixed(0)} cells`);
    set('discGap', `${s.discGap} d`);
    set('discRise', `${s.discRise} d`);
    set('discAngleDeg', `${s.discAngleDeg}°`);
    this.spanRow.note.hidden = false;
    this.spanRow.note.textContent = 'the span in cells is what disc_resolution reads; it and'
      + ' cells per diameter move it together';
    for (const r of this.tailRows) r.root.hidden = !s.tail;
    this.ctRow.root.hidden = !s.disc;
    for (const r of this.discRows) r.root.hidden = !s.disc;
    const starved = s.sorSweeps < SOR_DIVERGES_BELOW;
    this.sweepRow.note.hidden = false;
    this.sweepRow.note.classList.toggle('bad', starved);
    this.sweepRow.note.textContent = starved
      ? `below ${SOR_DIVERGES_BELOW} this diverges — measured, not a safety margin`
      : 'the picture barely changes as this drops; the residual behind it does';
    this.angleRow.root.classList.toggle('off', s.shape === 'circle');
    this.angleRow.root.querySelector('input')!.disabled = s.shape === 'circle';
    this.shapeSelect.value = isSection(s.shape) ? 'section' : s.shape;
    this.section.root.classList.toggle('off', !isSection(s.shape));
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
    if (s.tail) {
      q.set('tail', '1');
      q.set('tgap', String(s.tailGap));
      q.set('trise', String(s.tailRise));
      q.set('tchord', String(s.tailChord));
      q.set('tangle', String(s.tailAngleDeg));
    }
    if (s.disc) {
      q.set('disc', '1');
      q.set('dct', String(s.discCtM));
      q.set('dspan', String(s.discSpan));
      q.set('dgap', String(s.discGap));
      q.set('drise', String(s.discRise));
      q.set('dangle', String(s.discAngleDeg));
    }
    history.replaceState(null, '', `${location.pathname}?${q}`);
  }
}
