// one link parameter per item
//   b<n> = kind_naca_d_x_y_angle_aspect, naca is "-" for the other kinds
//   k<n> = ctm_span_x_y_angle

import type { Body, BodyKind, CaseSpec, Disk } from '@contract';
import { DEFAULT_NUMERICS, SCHEMA_VERSION, cellSize, momentumToTwoD, nu } from '@contract';
import { parseDesignation } from '../geometry/shapes';
import { pickDt } from '../solver/gpu';
import type { AirfoilInput } from './airfoil-input';
import { createAirfoilInput } from './airfoil-input';
import { duration } from './pace';

export type FieldName = 'vorticity' | 'speed' | 'pressure';
export type Shape = BodyKind;
export type ViewName = CaseSpec['view'];

const isSection = (s: Shape) => s === 'naca' || s === 'polygon';

const KNOWN: Shape[] = ['circle', 'square', 'naca', 'polygon', 'ellipse', 'rect'];

// restat keeps the flow and restarts the averages
export type Change = 'rebuild' | 'restat' | 'redraw';

export interface BodyItem {
  kind: Shape;
  naca: string;
  points: number[][] | null;
  sectionName: string;
  // a pasted section does not fit in a link
  lostPoints: boolean;
  d: number;
  x: number;
  y: number;
  angleDeg: number;
  aspect: number;
}

export interface DiskItem {
  // momentum theory, the spec gets the 2D value
  ctM: number;
  span: number;
  x: number;
  y: number;
  angleDeg: number;
}

export interface Settings {
  re: number;
  cellsPerD: number;
  lx: number;
  ly: number;
  sorSweeps: number;
  tStats: number;
  field: FieldName;
  view: ViewName;
  bodies: BodyItem[];
  disks: DiskItem[];
}

const RANGE = {
  d: [0.1, 4, 0.05],
  angle: [-45, 45, 1],
  aspect: [0.05, 2, 0.05],
  span: [0.2, 3, 0.1],
  discAngle: [-90, 90, 5],
} as const;

const DEFAULT_LX = 30;
const DEFAULT_LY = 20;

const DISC_THICKNESS = 0.1;

// momentum theory takes the root of 1 - ct
const CT_M_MAX = 0.95;

// 4 sweeps blow up at t = 0.46 at Re=100 on 72x48
export const SOR_DIVERGES_BELOW = 8;

const UPSTREAM_FRACTION = 0.3;

const ADD_GAP = 4;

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

function defaultBody(lx: number, ly: number): BodyItem {
  return {
    kind: 'circle',
    naca: '0012',
    points: null,
    sectionName: '',
    lostPoints: false,
    d: 1,
    x: Math.round(lx * UPSTREAM_FRACTION),
    y: ly / 2,
    angleDeg: 0,
    aspect: 1,
  };
}

function addedBody(s: Settings): BodyItem {
  const last = s.bodies[s.bodies.length - 1];
  const base = last ?? defaultBody(s.lx, s.ly);
  return {
    ...defaultBody(s.lx, s.ly),
    kind: 'naca',
    d: 0.5,
    x: clamp(base.x + ADD_GAP, 0, s.lx),
    y: base.y,
    angleDeg: 0,
    sectionName: 'NACA 0012',
  };
}

function addedDisk(s: Settings): DiskItem {
  const last = s.disks[s.disks.length - 1];
  const base = s.bodies[0] ?? defaultBody(s.lx, s.ly);
  return {
    ctM: 0.6,
    span: 1,
    x: clamp((last ? last.x : base.x + 3) + (last ? ADD_GAP : 0), 0, s.lx),
    y: last ? clamp(last.y - 1.5, 0, s.ly) : base.y,
    angleDeg: 0,
  };
}

function kindLabel(b: BodyItem): string {
  if (b.kind === 'polygon') return b.sectionName || 'section';
  if (b.kind === 'naca') return `naca${b.naca}`;
  return b.kind;
}

function toBody(b: BodyItem): Body {
  return {
    kind: b.kind,
    x: b.x,
    y: b.y,
    d: b.d,
    angle_deg: b.kind === 'circle' ? 0 : b.angleDeg,
    naca: b.kind === 'naca' ? b.naca : null,
    points: b.kind === 'polygon' ? b.points : null,
    // polygon would default to its projected height
    ref: b.kind === 'polygon' ? 'chord' : null,
    aspect: b.aspect,
  };
}

function toDisk(k: DiskItem): Disk {
  return {
    x: k.x,
    y: k.y,
    span: k.span,
    angle_deg: k.angleDeg,
    ct: momentumToTwoD(k.ctM),
    thickness: DISC_THICKNESS,
  };
}

export function buildSpec(s: Settings): CaseSpec {
  const nx = Math.round(s.lx * s.cellsPerD);
  const ny = Math.round(s.ly * s.cellsPerD);
  const list = s.bodies.map(toBody);
  const name = [
    s.bodies.map(kindLabel).join('+'),
    s.disks.length === 1 ? 'disc' : s.disks.length > 1 ? `${s.disks.length}disc` : '',
    s.view === 'top' ? 'top' : '',
    `re${s.re}`,
  ].filter(Boolean).join('-');
  return {
    name,
    kind: 'external',
    view: s.view,
    domain: { lx: s.lx, ly: s.ly, nx, ny },
    flow: { re: s.re, u_inf: 1, inlet: 'uniform', walls: 'slip' },
    time: { t_end: 1e6, t_stats_start: s.tStats, dt: null, cfl_target: 0.5 },
    body: list[0] ?? null,
    extra: list.length > 1 ? list.slice(1) : null,
    disks: s.disks.length > 0 ? s.disks.map(toDisk) : null,
    numerics: DEFAULT_NUMERICS,
    version: SCHEMA_VERSION,
  };
}

function readBody(raw: string, lx: number, ly: number): BodyItem | null {
  const f = raw.split('_');
  if (f.length !== 7) return null;
  const n = (i: number, lo: number, hi: number, fallback: number) => {
    const v = Number(f[i]);
    return Number.isFinite(v) ? clamp(v, lo, hi) : fallback;
  };
  const out = defaultBody(lx, ly);
  const kind = f[0] as Shape;
  out.lostPoints = kind === 'polygon';
  out.kind = !KNOWN.includes(kind) || kind === 'polygon' ? 'circle' : kind;
  const code = parseDesignation(f[1]) ? f[1] : out.naca;
  out.naca = code;
  if (out.kind === 'naca') out.sectionName = `NACA ${code}`;
  out.d = n(2, RANGE.d[0], RANGE.d[1], out.d);
  out.x = n(3, 0, lx, out.x);
  out.y = n(4, 0, ly, out.y);
  out.angleDeg = n(5, RANGE.angle[0], RANGE.angle[1], out.angleDeg);
  out.aspect = n(6, RANGE.aspect[0], RANGE.aspect[1], out.aspect);
  return out;
}

function readDisk(raw: string, lx: number, ly: number): DiskItem | null {
  const f = raw.split('_');
  if (f.length !== 5) return null;
  const n = (i: number, lo: number, hi: number, fallback: number) => {
    const v = Number(f[i]);
    return Number.isFinite(v) ? clamp(v, lo, hi) : fallback;
  };
  return {
    ctM: n(0, 0, CT_M_MAX, 0.6),
    span: n(1, RANGE.span[0], RANGE.span[1], 1),
    x: n(2, 0, lx, Math.round(lx * UPSTREAM_FRACTION) + 3),
    y: n(3, 0, ly, ly / 2),
    angleDeg: n(4, RANGE.discAngle[0], RANGE.discAngle[1], 0),
  };
}

function writeBody(b: BodyItem): string {
  return [b.kind, b.kind === 'naca' ? b.naca : '-', b.d, b.x, b.y, b.angleDeg, b.aspect]
    .join('_');
}

function writeDisk(k: DiskItem): string {
  return [k.ctM, k.span, k.x, k.y, k.angleDeg].join('_');
}

function fromQuery(): Settings {
  const q = new URLSearchParams(location.search);
  const num = (key: string, fallback: number, lo: number, hi: number) => {
    const raw = Number(q.get(key));
    return q.has(key) && Number.isFinite(raw) ? clamp(raw, lo, hi) : fallback;
  };
  const lx = Math.round(num('lx', DEFAULT_LX, 8, 60) / 2) * 2;
  const ly = Math.round(num('ly', DEFAULT_LY, 4, 40) / 2) * 2;
  const view = q.get('view');
  const field = q.get('field');

  const s: Settings = {
    re: reValue(reSlider(num('re', 100, RE_MIN, RE_MAX))),
    cellsPerD: Math.round(num('cells', 12, 4, 32) / 2) * 2,
    lx,
    ly,
    // 24 leaves max|div| at 9.13e-3 on 360x240, 32 at 5.99e-3
    sorSweeps: Math.round(num('sor', 32, 4, 128) / 4) * 4,
    tStats: num('tstats', 40, 0, 200),
    field: field === 'speed' || field === 'pressure' ? field : 'vorticity',
    view: view === 'top' ? 'top' : 'side',
    bodies: [],
    disks: [],
  };

  for (let i = 1; q.has(`b${i}`); i++) {
    const b = readBody(q.get(`b${i}`)!, lx, ly);
    if (b) s.bodies.push(b);
  }
  for (let i = 1; q.has(`k${i}`); i++) {
    const k = readDisk(q.get(`k${i}`)!, lx, ly);
    if (k) s.disks.push(k);
  }
  // a disc-only link has no b1
  if (q.has('b1') || q.has('k1')) return s;

  // links from before the lists
  const shape = q.get('shape');
  const naca = q.get('naca');
  const code = naca && parseDesignation(naca) ? naca : '0012';
  const primary = defaultBody(lx, ly);
  primary.kind = shape === 'square' || shape === 'naca' ? shape : 'circle';
  primary.naca = code;
  primary.sectionName = primary.kind === 'naca' ? `NACA ${code}` : '';
  primary.angleDeg = num('angle', 0, RANGE.angle[0], RANGE.angle[1]);
  s.bodies.push(primary);
  if (q.get('tail') === '1') {
    s.bodies.push({
      ...defaultBody(lx, ly),
      kind: 'naca',
      sectionName: 'NACA 0012',
      d: num('tchord', 0.4, RANGE.d[0], 1),
      x: clamp(primary.x + num('tgap', 4, 1, 12), 0, lx),
      y: clamp(primary.y + num('trise', 0, -4, 4), 0, ly),
      angleDeg: num('tangle', -2, -20, 20),
    });
  }
  if (q.get('disc') === '1') {
    s.disks.push({
      ctM: num('dct', 0.6, 0, CT_M_MAX),
      span: num('dspan', 1, RANGE.span[0], RANGE.span[1]),
      x: clamp(primary.x + num('dgap', 3, -6, 12), 0, lx),
      y: clamp(primary.y + num('drise', 0, -4, 4), 0, ly),
      angleDeg: num('dangle', 0, RANGE.discAngle[0], RANGE.discAngle[1]),
    });
  }
  return s;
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

let controlId = 0;

function row(host: HTMLElement, label: string, control: HTMLElement): Row {
  const root = el('div', 'ctl');
  const note = el('p', 'hint');
  note.hidden = true;
  // otherwise a screen reader finds no name
  if (!control.id) control.id = `ctl-${(controlId += 1)}`;
  const tag = el('label', undefined, label);
  tag.htmlFor = control.id;
  root.append(el('span', 'val'), tag, control, note);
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

function select(options: [string, string][], value: string) {
  const s = el('select');
  for (const [v, label] of options) {
    const opt = el('option', undefined, label);
    opt.value = v;
    s.append(opt);
  }
  s.value = value;
  return s;
}

interface Knob {
  row: Row;
  refresh: () => void;
}

function knob(spec: {
  host: HTMLElement;
  label: string;
  range: readonly [number, number, number];
  bounds?: () => [number, number];
  get: () => number;
  set: (v: number) => void;
  text: () => string;
  onLive: () => void;
  onSettled: () => void;
}): Knob {
  const [lo, hi, step] = spec.range;
  const input = slider(lo, hi, step, spec.get());
  const r = row(spec.host, spec.label, input);
  input.oninput = () => {
    spec.set(Number(input.value));
    spec.onLive();
  };
  input.onchange = () => spec.onSettled();
  return {
    row: r,
    refresh() {
      if (spec.bounds) {
        const [a, b] = spec.bounds();
        input.min = String(a);
        input.max = String(b);
      }
      r.readout.textContent = spec.text();
      // writing back would fight the drag
      const v = spec.get();
      if (Number(input.value) !== v) input.value = String(v);
    },
  };
}

interface ItemUi {
  root: HTMLDivElement;
  refresh: () => void;
  dispose: () => void;
}

const fixed = (v: number, places = 2) => Number(v.toFixed(places));

export class Controls {
  readonly settings: Settings;
  onChange: (change: Change) => void = () => {};
  onCommand: (cmd: 'toggle' | 'reset') => void = () => {};

  private toggleBtn: HTMLButtonElement;
  private derived: HTMLDivElement;
  private bodyHost: HTMLDivElement;
  private diskHost: HTMLDivElement;
  private bodyUis: ItemUi[] = [];
  private diskUis: ItemUi[] = [];
  private painters: (() => void)[] = [];
  private viewNote: HTMLParagraphElement;
  private noBodies: HTMLParagraphElement;
  private sweepRow: Row;
  private costNote: HTMLParagraphElement;
  private rate = 0;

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
    this.painters.push(() => { reRow.readout.textContent = String(s.re); });
    re.oninput = () => {
      s.re = reValue(Number(re.value));
      this.paint();
    };
    re.onchange = () => this.commit('rebuild');

    const view = select([
      ['side', 'side (vertical slice)'], ['top', 'top (horizontal slice)'],
    ], s.view);
    row(flow, 'slice plane', view);
    view.onchange = () => {
      s.view = view.value as ViewName;
      this.rebuildLists();
      this.commit('rebuild');
    };
    this.viewNote = el('p', 'hint');
    flow.append(this.viewNote);

    const bodyGroup = group(host, 'Bodies');
    this.bodyHost = el('div');
    this.noBodies = el('p', 'hint',
      'no body: the discs act on open flow. There is no surface, so nothing here'
      + ' has a drag, and the checks that measure one do not appear.');
    bodyGroup.append(this.noBodies);
    const addBody = el('button', 'add', 'add body');
    addBody.onclick = () => {
      s.bodies.push(addedBody(s));
      this.rebuildLists();
      this.commit('rebuild');
    };
    bodyGroup.append(this.bodyHost, addBody);

    const diskGroup = group(host, 'Propellers');
    this.diskHost = el('div');
    const addDisk = el('button', 'add', 'add disc');
    addDisk.onclick = () => {
      s.disks.push(addedDisk(s));
      this.rebuildLists();
      this.commit('rebuild');
    };
    diskGroup.append(this.diskHost, addDisk);

    const grid = group(host, 'Grid');
    this.simple(grid, 'cells per diameter', [4, 32, 2],
      () => s.cellsPerD, (v) => { s.cellsPerD = v; }, () => `${s.cellsPerD}/d`, 'rebuild');
    this.simple(grid, 'domain length', [8, 60, 2],
      () => s.lx, (v) => { s.lx = v; },
      () => `${s.lx} d → ${Math.round(s.lx * s.cellsPerD)} cells`, 'rebuild');
    this.simple(grid, 'domain height', [4, 40, 2],
      () => s.ly, (v) => { s.ly = v; },
      () => `${s.ly} d → ${Math.round(s.ly * s.cellsPerD)} cells`, 'rebuild');

    this.costNote = el('p', 'hint');
    grid.append(this.costNote);

    const sor = this.simple(grid, 'pressure sweeps', [4, 128, 4],
      () => s.sorSweeps, (v) => { s.sorSweeps = v; }, () => `${s.sorSweeps} sweeps`, 'restat');
    this.sweepRow = sor.row;

    const stats = group(host, 'Output');
    this.simple(stats, 'discard transient until', [0, 200, 2],
      () => s.tStats, (v) => { s.tStats = v; }, () => `t = ${s.tStats}`, 'redraw');

    const field = select([
      ['vorticity', 'vorticity'], ['speed', 'speed |u|'], ['pressure', 'pressure'],
    ], s.field);
    row(stats, 'field', field);
    field.onchange = () => {
      s.field = field.value as FieldName;
      this.commit('redraw');
    };

    this.derived = el('div', 'derived');
    host.append(this.derived);

    this.rebuildLists();
    this.paint();
  }

  private simple(
    host: HTMLElement, label: string, range: readonly [number, number, number],
    get: () => number, set: (v: number) => void, text: () => string, change: Change,
  ): Knob {
    const k = knob({
      host,
      label,
      range,
      get,
      set,
      text,
      onLive: () => this.paint(),
      onSettled: () => this.commit(change),
    });
    this.painters.push(k.refresh);
    return k;
  }

  setRunning(running: boolean) {
    this.toggleBtn.textContent = running ? 'Pause' : 'Start';
  }

  moveItem(kind: 'body' | 'disk', index: number, x: number, y: number) {
    const item = kind === 'body' ? this.settings.bodies[index] : this.settings.disks[index];
    if (!item) return;
    item.x = x;
    item.y = y;
    this.commit('rebuild');
  }

  setDerived(lines: string[]) {
    this.derived.textContent = lines.join('\n');
  }

  setRate(stepsPerSecond: number) {
    this.rate = stepsPerSecond;
    this.paintCost();
  }

  // the steps are exact, the seconds assume the current rate
  private paintCost() {
    const s = this.settings;
    this.costNote.hidden = s.bodies.length === 0 && s.disks.length === 0;
    if (this.costNote.hidden) return;
    const spec = buildSpec(s);
    const cells = spec.domain.nx * spec.domain.ny;
    const parts = [`${cells.toLocaleString('en-US')} cells`];
    if (s.tStats <= 0) {
      parts.push('averaging from the first step');
    } else {
      const steps = Math.ceil(s.tStats / pickDt(spec, cellSize(spec), nu(spec)));
      parts.push(`${steps.toLocaleString('en-US')} steps to t = ${s.tStats}`);
      if (this.rate > 0) {
        parts.push(`about ${duration(steps / this.rate)} at the current rate`);
      }
    }
    this.costNote.textContent = parts.join(', ');
  }

  private commit(change: Change) {
    this.paint();
    this.writeQuery();
    this.onChange(change);
  }

  private rebuildLists() {
    const s = this.settings;
    for (const u of [...this.bodyUis, ...this.diskUis]) u.dispose();
    this.bodyUis = s.bodies.map((_, i) => this.bodyUi(i));
    this.bodyHost.replaceChildren(...this.bodyUis.map((u) => u.root));
    this.diskUis = s.disks.map((_, i) => this.diskUi(i));
    this.diskHost.replaceChildren(...this.diskUis.map((u) => u.root));
  }

  private head(title: string, onRemove: (() => void) | null): HTMLElement {
    const h = el('h4', undefined, title);
    if (onRemove) {
      const b = el('button', undefined, 'remove');
      b.setAttribute('aria-label', `remove ${title}`);
      b.onclick = onRemove;
      h.append(b);
    }
    return h;
  }

  private bodyUi(index: number): ItemUi {
    const s = this.settings;
    const b = () => s.bodies[index];
    const root = el('div', 'item');
    const primary = index === 0;
    // lRef needs a body or a disc
    const removable = s.bodies.length > 1 || s.disks.length > 0;
    root.append(this.head(
      primary ? 'body 1 (primary)' : `body ${index + 1}`,
      removable ? () => {
        s.bodies.splice(index, 1);
        this.rebuildLists();
        this.commit('rebuild');
      } : null,
    ));

    const kinds: [string, string][] = [
      ['circle', 'circular cylinder'], ['square', 'square cylinder'],
      ['section', 'section (from the box below)'],
      ['ellipse', 'ellipse'], ['rect', 'rectangle'],
    ];
    const kind = select(kinds, isSection(b().kind) ? 'section' : b().kind);
    row(root, 'shape', kind);
    kind.onchange = () => {
      const item = b();
      if (kind.value === 'section') {
        if (!isSection(item.kind)) item.kind = item.points ? 'polygon' : 'naca';
        if (item.kind === 'naca') section.show(item.naca);
      } else {
        item.kind = kind.value as Shape;
      }
      this.commit('rebuild');
    };

    const section: AirfoilInput = createAirfoilInput((pick) => {
      const item = b();
      item.lostPoints = false;
      if (pick.kind === 'naca') {
        item.kind = 'naca';
        item.naca = pick.code;
        item.points = null;
        item.sectionName = `NACA ${pick.code}`;
      } else {
        item.kind = 'polygon';
        item.points = pick.points;
        item.sectionName = pick.name;
      }
      this.commit('rebuild');
    }, primary);
    root.append(section.root);
    if (b().kind === 'naca') section.show(b().naca);

    const lost = el('p', 'hint bad',
      'the pasted section did not fit in the link, so this is a cylinder until it '
      + 'is pasted again');
    root.append(lost);

    const knobs = [
      knob({
        host: root,
        label: 'chord',
        range: RANGE.d,
        get: () => b().d,
        set: (v) => { b().d = v; },
        text: () => `${fixed(b().d)} d`,
        onLive: () => this.paint(),
        onSettled: () => this.commit('rebuild'),
      }),
      knob({
        host: root,
        label: 'x',
        range: [0, DEFAULT_LX, 0.25],
        bounds: () => [0, s.lx],
        get: () => b().x,
        set: (v) => { b().x = v; },
        text: () => `${fixed(b().x)} d, ${fixed(s.lx - b().x)} d of wake`,
        onLive: () => this.paint(),
        onSettled: () => this.commit('rebuild'),
      }),
      knob({
        host: root,
        label: 'y',
        range: [0, DEFAULT_LY, 0.25],
        bounds: () => [0, s.ly],
        get: () => b().y,
        set: (v) => { b().y = v; },
        text: () => `${fixed(b().y)} d, ${fixed(b().y - s.ly / 2)} off centre`,
        onLive: () => this.paint(),
        onSettled: () => this.commit('rebuild'),
      }),
    ];
    const angle = knob({
      host: root,
      label: 'angle',
      range: RANGE.angle,
      get: () => b().angleDeg,
      set: (v) => { b().angleDeg = v; },
      text: () => `${b().angleDeg}°`,
      onLive: () => this.paint(),
      onSettled: () => this.commit('rebuild'),
    });
    const aspect = knob({
      host: root,
      label: 'width over chord',
      range: RANGE.aspect,
      get: () => b().aspect,
      set: (v) => { b().aspect = v; },
      text: () => `${fixed(b().aspect)} → ${fixed(b().aspect * b().d)} d across`,
      onLive: () => this.paint(),
      onSettled: () => this.commit('rebuild'),
    });

    return {
      root,
      dispose: () => section.dispose(),
      refresh: () => {
        const item = b();
        for (const k of [...knobs, angle, aspect]) k.refresh();
        kind.value = isSection(item.kind) ? 'section' : item.kind;
        angle.row.root.classList.toggle('off', item.kind === 'circle');
        angle.row.root.querySelector('input')!.disabled = item.kind === 'circle';
        angle.row.root.querySelector('label')!.textContent =
          s.view === 'top' ? 'yaw / sideslip' : 'angle of attack';
        aspect.row.root.hidden = item.kind !== 'ellipse' && item.kind !== 'rect';
        section.root.hidden = !isSection(item.kind);
        lost.hidden = !item.lostPoints;
      },
    };
  }

  private diskUi(index: number): ItemUi {
    const s = this.settings;
    const k = () => s.disks[index];
    const root = el('div', 'item');
    const removable = s.disks.length > 1 || s.bodies.length > 0;
    root.append(this.head(`disc ${index + 1}`, removable ? () => {
      s.disks.splice(index, 1);
      this.rebuildLists();
      this.commit('rebuild');
    } : null));

    const live = () => this.paint();
    const settled = () => this.commit('rebuild');
    const ct = knob({
      host: root,
      label: 'thrust, as a momentum-theory ct',
      range: [0, CT_M_MAX, 0.05],
      get: () => k().ctM,
      set: (v) => { k().ctM = v; },
      text: () => `ct_m ${k().ctM.toFixed(2)} → 2D ct ${momentumToTwoD(k().ctM).toFixed(3)}`,
      onLive: live,
      onSettled: settled,
    });
    const span = knob({
      host: root,
      label: 'span',
      range: RANGE.span,
      get: () => k().span,
      set: (v) => { k().span = v; },
      text: () => `${fixed(k().span)} d = ${(k().span * s.cellsPerD).toFixed(0)} cells`,
      onLive: live,
      onSettled: settled,
    });
    const rest = [
      knob({
        host: root,
        label: 'x',
        range: [0, DEFAULT_LX, 0.25],
        bounds: () => [0, s.lx],
        get: () => k().x,
        set: (v) => { k().x = v; },
        text: () => `${fixed(k().x)} d`,
        onLive: live,
        onSettled: settled,
      }),
      knob({
        host: root,
        label: 'y',
        range: [0, DEFAULT_LY, 0.25],
        bounds: () => [0, s.ly],
        get: () => k().y,
        set: (v) => { k().y = v; },
        text: () => `${fixed(k().y)} d`,
        onLive: live,
        onSettled: settled,
      }),
      knob({
        host: root,
        label: 'thrust direction',
        range: RANGE.discAngle,
        get: () => k().angleDeg,
        set: (v) => { k().angleDeg = v; },
        text: () => `${k().angleDeg}°`,
        onLive: live,
        onSettled: settled,
      }),
    ];

    ct.row.note.hidden = false;
    span.row.note.hidden = false;
    span.row.note.textContent = 'the span in cells is what disc_resolution reads; it and'
      + ' cells per diameter move it together';

    return {
      root,
      dispose: () => {},
      refresh: () => {
        for (const one of [ct, span, ...rest]) one.refresh();
        const ct2d = momentumToTwoD(k().ctM);
        ct.row.note.textContent = 'a plane disc induces less than momentum theory does at'
          + ' the same ct, so what is asked for here is converted rather than run as it'
          + ` stands. Thrust ${(0.5 * ct2d * k().span).toFixed(4)} per unit density at`
          + ' u∞ = 1, exact through the step; the wake it makes is compared against nothing';
      },
    };
  }

  private paint() {
    const s = this.settings;
    for (const b of s.bodies) {
      b.x = clamp(b.x, 0, s.lx);
      b.y = clamp(b.y, 0, s.ly);
    }
    for (const k of s.disks) {
      k.x = clamp(k.x, 0, s.lx);
      k.y = clamp(k.y, 0, s.ly);
    }
    for (const p of this.painters) p();
    for (const u of [...this.bodyUis, ...this.diskUis]) u.refresh();

    this.noBodies.hidden = s.bodies.length > 0;
    this.viewNote.hidden = s.view === 'side';
    this.viewNote.textContent = 'a horizontal cut through the aircraft. Fuselage widths, a'
      + ' fin section and prop wash are in this plane; a wing\'s lift is not, and nothing'
      + ' here supplies it';

    const starved = s.sorSweeps < SOR_DIVERGES_BELOW;
    this.sweepRow.note.hidden = false;
    this.sweepRow.note.classList.toggle('bad', starved);
    this.sweepRow.note.textContent = starved
      ? `below ${SOR_DIVERGES_BELOW} this diverges — measured, not a safety margin`
      : 'the picture barely changes as this drops; the residual behind it does';

    this.paintCost();
  }

  private writeQuery() {
    const s = this.settings;
    const q = new URLSearchParams({
      re: String(s.re),
      cells: String(s.cellsPerD),
      lx: String(s.lx),
      ly: String(s.ly),
      sor: String(s.sorSweeps),
      tstats: String(s.tStats),
      field: s.field,
      view: s.view,
    });
    s.bodies.forEach((b, i) => q.set(`b${i + 1}`, writeBody(b)));
    s.disks.forEach((k, i) => q.set(`k${i + 1}`, writeDisk(k)));
    history.replaceState(null, '', `${location.pathname}?${q}`);
  }
}
