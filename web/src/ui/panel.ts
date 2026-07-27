import type { Check, Status, Validity } from '@contract';
import { worst } from '@contract';
import { LIMIT_CYCLE_EXCURSION } from './series';
import type { Series, Stats } from './series';

export interface PanelData {
  validity: Validity;
  stats: Stats | null;
  series: Series;
  tStatsStart: number;
  t: number;
  maxDiv: number;
  maxCfl: number;
  triggerT: number;
  keepsImpulsiveStart: boolean;
  keepsTrigger: boolean;
}

const RESIDUAL_IDS = ['pressure_residual', 'divergence'];

type MetricKey = 'cd' | 'cl' | 'st';

// Any check not listed here gates the number
const NOT_GATING: Record<MetricKey, readonly string[]> = {
  cd: ['shedding_peak'],
  cl: [],
  st: ['force_consistency'],
};

const WINDOW_ONLY = ['statistics', 'shedding_peak'];

function fmt(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return '—';
  if (x !== 0 && (Math.abs(x) < 1e-3 || Math.abs(x) >= 1e5)) return x.toExponential(2);
  return x.toFixed(digits);
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, cls?: string, text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

interface Card {
  root: HTMLDivElement;
  chip: HTMLSpanElement;
  label: HTMLSpanElement;
  value: HTMLDivElement;
  sub: HTMLDivElement;
  gate: HTMLDivElement;
}

interface Row {
  root: HTMLDivElement;
  chip: HTMLSpanElement;
  measured: HTMLSpanElement;
  threshold: HTMLDivElement;
  note: HTMLDivElement;
  ref: HTMLDivElement;
}

interface RunItem {
  value: HTMLSpanElement;
  chip: HTMLSpanElement;
}

function runItem(host: HTMLElement, key: string, label: string): RunItem {
  const root = el('div', 'run-item');
  const value = el('span', 'v');
  value.dataset.run = key;
  const chip = el('span', 'chip');
  root.append(el('span', 'k', label), value, chip);
  host.append(root);
  return { value, chip };
}

export class Panel {
  private cards = new Map<MetricKey, Card>();
  private rows = new Map<string, Row>();
  private run: Record<'div' | 'cfl' | 'window', RunItem>;
  private runWarning: HTMLParagraphElement;
  private checkList: HTMLDivElement;
  private checkCount: HTMLSpanElement;
  private trace: HTMLCanvasElement;
  private traceCaption: HTMLParagraphElement;
  private verdictChip: HTMLSpanElement;
  private verdictText: HTMLSpanElement;
  private verdictBox: HTMLElement;
  private dark = matchMedia('(prefers-color-scheme: dark)');

  constructor(host: HTMLElement, verdict: HTMLElement) {
    this.verdictBox = verdict;
    this.verdictChip = verdict.querySelector('.chip')!;
    this.verdictText = verdict.querySelector('.summary')!;

    const bar = el('div', 'runbar');
    this.run = {
      div: runItem(bar, 'div', 'max |div u|'),
      cfl: runItem(bar, 'cfl', 'max CFL'),
      window: runItem(bar, 'window', 'window'),
    };
    this.runWarning = el('p', 'run-warning');
    bar.append(this.runWarning);
    host.append(bar);

    for (const [key, label, unit] of [
      ['cd', 'Cd', 'drag / (½ρu∞²H)'],
      ['cl', 'Cl', 'lift / (½ρu∞²H)'],
      ['st', 'St', 'f·d/u∞'],
    ] as const) {
      const root = el('div', 'metric');
      const head = el('div', 'metric-head');
      const name = el('span', 'metric-name');
      const labelNode = el('span', undefined, label);
      name.append(labelNode, el('em', undefined, ` ${unit}`));
      const chip = el('span', 'chip');
      head.append(name, chip);
      const value = el('div', 'metric-value');
      const sub = el('div', 'metric-sub');
      const gate = el('div', 'metric-gate');
      root.append(head, value, sub, gate);
      host.append(root);
      this.cards.set(key, { root, chip, label: labelNode, value, sub, gate });
    }

    this.trace = el('canvas', 'trace');
    this.traceCaption = el('p', 'trace-caption');
    host.append(this.trace, this.traceCaption);

    const head = el('div', 'checks-head');
    head.append(el('span', undefined, 'validity checks'));
    this.checkCount = el('span');
    head.append(this.checkCount);
    this.checkList = el('div', 'checks');
    host.append(head, el('p', 'checks-caveat',
      'A verdict is the worst status among these, not the largest error. Nothing here'
      + ' ranks the checks by how much each one moves a number; that would take a'
      + ' sensitivity study per error source.'), this.checkList);

    host.append(el('p', 'footnote',
      'Separation angle is not computed in the browser path. Recirculation length is,'
      + ' but it is only defined for a steady wake, so it is not reported here yet.'));

    new ResizeObserver(() => this.sizeTrace()).observe(this.trace);
    this.dark.addEventListener('change', () => this.sizeTrace());
  }

  render(d: PanelData) {
    this.renderVerdict(d.validity);
    this.renderChecks(d.validity.checks);
    this.renderRunbar(d);
    this.renderCards(d);
    this.renderTrace(d);
  }

  private byId(checks: Check[], ids: string[]): Check | null {
    for (const id of ids) {
      const hit = checks.find((c) => c.id === id);
      if (hit) return hit;
    }
    return null;
  }

  private setRun(item: RunItem, value: string, owner: Check | null) {
    const status: Status = owner ? owner.status : 'UNVALIDATED';
    item.value.textContent = value;
    item.chip.dataset.status = status;
    item.chip.textContent = status;
    item.chip.title = owner
      ? `${owner.id}: ${owner.threshold}`
      : 'no check claimed this number';
  }

  private renderRunbar(d: PanelData) {
    const checks = d.validity.checks;
    const s = d.stats;

    this.setRun(this.run.div, d.maxDiv.toExponential(2), this.byId(checks, RESIDUAL_IDS));
    this.setRun(this.run.cfl, d.maxCfl.toFixed(3), this.byId(checks, ['cfl']));
    this.setRun(
      this.run.window,
      s ? `t ${fmt(s.tFrom, 1)} … ${fmt(s.tTo, 1)} · n ${s.n}` : `opens at t = ${fmt(d.tStatsStart, 1)}`,
      this.byId(checks, ['statistics']),
    );

    const notes: string[] = [];
    if (d.keepsImpulsiveStart) {
      notes.push('the window still holds the impulsive start, where the pressure solve is'
        + ' least converged and the force is not yet the flow');
    }
    if (d.keepsTrigger) {
      notes.push(`the window opens before the wake trigger stops at t = ${fmt(d.triggerT, 1)},`
        + ' so the forced perturbation is inside the average');
    }
    if (s) {
      notes.push(`Cd excursion ${fmt(s.excursion, 1)}× the window rms`
        + ` (a clean limit cycle gives ${LIMIT_CYCLE_EXCURSION.toFixed(2)})`);
    }
    this.runWarning.textContent = notes.join(' · ');
    this.runWarning.dataset.warn = d.keepsImpulsiveStart || d.keepsTrigger ? '1' : '0';
    this.runWarning.hidden = notes.length === 0;
  }

  private renderVerdict(v: Validity) {
    const bad = v.checks.filter((c) => c.status !== 'OK');
    this.verdictBox.dataset.status = v.verdict;
    this.verdictChip.dataset.status = v.verdict;
    this.verdictChip.textContent = v.verdict;
    this.verdictText.textContent = bad.length === 0
      ? `all ${v.checks.length} checks pass`
      : `${bad.length} of ${v.checks.length} checks not OK: ${bad.map((c) => c.id).join(', ')}`;
  }

  private gating(key: MetricKey, checks: Check[], windowed: boolean): Check[] {
    const skip = NOT_GATING[key];
    return checks.filter((c) => !skip.includes(c.id)
      && (windowed || !WINDOW_ONLY.includes(c.id)));
  }

  private setCard(
    key: MetricKey, checks: Check[], windowed: boolean,
    label: string, value: string, empty: boolean, sub: string,
  ) {
    const card = this.cards.get(key)!;
    card.label.textContent = label;
    const gates = this.gating(key, checks, windowed);
    const status: Status = gates.length === 0 ? 'UNVALIDATED' : worst(gates);
    card.root.dataset.status = status;
    card.chip.dataset.status = status;
    card.chip.textContent = status;
    card.value.textContent = value;
    card.value.classList.toggle('empty', empty);
    card.value.dataset.metric = key;
    card.sub.textContent = sub;

    if (gates.length === 0) {
      card.gate.textContent = 'no check claimed this number';
      return;
    }
    const failed = gates.filter((c) => c.status !== 'OK');
    card.gate.replaceChildren();
    if (failed.length === 0) {
      card.gate.append(document.createTextNode(`all ${gates.length} gating checks pass`));
      return;
    }
    card.gate.append(
      document.createTextNode(`${failed.length} of ${gates.length} gating checks not OK: `),
      el('b', undefined, failed.map((c) => c.id).join(', ')),
    );
  }

  private renderCards(d: PanelData) {
    const checks = d.validity.checks;
    const s = d.stats;
    const last = d.series.last;
    const windowNote = `window t = ${fmt(d.tStatsStart, 1)} … ${fmt(d.t, 1)}`;

    if (s) {
      this.setCard('cd', checks, true, 'Cd mean', fmt(s.cdMean), false,
        `rms ${fmt(s.cdRms)} · max ${fmt(s.cdMax)} · now ${fmt(last?.cd)} · ${s.n} samples`);
      this.setCard('cl', checks, true, 'Cl rms', fmt(s.clRms), false,
        `mean ${fmt(s.clMean)} · max ${fmt(s.clMax)} · now ${fmt(last?.cl)} · ${windowNote}`);
      if (s.steady) {
        this.setCard('st', checks, true, 'St', '—', true,
          `no shedding: Cl rms ${fmt(s.clRms)} is below the steady threshold`);
      } else if (!s.enough) {
        this.setCard('st', checks, true, 'St', '—', true,
          `${s.n} samples in the window, the spectrum needs 64`);
      } else {
        this.setCard('st', checks, true, 'St', fmt(s.st, 4), s.st === null,
          s.st === null
            ? 'no resolvable peak in the lift spectrum'
            : `${fmt(s.cycles, 1)} cycles in window`);
      }
      return;
    }

    const opens = `averaging window opens at t = ${fmt(d.tStatsStart, 1)}, now t = ${fmt(d.t, 1)}`;
    const sample = (v: number | undefined) =>
      v === undefined ? opens : `latest sample ${fmt(v)}, still in the transient · ${opens}`;
    this.setCard('cd', checks, false, 'Cd', '—', true, sample(last?.cd));
    this.setCard('cl', checks, false, 'Cl', '—', true, sample(last?.cl));
    this.setCard('st', checks, false, 'St', '—', true, opens);
  }

  private renderChecks(checks: Check[]) {
    const bad = checks.filter((c) => c.status !== 'OK').length;
    this.checkCount.textContent = `${checks.length - bad}/${checks.length} pass`;
    for (const c of checks) {
      let row = this.rows.get(c.id);
      if (!row) {
        const root = el('div', 'check');
        const chip = el('span', 'chip');
        const id = el('span', 'check-id', c.id);
        const measured = el('span', 'measured');
        const threshold = el('div', 'threshold');
        const note = el('div', 'note');
        const ref = el('div', 'ref');
        root.append(chip, id, measured, threshold, note, ref);
        this.checkList.append(root);
        row = { root, chip, measured, threshold, note, ref };
        this.rows.set(c.id, row);
      }
      row.root.dataset.status = c.status;
      row.chip.dataset.status = c.status;
      row.chip.textContent = c.status;
      row.measured.textContent = fmt(c.measured);
      row.measured.dataset.check = c.id;
      row.threshold.textContent = c.threshold;
      row.note.textContent = c.note;
      row.note.hidden = c.note === '';
      row.ref.textContent = c.ref;
      row.ref.hidden = c.ref === '';
      row.ref.classList.toggle('provisional', c.ref.startsWith('PROVISIONAL'));
    }
    this.checkList.append(...checks.map((c) => this.rows.get(c.id)!.root));
  }

  private sizeTrace() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const w = Math.max(1, Math.round(this.trace.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.trace.clientHeight * dpr));
    if (this.trace.width !== w || this.trace.height !== h) {
      this.trace.width = w;
      this.trace.height = h;
    }
  }

  private renderTrace(d: PanelData) {
    this.sizeTrace();
    const ctx = this.trace.getContext('2d')!;
    const { width, height } = this.trace;
    ctx.clearRect(0, 0, width, height);

    const css = getComputedStyle(document.body);
    const line = css.getPropertyValue('--line').trim();
    const cdColour = css.getPropertyValue('--cd').trim();
    const clColour = css.getPropertyValue('--cl').trim();
    const dim = css.getPropertyValue('--dim').trim();
    const n = d.series.length;
    const dpr = Math.min(2, devicePixelRatio || 1);

    ctx.strokeStyle = line;
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, width - 1, height - 1);

    if (n < 2) {
      this.traceCaption.textContent = 'force history appears once the solve runs';
      return;
    }

    const t0 = d.series.t[0];
    const t1 = d.series.t[n - 1];
    const sx = (t: number) => ((t - t0) / Math.max(1e-9, t1 - t0)) * width;

    if (d.tStatsStart > t0 && d.tStatsStart < t1) {
      ctx.fillStyle = line;
      ctx.globalAlpha = 0.45;
      ctx.fillRect(sx(d.tStatsStart), 0, width - sx(d.tStatsStart), height);
      ctx.globalAlpha = 1;
    }

    const i0 = d.series.from(d.tStatsStart);
    const scaled = n - i0 >= 8 ? i0 : 0;
    const traces: [number[], string][] = [[d.series.cd, cdColour], [d.series.cl, clColour]];
    const bounds: [number, number][] = [];
    let clipped = false;

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, width, height);
    ctx.clip();
    for (const [values, colour] of traces) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = scaled; i < n; i++) {
        if (!Number.isFinite(values[i])) continue;
        lo = Math.min(lo, values[i]);
        hi = Math.max(hi, values[i]);
      }
      if (!Number.isFinite(lo)) {
        bounds.push([NaN, NaN]);
        continue;
      }
      const pad = Math.max(1e-6, (hi - lo) * 0.12);
      const a = lo - pad;
      const b = hi + pad;
      bounds.push([lo, hi]);

      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        if (values[i] < a || values[i] > b) clipped = true;
        const y = height - ((values[i] - a) / (b - a)) * height;
        if (i === 0) ctx.moveTo(sx(d.series.t[i]), y);
        else ctx.lineTo(sx(d.series.t[i]), y);
      }
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1.4 * dpr;
      ctx.stroke();
    }
    ctx.restore();

    ctx.fillStyle = dim;
    ctx.font = `${10.5 * dpr}px ui-monospace, monospace`;
    ctx.textBaseline = 'top';
    ctx.fillText(`t ${t0.toFixed(1)} … ${t1.toFixed(1)}`, 4 * dpr, 4 * dpr);

    this.traceCaption.textContent =
      `Cd ${fmt(bounds[0][0])}…${fmt(bounds[0][1])} · Cl ${fmt(bounds[1][0])}…${fmt(bounds[1][1])}`
      + `${scaled > 0 ? ' over the shaded window' : ''}`
      + `${clipped ? ', earlier samples clip' : ''} · own y-scale per trace`;
  }
}
