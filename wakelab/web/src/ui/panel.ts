import type { Check, Status, Validity } from '@contract';
import { worst } from '@contract';
import { advanceText, duration, untilOpen } from './pace';
import { LIMIT_CYCLE_EXCURSION } from './series';
import type { BodyStats, Series, Stats } from './series';

export interface PerBodyRow {
  label: string;
  refKind: 'frontal' | 'chord';
  refLength: number;
  stats: BodyStats | null;
}

export interface PanelData {
  validity: Validity;
  stats: Stats | null;
  series: Series;
  tStatsStart: number;
  t: number;
  maxDiv: number | null;
  maxCfl: number | null;
  // simulated time per wall second
  advance: number;
  stepsPerSecond: number;
  running: boolean;
  triggerT: number;
  refKind: 'frontal' | 'chord' | null;
  refLength: number;
  keepsImpulsiveStart: boolean;
  keepsTrigger: boolean;
  perBody: PerBodyRow[] | null;
  perBodyWhy: string;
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

const GATE_LABEL: Record<MetricKey, string> = { cd: 'Cd', cl: 'Cl', st: 'St' };

function num(x: number | null | undefined): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return '';
  if (x === 0) return '0';
  const mag = Math.abs(x);
  if (mag < 1e-3 || mag >= 1e5) return x.toExponential(3);
  return x.toPrecision(4).replace(/\.?0+$/, '');
}

function coef(x: number | null | undefined): string {
  return x === null || x === undefined || !Number.isFinite(x) ? '' : x.toFixed(4);
}

function count(x: number): string {
  return x.toLocaleString('en-US');
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, cls?: string, text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function statusCell(status: Status, why = ''): HTMLTableCellElement {
  const td = el('td');
  if (status === 'OK') return td;
  const text = status === 'INVALID' ? 'invalid'
    : status === 'MARGINAL' ? 'marginal' : 'not validated';
  const node = el('span', status === 'INVALID' ? 'err' : undefined, text);
  td.append(node);
  if (why) td.append(document.createTextNode(` (${why})`));
  return td;
}

function table(head: string[], numeric: number[] = []): HTMLTableElement {
  const t = el('table');
  const tr = el('tr');
  for (const [i, h] of head.entries()) {
    const th = el('th', numeric.includes(i) ? 'num' : undefined, h);
    tr.append(th);
  }
  const head_ = el('thead');
  head_.append(tr);
  t.append(head_, el('tbody'));
  return t;
}

function body(t: HTMLTableElement): HTMLTableSectionElement {
  return t.tBodies[0];
}

function rowOf(cells: (string | HTMLElement)[], classes: (string | undefined)[] = []) {
  const tr = el('tr');
  for (const [i, c] of cells.entries()) {
    if (c instanceof HTMLTableCellElement) {
      if (classes[i]) c.className = classes[i]!;
      tr.append(c);
      continue;
    }
    const td = el('td', classes[i]);
    if (c instanceof HTMLElement) td.append(c);
    else td.textContent = c;
    tr.append(td);
  }
  return tr;
}

export class Panel {
  private runTable: HTMLTableElement;
  private resultTable: HTMLTableElement;
  private resultNote: HTMLParagraphElement;
  private perBodyTable: HTMLTableElement;
  private perBodyNote: HTMLParagraphElement;
  private checkTable: HTMLTableElement;
  private verdict: HTMLElement;
  private trace: HTMLCanvasElement;
  private traceCaption: HTMLElement;

  constructor(
    hosts: { run: HTMLElement; results: HTMLElement; checks: HTMLElement; verdict: HTMLElement },
    trace: HTMLCanvasElement,
    traceCaption: HTMLElement,
  ) {
    this.verdict = hosts.verdict;
    this.trace = trace;
    this.traceCaption = traceCaption;

    this.runTable = table(['quantity', 'value', 'status'], [1]);
    hosts.run.append(this.runTable);

    this.resultTable = table(['quantity', 'value', 'status', 'derived'], [1]);
    this.resultNote = el('p', 'meta');
    this.perBodyTable = table(
      ['body', 'divides by', 'Cd mean', 'Cd rms', 'Cl mean', 'Cl rms'], [1, 2, 3, 4, 5],
    );
    this.perBodyNote = el('p', 'meta');
    hosts.results.append(this.resultTable, this.resultNote,
      this.perBodyTable, this.perBodyNote);

    this.checkTable = table(['check', 'measured', 'threshold', 'status', 'gates'], [1]);
    hosts.checks.append(this.checkTable);

    new ResizeObserver(() => this.renderTraceOnly()).observe(trace);
  }

  private last: PanelData | null = null;

  render(d: PanelData) {
    this.last = d;
    this.renderVerdict(d.validity);
    this.renderRun(d);
    this.renderResults(d);
    this.renderPerBody(d);
    this.renderChecks(d.validity.checks);
    this.renderTrace(d);
  }

  private renderTraceOnly() {
    if (this.last) this.renderTrace(this.last);
  }

  private renderVerdict(v: Validity) {
    const bad = v.checks.filter((c) => c.status !== 'OK');
    this.verdict.replaceChildren();
    if (bad.length === 0) {
      this.verdict.textContent = `All ${v.checks.length} checks pass.`;
      return;
    }
    this.verdict.append(`${bad.length} of ${v.checks.length} checks not OK: `);
    bad.forEach((c, i) => {
      this.verdict.append(el('span', c.status === 'INVALID' ? 'err' : undefined, c.id));
      if (i < bad.length - 1) this.verdict.append(', ');
    });
  }

  private byId(checks: Check[], ids: string[]): Check | null {
    for (const id of ids) {
      const hit = checks.find((c) => c.id === id);
      if (hit) return hit;
    }
    return null;
  }

  private renderRun(d: PanelData) {
    const checks = d.validity.checks;
    const s = d.stats;
    const residual = this.byId(checks, RESIDUAL_IDS);
    const cfl = this.byId(checks, ['cfl']);
    const statistics = this.byId(checks, ['statistics']);

    const warnings: string[] = [];
    if (d.keepsImpulsiveStart) {
      warnings.push('window still holds the impulsive start, where the pressure'
        + ' solve is least converged and the force is not yet the flow');
    }
    if (d.keepsTrigger) {
      warnings.push(`window opens before the wake trigger stops at t = ${num(d.triggerT)}`);
    }

    const unmeasured = 'not sampled yet';
    const wait = untilOpen(d.t, d.tStatsStart, d.running ? d.advance : 0);
    const rows = [
      rowOf(['max |div u|', d.maxDiv === null ? unmeasured : num(d.maxDiv),
        statusCell(residual?.status ?? 'UNVALIDATED')], ['name', 'num']),
      rowOf(['max CFL', d.maxCfl === null ? unmeasured : num(d.maxCfl),
        statusCell(cfl?.status ?? 'UNVALIDATED')], ['name', 'num']),
      rowOf([
        'advance rate',
        d.advance > 0 ? advanceText(d.advance) : unmeasured,
        el('td', 'dim', d.advance <= 0 ? ''
          : `${d.stepsPerSecond.toFixed(0)} steps/s, an exponential mean over recent batches`
            + (d.running ? '' : ', from when this last ran')),
      ], ['name', 'num']),
      ...(wait === null ? [] : [rowOf([
        'window opens in',
        `about ${duration(wait)}`,
        el('td', 'dim', 'an estimate at the current rate, which the case is free to change:'
          + ` t = ${num(d.t)} of ${num(d.tStatsStart)}`),
      ], ['name', 'num'])]),
      rowOf([
        'averaging window',
        s ? `t ${num(s.tFrom)} to ${num(s.tTo)}` : `opens at t = ${num(d.tStatsStart)}`,
        statusCell(statistics?.status ?? 'UNVALIDATED',
          s && !s.steady ? `${num(s.cycles)} cycles, wants 10` : ''),
      ], ['name', 'num']),
      rowOf(['samples in window', s ? count(s.n) : '0', el('td')], ['name', 'num']),
    ];
    if (s) {
      rows.push(rowOf([
        'Cd excursion',
        `${num(s.excursion)}x window rms`
          + ` (a clean limit cycle gives ${LIMIT_CYCLE_EXCURSION.toFixed(2)})`,
        el('td'),
      ], ['name', 'num']));
    }
    for (const w of warnings) {
      rows.push(rowOf(['', '', el('span', 'err', w)], ['name', 'num']));
    }
    body(this.runTable).replaceChildren(...rows);
  }

  private gating(key: MetricKey, checks: Check[], windowed: boolean): Check[] {
    const skip = NOT_GATING[key];
    return checks.filter((c) => !skip.includes(c.id)
      && (windowed || !WINDOW_ONLY.includes(c.id)));
  }

  private gateStatus(key: MetricKey, checks: Check[], windowed: boolean): Status {
    const gates = this.gating(key, checks, windowed);
    return gates.length === 0 ? 'UNVALIDATED' : worst(gates);
  }

  private renderResults(d: PanelData) {
    const checks = d.validity.checks;
    const s = d.stats;
    const sym = d.refKind === 'chord' ? 'c' : d.refKind === 'frontal' ? 'H' : 'span';
    const name = d.refKind === 'chord' ? 'chord'
      : d.refKind === 'frontal' ? 'frontal height' : 'disc span';
    const divisor = d.refKind === null
      ? `There is no body, so these are the force on nothing and read zero. The ${sym}`
        + ` = ${num(d.refLength)} d they divide by is the disc span, the only length`
        + ' in the problem.'
      : `Coefficients divide by ${sym} = ${num(d.refLength)} d, the ${name},`
        + ' chosen by body kind.';

    const rows: HTMLTableRowElement[] = [];
    const line = (
      label: string, value: string, key: MetricKey | null, derived: string, windowed: boolean,
    ) => {
      rows.push(rowOf([
        label,
        value,
        key ? statusCell(this.gateStatus(key, checks, windowed)) : el('td'),
        derived,
      ], ['name', 'num result', undefined, 'dim']));
    };

    if (!s) {
      const open = `window opens at t = ${num(d.tStatsStart)}, now t = ${num(d.t)}`;
      const latest = d.series.last;
      line('Cd mean', '', 'cd', open, false);
      line('Cl mean', '', 'cl', open, false);
      line('St', '', 'st', open, false);
      if (latest) {
        rows.push(rowOf([
          'latest sample', `Cd ${coef(latest.cd)}   Cl ${coef(latest.cl)}`, el('td'),
          'single step inside the transient, not an answer',
        ], ['name', 'num', undefined, 'dim']));
      }
      body(this.resultTable).replaceChildren(...rows);
      this.resultNote.textContent = divisor;
      return;
    }

    const ld = s.cdMean !== 0 ? s.clMean / s.cdMean : null;
    const scaled = Math.abs(d.refLength - 1) > 1e-9
      ? `Cd x ${sym} = ${coef(s.cdMean * d.refLength)}` : '';
    line('Cd mean', coef(s.cdMean), 'cd', scaled, true);
    line('Cd rms', coef(s.cdRms), 'cd', '', true);
    line('Cd max', coef(s.cdMax), 'cd', '', true);
    line('Cl mean', coef(s.clMean), 'cl',
      ld === null ? '' : `L/D = ${num(ld)}`, true);
    line('Cl rms', coef(s.clRms), 'cl', '', true);
    line('Cl max', coef(s.clMax), 'cl', '', true);
    if (s.steady) {
      line('St', '', 'st', `no shedding: Cl rms ${coef(s.clRms)} is below the steady threshold`,
        true);
    } else if (!s.enough) {
      line('St', '', 'st', `${count(s.n)} samples in the window, the spectrum needs 64`, true);
    } else if (s.st === null) {
      line('St', '', 'st', 'no resolvable peak in the lift spectrum', true);
    } else {
      line('St', s.st.toFixed(4), 'st',
        `shedding period ${num(1 / s.st)} d/u, ${num(s.cycles)} cycles in window`, true);
    }
    body(this.resultTable).replaceChildren(...rows);

    const gateNote = (['cd', 'cl', 'st'] as const).map((k) => {
      const gates = this.gating(k, checks, true);
      const failed = gates.filter((c) => c.status !== 'OK');
      return `${GATE_LABEL[k]} ${failed.length}/${gates.length}`;
    }).join(', ');
    this.resultNote.textContent =
      `${divisor} Gating checks not OK: ${gateNote}. Which ones is in the table below.`;
  }

  private renderPerBody(d: PanelData) {
    const hide = d.perBody === null;
    this.perBodyTable.hidden = hide;
    this.perBodyNote.hidden = hide;
    if (!d.perBody) {
      body(this.perBodyTable).replaceChildren();
      this.perBodyNote.textContent = '';
      return;
    }
    body(this.perBodyTable).replaceChildren(...d.perBody.map((r) => {
      const s = r.stats;
      const sym = r.refKind === 'chord' ? 'c' : 'H';
      return rowOf([
        r.label,
        `${sym} = ${num(r.refLength)} d`,
        coef(s?.cdMean), coef(s?.cdRms), coef(s?.clMean), coef(s?.clRms),
      ], ['name', 'dim', 'num result', 'num', 'num result', 'num']);
    }));
    this.perBodyNote.textContent = d.perBodyWhy
      || 'Each body over its own reference length, which is the only form of these'
      + ' numbers that compares against anything. The single figures above are the'
      + " summed force over the primary's, which multi_body refuses.";
  }

  private renderChecks(checks: Check[]) {
    const rows = checks.map((c) => {
      const gates = (['cd', 'cl', 'st'] as const)
        .filter((k) => !NOT_GATING[k].includes(c.id))
        .map((k) => GATE_LABEL[k])
        .join(' ');
      const why = el('td');
      why.append(c.threshold);
      for (const line of [c.note, c.ref]) {
        if (line) why.append(el('span', 'sub', line));
      }
      return rowOf([
        c.id,
        num(c.measured),
        why,
        statusCell(c.status),
        gates,
      ], ['name', 'num', undefined, undefined, 'dim']);
    });
    body(this.checkTable).replaceChildren(...rows);
  }

  private renderTrace(d: PanelData) {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const w = Math.max(1, Math.round(this.trace.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.trace.clientHeight * dpr));
    if (this.trace.width !== w || this.trace.height !== h) {
      this.trace.width = w;
      this.trace.height = h;
    }
    const ctx = this.trace.getContext('2d')!;
    ctx.clearRect(0, 0, w, h);

    const n = d.series.length;
    if (n < 2) {
      this.traceCaption.textContent = 'Appears once the solve runs.';
      return;
    }

    const t0 = d.series.t[0];
    const t1 = d.series.t[n - 1];
    const sx = (t: number) => ((t - t0) / Math.max(1e-9, t1 - t0)) * w;

    // scaled to the averaging window, the first impulse is far larger
    const i0 = d.series.from(d.tStatsStart);
    const scaled = n - i0 >= 8 ? i0 : 0;

    if (scaled > 0) {
      ctx.fillStyle = '#f0f0f0';
      ctx.fillRect(sx(d.tStatsStart), 0, w - sx(d.tStatsStart), h);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, w, h);
    ctx.clip();
    const bounds: [number, number][] = [];
    let clipped = false;
    for (const [values, colour] of [[d.series.cd, '#333'], [d.series.cl, '#06c']] as const) {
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
        const y = h - ((values[i] - a) / (b - a)) * h;
        if (i === 0) ctx.moveTo(sx(d.series.t[i]), y);
        else ctx.lineTo(sx(d.series.t[i]), y);
      }
      ctx.strokeStyle = colour;
      ctx.lineWidth = dpr;
      ctx.stroke();
    }
    ctx.restore();

    this.traceCaption.textContent =
      `t ${num(t0)} to ${num(t1)}. Cd (dark) ${coef(bounds[0][0])} to ${coef(bounds[0][1])},`
      + ` Cl (blue) ${coef(bounds[1][0])} to ${coef(bounds[1][1])}`
      + `${scaled > 0 ? ' over the shaded window' : ''}`
      + `${clipped ? ', earlier samples clip' : ''}. Each trace has its own y scale.`;
  }
}
