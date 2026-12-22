import type { Check, Status, Validity } from '@contract';
import { STATUS_ORDER, worst } from '@contract';
import { advanceText, duration, untilOpen } from './pace';
import { T } from './text';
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
}

type MetricKey = 'cd' | 'cl' | 'st';

// Any check not listed here gates the number
const NOT_GATING: Record<MetricKey, readonly string[]> = {
  cd: ['shedding_peak'],
  cl: [],
  st: ['force_consistency'],
};

const PERCENT = ['blockage', 'geometry', 'body_leakage', 'shedding_peak', 'force_consistency'];

function num(x: number | null | undefined): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return '';
  if (x === 0) return '0';
  const mag = Math.abs(x);
  if (mag < 1e-3 || mag >= 1e5) return x.toExponential(3);
  return x.toPrecision(4).replace(/\.?0+$/, '');
}

function measured(c: Check): string {
  if (c.measured === null || !Number.isFinite(c.measured)) return '';
  if (PERCENT.includes(c.id)) return `${Number((100 * c.measured).toPrecision(2))}%`;
  return String(Number(c.measured.toPrecision(3)));
}

function coef(x: number | null | undefined, places = 4): string {
  return x === null || x === undefined || !Number.isFinite(x) ? '' : x.toFixed(places);
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, cls?: string, text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function table(head: string[], numeric: number[] = []): HTMLTableElement {
  const t = el('table');
  if (head.length > 0) {
    const tr = el('tr');
    head.forEach((h, i) => tr.append(el('th', numeric.includes(i) ? 'num' : undefined, h)));
    const thead = el('thead');
    thead.append(tr);
    t.append(thead);
  }
  t.append(el('tbody'));
  return t;
}

function rowOf(cells: (string | HTMLElement)[], classes: (string | undefined)[] = []) {
  const tr = el('tr');
  cells.forEach((c, i) => {
    const td = el('td', classes[i]);
    td.append(c);
    tr.append(td);
  });
  return tr;
}

class Readout {
  readonly root = el('div');
  private value = el('b');
  private note = el('p');

  constructor(label: string) {
    this.root.append(el('h3', undefined, label), this.value, this.note);
  }

  set(value: string, note: string, status?: Status) {
    this.value.textContent = value || '–';
    this.value.classList.toggle('off', !value);
    this.note.textContent = note;
    this.note.className = status ?? '';
  }
}

export interface PanelHosts {
  readouts: HTMLElement;
  perBody: HTMLElement;
  verdict: HTMLElement;
  checks: HTMLElement;
  all: HTMLElement;
}

export class Panel {
  private cd = new Readout(`${T.cd} Cd`);
  private cl = new Readout(`${T.cl} Cl`);
  private st = new Readout(`${T.st} St`);
  private allTable = table([], [1]);
  private perBodyHost: HTMLElement;
  private perBodyTable = table(T.perBodyHead, [2, 3, 4, 5]);
  private checkTable = table(
    [T.head.check, T.head.measured, T.head.need, T.head.result], [1],
  );
  private evidence = el('dl', 'evidence');
  private verdict: HTMLElement;

  constructor(
    hosts: PanelHosts,
    private trace: HTMLCanvasElement,
    private traceCaption: HTMLElement,
  ) {
    this.verdict = hosts.verdict;
    hosts.readouts.append(this.cd.root, this.cl.root, this.st.root);
    this.perBodyHost = hosts.perBody;
    this.perBodyHost.append(el('h2', undefined, T.perBody), this.perBodyTable);
    const sources = el('details');
    sources.append(el('summary', undefined, T.evidence), this.evidence);
    hosts.checks.append(this.checkTable, sources);
    hosts.all.append(this.allTable);
    new ResizeObserver(() => {
      if (this.last) this.renderTrace(this.last);
    }).observe(trace);
  }

  private last: PanelData | null = null;

  render(d: PanelData) {
    this.last = d;
    this.renderReadouts(d);
    this.renderPerBody(d);
    this.renderChecks(d.validity.checks);
    this.renderAll(d);
    this.renderTrace(d);
  }

  private gate(key: MetricKey, checks: Check[]): Status {
    const gates = checks.filter((c) => !NOT_GATING[key].includes(c.id));
    return gates.length === 0 ? 'UNVALIDATED' : worst(gates);
  }

  private renderReadouts(d: PanelData) {
    const s = d.stats;
    const checks = d.validity.checks;
    if (d.refKind === null) {
      this.cd.set('', T.noBodyHere);
      this.cl.set('', T.noBodyHere);
      this.st.set('', T.noBodyHere);
      return;
    }
    if (!s) {
      const wait = untilOpen(d.t, d.tStatsStart, d.running ? d.advance : 0);
      const when = wait === null ? T.opensAt(num(d.tStatsStart)) : T.opensIn(duration(wait));
      for (const one of [this.cd, this.cl, this.st]) one.set('', when);
      return;
    }
    const total = d.perBody ? `${T.allBodies}${T.comma}` : '';
    const cd = this.gate('cd', checks);
    const cl = this.gate('cl', checks);
    this.cd.set(coef(s.cdMean, 3), total + T.quote[cd], cd);
    this.cl.set(coef(s.clMean, 3), total + T.quote[cl], cl);
    if (s.steady) this.st.set('', T.steady);
    else if (s.st === null) this.st.set('', T.noPeak);
    else {
      const st = this.gate('st', checks);
      this.st.set(coef(s.st, 3), T.quote[st], st);
    }
  }

  private renderPerBody(d: PanelData) {
    this.perBodyHost.hidden = d.perBody === null;
    this.perBodyTable.tBodies[0].replaceChildren(...(d.perBody ?? []).map((r) => rowOf([
      r.label,
      `${T.refs[r.refKind]} ${num(r.refLength)} d`,
      coef(r.stats?.cdMean), coef(r.stats?.cdRms), coef(r.stats?.clMean), coef(r.stats?.clRms),
    ], [undefined, undefined, 'num', 'num', 'num', 'num'])));
  }

  private renderChecks(checks: Check[]) {
    const bad = checks.filter((c) => c.status !== 'OK').length;
    this.verdict.textContent = bad === 0 ? T.allPass(checks.length)
      : T.notAll(bad, checks.length);
    const sorted = [...checks].sort((a, b) => STATUS_ORDER.indexOf(b.status)
      - STATUS_ORDER.indexOf(a.status));
    this.checkTable.tBodies[0].replaceChildren(...sorted.map((c) => {
      const said = T.checks[c.id];
      const name = el('span', undefined, said?.name ?? c.id);
      if (said) name.append(el('span', 'sub', said.why));
      return rowOf([
        name,
        measured(c),
        said?.need ?? c.threshold,
        el('span', c.status, T.status[c.status]),
      ], [undefined, 'num', 'need', 'res']);
    }));
    this.evidence.replaceChildren(...checks.flatMap((c) => [
      el('dt', undefined, c.id),
      ...[c.threshold, c.note, c.ref].filter(Boolean).map((line) => el('dd', undefined, line)),
    ]));
  }

  private renderAll(d: PanelData) {
    const s = d.stats;
    const r = T.rows;
    const rows: [string, string][] = [];
    if (s) {
      rows.push(
        [r.cdMean, coef(s.cdMean)], [r.cdRms, coef(s.cdRms)], [r.cdMax, coef(s.cdMax)],
        [r.clMean, coef(s.clMean)], [r.clRms, coef(s.clRms)], [r.clMax, coef(s.clMax)],
        [r.st, s.st === null ? T.steady : `${s.st.toFixed(4)}, ${T.period(num(1 / s.st))}`],
        [r.ld, s.cdMean === 0 ? '' : num(s.clMean / s.cdMean)],
      );
    } else if (d.series.last) {
      const { cd, cl } = d.series.last;
      rows.push([r.latest, `Cd ${coef(cd)}, Cl ${coef(cl)}`]);
    }
    rows.push(
      [r.ref, `${T.refs[d.refKind ?? 'disc']}, ${num(d.refLength)} d`],
      [r.window, s ? T.windowSpan(num(s.tFrom), num(s.tTo)) : T.windowOpens(num(d.tStatsStart))],
      [r.samples, (s?.n ?? 0).toLocaleString('en-US')],
      [r.rate, d.advance > 0
        ? `${T.steps(d.stepsPerSecond.toFixed(0))}, ${advanceText(d.advance)}` : T.notSampled],
      [r.cfl, num(d.maxCfl) || T.notSampled],
      [r.div, num(d.maxDiv) || T.notSampled],
    );
    const body = rows.map((cells) => rowOf(cells, [undefined, 'num']));
    const warn = [
      d.keepsImpulsiveStart ? T.startupInWindow : '',
      d.keepsTrigger ? T.triggerInWindow(num(d.triggerT)) : '',
    ].filter(Boolean);
    for (const w of warn) body.unshift(rowOf([el('span', 'INVALID', w), '']));
    this.allTable.tBodies[0].replaceChildren(...body);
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
      this.traceCaption.textContent = T.historyEmpty;
      return;
    }

    const t0 = d.series.t[0];
    const t1 = d.series.t[n - 1];
    const sx = (t: number) => ((t - t0) / Math.max(1e-9, t1 - t0)) * w;

    // scaled to the averaging window, the first impulse is far larger
    const i0 = d.series.from(d.tStatsStart);
    const scaled = n - i0 >= 8 ? i0 : 0;

    if (scaled > 0) {
      ctx.fillStyle = '#eef0f4';
      ctx.fillRect(sx(d.tStatsStart), 0, w - sx(d.tStatsStart), h);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, w, h);
    ctx.clip();
    const stride = Math.max(1, Math.floor(n / (4 * w)));
    const bounds: string[] = [];
    for (const [values, colour] of [[d.series.cd, '#23272e'], [d.series.cl, '#2f68b2']] as const) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = scaled; i < n; i++) {
        if (!Number.isFinite(values[i])) continue;
        lo = Math.min(lo, values[i]);
        hi = Math.max(hi, values[i]);
      }
      if (!Number.isFinite(lo)) {
        bounds.push('');
        continue;
      }
      const pad = Math.max(1e-6, (hi - lo) * 0.12);
      const a = lo - pad;
      const b = hi + pad;
      bounds.push(`${coef(lo, 3)} … ${coef(hi, 3)}`);
      ctx.beginPath();
      for (let i = 0; i < n; i += stride) {
        const y = h - ((values[i] - a) / (b - a)) * h;
        if (i === 0) ctx.moveTo(sx(d.series.t[i]), y);
        else ctx.lineTo(sx(d.series.t[i]), y);
      }
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1.25 * dpr;
      ctx.stroke();
    }
    ctx.restore();
    this.traceCaption.textContent = T.historyText(bounds[0], bounds[1], scaled > 0);
  }
}
