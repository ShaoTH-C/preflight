import type { CaseSpec } from '@contract';
import { cellSize } from '@contract';
import { contour } from '../geometry/shapes';
import type { Camera, Chi, SolverHandles, Stats } from '../solver/render';
import { FieldRenderer } from '../solver/render';
import type { FieldName } from './controls';

const BAR_MIN_PX = 70;
const BAR_MAX_PX = 220;
const NICE_LENGTHS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];

const UNIT: Record<FieldName, string> = {
  vorticity: 'u∞/d', speed: 'u∞', pressure: 'u∞²',
};

const VIEW_CHORDS = 8;
const MIN_THIN_PX = 20;
const BODY_FROM_LEFT = 0.22;
const MARGIN = 0.5;
const UNREADABLE_PX = 3;

export class FieldView {
  private renderer: FieldRenderer | null = null;
  private spec: CaseSpec | null = null;
  private cam: Camera = { x: 0, y: 0, scale: 1 };
  private fitScale = 1;
  private field: FieldName = 'vorticity';
  private range = 0;
  private dragging: { px: number; py: number } | null = null;

  constructor(private canvas: HTMLCanvasElement, private legend: HTMLElement) {
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.bindInput();
    this.resize();
  }

  private dpr() {
    return Math.min(2, devicePixelRatio || 1);
  }

  private resize() {
    const dpr = this.dpr();
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width === w && this.canvas.height === h) return;
    const wasFitted = this.spec !== null && Math.abs(this.cam.scale - this.fitScale) < 1e-9;
    this.canvas.width = w;
    this.canvas.height = h;
    if (this.spec) {
      this.computeFit();
      if (wasFitted) this.reset();
    }
    this.draw(this.field);
  }

  private bodySpan(): { thin: number; long: number } {
    const b = this.spec!.body!;
    const poly = contour(b);
    if (!poly) return { thin: b.d, long: b.d };
    let xlo = Infinity;
    let xhi = -Infinity;
    let ylo = Infinity;
    let yhi = -Infinity;
    for (const [px, py] of poly) {
      xlo = Math.min(xlo, px);
      xhi = Math.max(xhi, px);
      ylo = Math.min(ylo, py);
      yhi = Math.max(yhi, py);
    }
    const a = (xhi - xlo) * b.d;
    const c = (yhi - ylo) * b.d;
    return { thin: Math.min(a, c), long: Math.max(a, c) };
  }

  private frame() {
    const b = this.spec!.body!;
    const box = { x0: b.x - b.d, x1: b.x + b.d, y0: b.y - b.d, y1: b.y + b.d };
    for (const k of this.spec!.disks ?? []) {
      const r = 0.5 * (k.span + k.thickness);
      box.x0 = Math.min(box.x0, k.x - r);
      box.x1 = Math.max(box.x1, k.x + r);
      box.y0 = Math.min(box.y0, k.y - r);
      box.y1 = Math.max(box.y1, k.y + r);
    }
    return box;
  }

  private wholeScale() {
    const dom = this.spec!.domain;
    return Math.min(this.canvas.width / dom.lx, this.canvas.height / dom.ly);
  }

  private computeFit() {
    const dom = this.spec!.domain;
    const { thin } = this.bodySpan();
    const d = this.spec!.body!.d;
    const floor = MIN_THIN_PX * this.dpr();
    const box = this.frame();
    const width = Math.min(dom.lx, Math.max(VIEW_CHORDS * d, box.x1 - box.x0 + 2 * MARGIN));
    let scale = this.canvas.width / width;
    if (this.spec!.disks?.length) {
      scale = Math.min(scale, this.canvas.height / (box.y1 - box.y0 + 2 * MARGIN));
    }
    if (thin * scale < floor) scale = floor / thin;
    this.fitScale = scale;
  }

  reset() {
    if (!this.spec) return;
    const body = this.spec.body!;
    this.computeFit();
    const s = this.fitScale;
    const visible = this.canvas.width / s;
    let x = body.x - visible * BODY_FROM_LEFT;
    let y = body.y - this.canvas.height / s / 2;
    if (this.spec.disks?.length) {
      const box = this.frame();
      x = Math.min(x, box.x0 - MARGIN);
      y = 0.5 * (box.y0 + box.y1) - this.canvas.height / s / 2;
    }
    this.cam = { scale: s, x, y };
  }

  private at(clientX: number, clientY: number) {
    const rect = this.canvas.getBoundingClientRect();
    const px = (clientX - rect.left) * this.dpr();
    const py = (clientY - rect.top) * this.dpr();
    return {
      px,
      py,
      wx: this.cam.x + px / this.cam.scale,
      wy: this.cam.y + (this.canvas.height - py) / this.cam.scale,
    };
  }

  private bindInput() {
    this.canvas.addEventListener('wheel', (e) => {
      if (!this.spec) return;
      e.preventDefault();
      const { px, py, wx, wy } = this.at(e.clientX, e.clientY);
      const factor = Math.exp(-e.deltaY * 0.0015);
      const lower = Math.min(this.fitScale * 0.25, this.wholeScale());
      const next = Math.min(this.fitScale * 400,
        Math.max(lower, this.cam.scale * factor));
      // keep the point under the cursor in place
      this.cam = {
        scale: next,
        x: wx - px / next,
        y: wy - (this.canvas.height - py) / next,
      };
      this.draw(this.field);
    }, { passive: false });

    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.spec) return;
      this.canvas.setPointerCapture(e.pointerId);
      this.dragging = { px: e.clientX, py: e.clientY };
      this.canvas.style.cursor = 'grabbing';
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
      const dpr = this.dpr();
      this.cam.x -= ((e.clientX - this.dragging.px) * dpr) / this.cam.scale;
      this.cam.y += ((e.clientY - this.dragging.py) * dpr) / this.cam.scale;
      this.dragging = { px: e.clientX, py: e.clientY };
      this.draw(this.field);
    });
    const release = (e: PointerEvent) => {
      if (!this.dragging) return;
      this.dragging = null;
      this.canvas.style.cursor = '';
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
    };
    this.canvas.addEventListener('pointerup', release);
    this.canvas.addEventListener('pointercancel', release);
    this.canvas.addEventListener('dblclick', () => {
      this.reset();
      this.draw(this.field);
    });
  }

  setSpec(spec: CaseSpec, handles: SolverHandles, chi: Chi) {
    this.renderer?.destroy();
    this.spec = spec;
    this.range = 0;
    this.renderer = new FieldRenderer(this.canvas, handles, spec, chi);
    this.reset();
  }

  clear() {
    this.renderer?.destroy();
    this.renderer = null;
    this.spec = null;
  }

  private bar(): { px: number; label: string } {
    for (const d of NICE_LENGTHS) {
      const px = d * this.cam.scale;
      if (px >= BAR_MIN_PX && px <= BAR_MAX_PX) return { px, label: `${d} d` };
    }
    return { px: 0, label: '' };
  }

  draw(field: FieldName) {
    this.field = field;
    if (!this.renderer || !this.spec) return;
    const bar = this.bar();
    this.renderer.draw(field, this.cam, bar.px);
    this.paintLegend(field, bar.label);
  }

  async readStats(): Promise<Stats | null> {
    const s = (await this.renderer?.readStats()) ?? null;
    if (s && this.spec) {
      this.range = s.range;
      this.paintLegend(this.field, this.bar().label);
    }
    return s;
  }

  private paintLegend(field: FieldName, barLabel: string) {
    const signed = field !== 'speed';
    const r = this.range;
    const scale = r > 0
      ? `${signed ? (-r).toFixed(4) : '0.0000'} to ${r.toFixed(4)} ${UNIT[field]}`
      : 'not measured yet';
    const cellsPerPx = this.dpr() / (this.cam.scale * cellSize(this.spec!));
    const density = cellsPerPx >= 1
      ? `${cellsPerPx.toFixed(1)} cells per pixel`
      : `${(1 / cellsPerPx).toFixed(1)} pixels per cell`;

    const { thin, long } = this.bodySpan();
    const toPx = (v: number) => (v * this.cam.scale) / this.dpr();
    const thinPx = toPx(thin);
    const size = `body ${Math.round(toPx(long))} x ${Math.round(thinPx)} px`;

    this.legend.textContent = [
      `${field}: ${scale}`,
      `zoom ${(this.cam.scale / this.fitScale).toFixed(2)}x`,
      density,
      barLabel ? `rule = ${barLabel}` : '',
      thinPx < UNREADABLE_PX
        ? `${size}, too few across to show a shape at this zoom`
        : size,
    ].filter(Boolean).join(', ');
  }
}
