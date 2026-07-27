import type { CaseSpec } from '@contract';
import { cellSize } from '@contract';
import type { Camera, Chi, SolverHandles, Stats } from '../solver/render';
import { FieldRenderer } from '../solver/render';
import type { FieldName } from './controls';

const BAR_MIN_PX = 70;
const BAR_MAX_PX = 220;
const NICE_LENGTHS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];

const UNIT: Record<FieldName, string> = {
  vorticity: 'u∞/d', speed: 'u∞', pressure: 'u∞²',
};

function span(text: string, cls?: string) {
  const s = document.createElement('span');
  if (cls) s.className = cls;
  s.textContent = text;
  return s;
}

export class FieldView {
  private renderer: FieldRenderer | null = null;
  private spec: CaseSpec | null = null;
  private cam: Camera = { x: 0, y: 0, scale: 1 };
  private fitScale = 1;
  private dark = matchMedia('(prefers-color-scheme: dark)');
  private field: FieldName = 'vorticity';
  private range = 0;
  private dragging: { px: number; py: number } | null = null;

  constructor(private canvas: HTMLCanvasElement, private legend: HTMLElement) {
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.dark.addEventListener('change', () => this.draw(this.field));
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

  private computeFit() {
    const dom = this.spec!.domain;
    this.fitScale = Math.min(this.canvas.width / dom.lx, this.canvas.height / dom.ly);
  }

  reset() {
    if (!this.spec) return;
    const dom = this.spec.domain;
    this.computeFit();
    this.cam = {
      scale: this.fitScale,
      x: -(this.canvas.width / this.fitScale - dom.lx) / 2,
      y: -(this.canvas.height / this.fitScale - dom.ly) / 2,
    };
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
      const next = Math.min(this.fitScale * 400,
        Math.max(this.fitScale * 0.25, this.cam.scale * factor));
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
    this.renderer.draw(field, this.cam, this.dark.matches, bar.px);
    this.paintLegend(field, bar.label);
  }

  async readStats(): Promise<Stats | null> {
    const s = (await this.renderer?.readStats()) ?? null;
    if (s) this.range = s.range;
    return s;
  }

  private paintLegend(field: FieldName, barLabel: string) {
    const signed = field !== 'speed';
    const r = this.range;
    const digits = r < 0.1 ? 4 : r < 10 ? 3 : 2;
    const cellsPerPx = this.dpr() / (this.cam.scale * cellSize(this.spec!));
    const density = cellsPerPx >= 1
      ? `${cellsPerPx.toFixed(1)} cells/px`
      : `${(1 / cellsPerPx).toFixed(1)} px/cell`;

    this.legend.replaceChildren(
      span(field, 'name'),
      span(r > 0 ? `${signed ? '-' + r.toFixed(digits) : '0'} … +${r.toFixed(digits)}` : '—'),
      span(UNIT[field]),
      span(`zoom ${(this.cam.scale / this.fitScale).toFixed(2)}x`),
      span(density),
      span(barLabel ? `bar ${barLabel}` : ''),
    );
  }
}
