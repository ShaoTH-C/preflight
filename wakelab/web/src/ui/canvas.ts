import type { Body, CaseSpec, Disk } from '@contract';
import { bodies } from '@contract';
import { contour, sdf } from '../geometry/shapes';
import type { Camera, Chi, SolverHandles, Stats } from '../solver/render';
import { FieldRenderer, VORTICITY_SPAN } from '../solver/render';
import type { FieldName } from './controls';
import { T } from './text';

const BAR_MIN_PX = 70;
const BAR_MAX_PX = 220;
const NICE_LENGTHS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];

const UNIT: Record<FieldName, string> = {
  vorticity: 'U/d', speed: 'U', pressure: 'U²',
};

// body lengths, room for three or four vortices
const VIEW_CHORDS = 18;
const MIN_BODY_PX = 34;
const MIN_THIN_PX = 14;
const BODY_FROM_LEFT = 0.16;
const MARGIN = 0.5;
const UNREADABLE_PX = 3;

const GRAB_PX = 10;

// same step as the x and y sliders
const SNAP = 0.25;

export interface DragTarget {
  kind: 'body' | 'disk';
  index: number;
}

function discBox(k: Disk, wx: number, wy: number): number {
  const a = (k.angle_deg * Math.PI) / 180;
  const ca = Math.cos(a);
  const sa = Math.sin(a);
  const dx = wx - k.x;
  const dy = wy - k.y;
  const qx = Math.abs(ca * dx + sa * dy) - 0.5 * k.thickness;
  const qy = Math.abs(ca * dy - sa * dx) - 0.5 * k.span;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
}

function outline(body: Body): number[][] {
  const poly = contour(body);
  if (poly) return poly;
  if (body.kind === 'square') return [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
  const out: number[][] = [];
  for (let k = 0; k < 64; k++) {
    const th = (2 * Math.PI * k) / 64;
    out.push([0.5 * Math.cos(th), 0.5 * Math.sin(th)]);
  }
  return out;
}

export class FieldView {
  private renderer: FieldRenderer | null = null;
  private spec: CaseSpec | null = null;
  private cam: Camera = { x: 0, y: 0, scale: 1 };
  private fitScale = 1;
  private field: FieldName = 'vorticity';
  private range = 0;
  private dragging: { px: number; py: number } | null = null;
  // cached, hit testing runs on every pointer move
  private polys: (number[][] | null)[] = [];
  private hover: DragTarget | null = null;
  private moving: {
    target: DragTarget; grabX: number; grabY: number;
    x: number; y: number; fromX: number; fromY: number;
  } | null = null;

  // on release only, each call rebuilds the solver
  onMove: (target: DragTarget, x: number, y: number) => void = () => {};

  constructor(
    private canvas: HTMLCanvasElement,
    private ghost: HTMLCanvasElement,
    private legend: HTMLElement,
  ) {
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
    this.ghost.width = w;
    this.ghost.height = h;
    if (this.spec) {
      this.computeFit();
      if (wasFitted) this.reset();
    }
    this.draw(this.field);
  }

  private static extent(b: Body): { thin: number; long: number } {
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

  private bodySpan(): { thin: number; long: number } {
    let thin = Infinity;
    let long = 0;
    for (const b of bodies(this.spec!)) {
      const e = FieldView.extent(b);
      thin = Math.min(thin, e.thin);
      long = Math.max(long, e.long);
    }
    if (!Number.isFinite(thin)) {
      const span = this.spec!.disks?.[0]?.span ?? 1;
      return { thin: span, long: span };
    }
    return { thin, long };
  }

  private frame() {
    const box = { x0: Infinity, x1: -Infinity, y0: Infinity, y1: -Infinity };
    const cover = (x: number, y: number, r: number) => {
      box.x0 = Math.min(box.x0, x - r);
      box.x1 = Math.max(box.x1, x + r);
      box.y0 = Math.min(box.y0, y - r);
      box.y1 = Math.max(box.y1, y + r);
    };
    for (const b of bodies(this.spec!)) cover(b.x, b.y, b.d);
    for (const k of this.spec!.disks ?? []) cover(k.x, k.y, 0.5 * (k.span + k.thickness));
    return box;
  }

  private scattered(): boolean {
    return bodies(this.spec!).length > 1 || (this.spec!.disks?.length ?? 0) > 0;
  }

  private wholeScale() {
    const dom = this.spec!.domain;
    return Math.min(this.canvas.width / dom.lx, this.canvas.height / dom.ly);
  }

  private computeFit() {
    const dom = this.spec!.domain;
    const { thin } = this.bodySpan();
    const d = this.spec!.body?.d ?? this.spec!.disks?.[0]?.span ?? 1;
    const floor = MIN_THIN_PX * this.dpr();
    const box = this.frame();
    const chords = Math.min(VIEW_CHORDS, this.canvas.width / this.dpr() / MIN_BODY_PX);
    const width = Math.min(dom.lx, Math.max(chords * d, box.x1 - box.x0 + 2 * MARGIN));
    let scale = this.canvas.width / width;
    if (this.scattered()) {
      scale = Math.min(scale, this.canvas.height / (box.y1 - box.y0 + 2 * MARGIN));
    }
    // zooming to a thin shape would push the others out
    if (!this.scattered() && thin * scale < floor) scale = floor / thin;
    this.fitScale = scale;
  }

  reset() {
    if (!this.spec) return;
    const box = this.frame();
    this.computeFit();
    const s = this.fitScale;
    const visible = this.canvas.width / s;
    const first = this.spec.body ?? { x: box.x0 + MARGIN, y: 0.5 * (box.y0 + box.y1) };
    let x = first.x - visible * BODY_FROM_LEFT;
    let y = first.y - this.canvas.height / s / 2;
    if (this.scattered()) {
      x = Math.min(x, box.x0 - MARGIN);
      y = 0.5 * (box.y0 + box.y1) - this.canvas.height / s / 2;
    }
    x = Math.max(0, Math.min(x, this.spec.domain.lx - visible));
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

    // A finger on a body moves it, anywhere else scrolls the page
    this.canvas.addEventListener('touchstart', (e) => {
      const { wx, wy } = this.at(e.touches[0].clientX, e.touches[0].clientY);
      if (this.pick(wx, wy)) e.preventDefault();
    }, { passive: false });

    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.spec) return;
      this.canvas.setPointerCapture(e.pointerId);
      const { wx, wy } = this.at(e.clientX, e.clientY);
      const hit = this.pick(wx, wy);
      if (hit) {
        const at = this.positionOf(hit);
        this.moving = {
          target: hit, grabX: at.x - wx, grabY: at.y - wy, ...at, fromX: at.x, fromY: at.y,
        };
        this.canvas.style.cursor = 'grabbing';
        this.paintGhost();
        this.paintLegend(this.field, this.bar().label);
        return;
      }
      this.dragging = { px: e.clientX, py: e.clientY };
      this.canvas.style.cursor = 'grabbing';
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (this.moving) {
        const dom = this.spec!.domain;
        const { wx, wy } = this.at(e.clientX, e.clientY);
        const snap = (v: number, hi: number) =>
          Math.min(hi, Math.max(0, Math.round(v / SNAP) * SNAP));
        this.moving.x = snap(wx + this.moving.grabX, dom.lx);
        this.moving.y = snap(wy + this.moving.grabY, dom.ly);
        this.paintGhost();
        this.paintLegend(this.field, this.bar().label);
        return;
      }
      if (this.dragging) {
        const dpr = this.dpr();
        this.cam.x -= ((e.clientX - this.dragging.px) * dpr) / this.cam.scale;
        this.cam.y += ((e.clientY - this.dragging.py) * dpr) / this.cam.scale;
        this.dragging = { px: e.clientX, py: e.clientY };
        this.draw(this.field);
        return;
      }
      if (!this.spec) return;
      const { wx, wy } = this.at(e.clientX, e.clientY);
      const over = this.pick(wx, wy);
      this.canvas.style.cursor = over ? 'grab' : '';
      if ((over?.kind !== this.hover?.kind) || (over?.index !== this.hover?.index)) {
        this.hover = over;
        this.paintGhost();
      }
    });
    this.canvas.addEventListener('pointerleave', () => {
      if (this.moving || !this.hover) return;
      this.hover = null;
      this.paintGhost();
    });
    const release = (e: PointerEvent) => {
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
      this.canvas.style.cursor = '';
      const m = this.moving;
      if (m) {
        this.moving = null;
        this.paintGhost();
        this.paintLegend(this.field, this.bar().label);
        // a plain click must not restart the flow
        if (m.x !== m.fromX || m.y !== m.fromY) this.onMove(m.target, m.x, m.y);
        return;
      }
      if (!this.dragging) return;
      this.dragging = null;
    };
    this.canvas.addEventListener('pointerup', release);
    this.canvas.addEventListener('pointercancel', release);
    this.canvas.addEventListener('dblclick', () => {
      this.reset();
      this.draw(this.field);
    });
  }

  private pick(wx: number, wy: number): DragTarget | null {
    if (!this.spec) return null;
    let best: DragTarget | null = null;
    let near = (GRAB_PX * this.dpr()) / this.cam.scale;
    bodies(this.spec).forEach((b, index) => {
      const phi = sdf(b, wx, wy, this.polys[index]);
      if (phi < near) {
        near = phi;
        best = { kind: 'body', index };
      }
    });
    (this.spec.disks ?? []).forEach((k, index) => {
      const phi = discBox(k, wx, wy);
      if (phi < near) {
        near = phi;
        best = { kind: 'disk', index };
      }
    });
    return best;
  }

  private positionOf(t: DragTarget): { x: number; y: number } {
    const item = t.kind === 'body' ? bodies(this.spec!)[t.index] : this.spec!.disks![t.index];
    return { x: item.x, y: item.y };
  }

  private toScreen(wx: number, wy: number): [number, number] {
    return [
      (wx - this.cam.x) * this.cam.scale,
      this.canvas.height - (wy - this.cam.y) * this.cam.scale,
    ];
  }

  private paintGhost() {
    const ctx = this.ghost.getContext('2d')!;
    ctx.clearRect(0, 0, this.ghost.width, this.ghost.height);
    if (!this.spec) return;
    const dpr = this.dpr();
    if (this.hover && !this.moving) {
      const at = this.positionOf(this.hover);
      this.strokeItem(ctx, this.hover, at.x, at.y, '#aaa', dpr);
    }
    if (this.moving) {
      this.strokeItem(ctx, this.moving.target, this.moving.x, this.moving.y, '#06c', 1.5 * dpr);
    }
  }

  private strokeItem(
    ctx: CanvasRenderingContext2D, t: DragTarget, x: number, y: number,
    colour: string, width: number,
  ) {
    ctx.save();
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.beginPath();
    if (t.kind === 'body') {
      const b = bodies(this.spec!)[t.index];
      const a = (-b.angle_deg * Math.PI) / 180; // body frame to world
      const c = Math.cos(a);
      const s = Math.sin(a);
      outline(b).forEach(([ox, oy], i) => {
        const [px, py] = this.toScreen(
          x + b.d * (c * ox - s * oy), y + b.d * (s * ox + c * oy),
        );
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
    } else {
      const k = this.spec!.disks![t.index];
      const a = (k.angle_deg * Math.PI) / 180;
      const c = Math.cos(a);
      const s = Math.sin(a);
      const hx = 0.5 * k.thickness;
      const hy = 0.5 * k.span;
      ([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]] as [number, number][])
        .forEach(([ax, lat], i) => {
          const [px, py] = this.toScreen(x + c * ax - s * lat, y + s * ax + c * lat);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
    }
    ctx.closePath();
    ctx.stroke();
    ctx.restore();
  }

  setSpec(spec: CaseSpec, handles: SolverHandles, chi: Chi) {
    this.renderer?.destroy();
    this.spec = spec;
    this.range = 0;
    this.polys = bodies(spec).map(contour);
    // indices into the old spec
    this.moving = null;
    this.hover = null;
    this.renderer = new FieldRenderer(this.canvas, handles, spec, chi);
    this.reset();
    this.paintGhost();
  }

  clear() {
    this.renderer?.destroy();
    this.renderer = null;
    this.spec = null;
    this.polys = [];
    this.paintGhost();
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
    const m = this.moving;
    if (m) {
      const k = m.target.index + 1;
      this.legend.textContent = T.moving(m.target.kind === 'body' ? T.body(k) : T.disc(k),
        m.x, m.y);
      return;
    }
    const r = this.range * (field === 'vorticity' ? VORTICITY_SPAN : 1);
    const known = r >= 0.05;
    const lo = field === 'speed' ? '0' : (-r).toFixed(1);
    const ramp = document.createElement('span');
    ramp.className = field === 'speed' ? 'ramp one' : 'ramp';
    const rest = [
      `${known ? r.toFixed(1) : ''} ${UNIT[field]}`,
      barLabel ? T.bar(barLabel) : '',
      (this.bodySpan().thin * this.cam.scale) / this.dpr() < UNREADABLE_PX ? T.tooThin : '',
    ].filter(Boolean).join(T.comma);
    this.legend.replaceChildren(`${T.field[field]} ${known ? lo : ''}`, ramp, rest);
  }
}
