import type { Body, CaseSpec } from '@contract';
import { cellSize } from '@contract';
import { contour } from '../geometry/shapes';
import type { FieldName } from './controls';

type Stop = [number, number, number, number];

const DIVERGING: Record<'light' | 'dark', Stop[]> = {
  light: [
    [-1, 26, 71, 148], [-0.45, 106, 158, 220], [0, 247, 247, 249],
    [0.45, 226, 128, 88], [1, 152, 26, 22],
  ],
  dark: [
    [-1, 96, 168, 255], [-0.45, 42, 92, 156], [0, 17, 20, 26],
    [0.45, 152, 72, 42], [1, 255, 138, 88],
  ],
};

const SEQUENTIAL: Record<'light' | 'dark', Stop[]> = {
  light: [
    [0, 250, 250, 252], [0.3, 152, 194, 232], [0.62, 46, 104, 178], [1, 16, 28, 66],
  ],
  dark: [
    [0, 12, 15, 20], [0.3, 26, 82, 108], [0.62, 52, 158, 142], [1, 198, 214, 152],
  ],
};

const BODY_FILL: Record<'light' | 'dark', [number, number, number]> = {
  light: [58, 64, 74],
  dark: [126, 136, 150],
};

const OUTLINE = { light: '#0f1216', dark: '#dfe4ec' };

function ramp(stops: Stop[], t: number): [number, number, number] {
  if (t <= stops[0][0]) return [stops[0][1], stops[0][2], stops[0][3]];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const a = stops[i - 1];
      const b = stops[i];
      const f = (t - a[0]) / (b[0] - a[0]);
      return [
        a[1] + f * (b[1] - a[1]),
        a[2] + f * (b[2] - a[2]),
        a[3] + f * (b[3] - a[3]),
      ];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

function gradientCss(stops: Stop[], lo: number, hi: number): string {
  const parts = stops.map((s) => {
    const pct = (((s[0] - lo) / (hi - lo)) * 100).toFixed(1);
    return `rgb(${s[1]} ${s[2]} ${s[3]}) ${pct}%`;
  });
  return `linear-gradient(90deg, ${parts.join(', ')})`;
}

function outlinePoints(body: Body): [number, number][] {
  const local: number[][] = contour(body)
    ?? (body.kind === 'circle'
      ? Array.from({ length: 72 }, (_, k) => {
        const a = (2 * Math.PI * k) / 72;
        return [0.5 * Math.cos(a), 0.5 * Math.sin(a)];
      })
      : [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]);

  const a = (body.angle_deg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  return local.map(([px, py]) => [
    body.x + body.d * (c * px - s * py),
    body.y + body.d * (s * px + c * py),
  ]);
}

interface Rect { x: number; y: number; w: number; h: number }

export class FieldView {
  private ctx: CanvasRenderingContext2D;
  private off = document.createElement('canvas');
  private offCtx: CanvasRenderingContext2D;
  private image: ImageData | null = null;
  private cell = new Float32Array(0);
  private chi = new Float32Array(0);
  private spec: CaseSpec | null = null;
  private ranges = new Map<FieldName, number>();
  private dark = matchMedia('(prefers-color-scheme: dark)');

  constructor(private canvas: HTMLCanvasElement, private legend: HTMLElement) {
    this.ctx = canvas.getContext('2d')!;
    this.offCtx = this.off.getContext('2d', { willReadFrequently: true })!;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.dark.addEventListener('change', () => this.repaint());
    this.resize();
  }

  private theme(): 'light' | 'dark' {
    return this.dark.matches ? 'dark' : 'light';
  }

  private resize() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width === w && this.canvas.height === h) return;
    this.canvas.width = w;
    this.canvas.height = h;
    this.repaint();
  }

  setSpec(spec: CaseSpec, chiCentre: Float32Array) {
    const { nx, ny } = spec.domain;
    this.spec = spec;
    this.chi = chiCentre;
    this.cell = new Float32Array(nx * ny);
    this.off.width = nx;
    this.off.height = ny;
    this.image = this.offCtx.createImageData(nx, ny);
    this.ranges.clear();
    this.clear();
  }

  clear() {
    const { width, height } = this.canvas;
    this.ctx.clearRect(0, 0, width, height);
    if (this.spec) this.strokeBody();
  }

  private repaint() {
    if (this.image) this.blit();
    else this.clear();
  }

  private viewport(): Rect {
    const { width, height } = this.canvas;
    const dom = this.spec!.domain;
    const aspect = dom.lx / dom.ly;
    let w = width;
    let h = width / aspect;
    if (h > height) {
      h = height;
      w = height * aspect;
    }
    return { x: (width - w) / 2, y: (height - h) / 2, w, h };
  }

  draw(u: Float32Array, v: Float32Array, p: Float32Array, field: FieldName) {
    if (!this.spec || !this.image) return;
    const { nx, ny } = this.spec.domain;
    const h = cellSize(this.spec);
    const out = this.cell;

    if (field === 'pressure') {
      out.set(p.subarray(0, nx * ny));
    } else if (field === 'speed') {
      for (let i = 0; i < nx; i++) {
        for (let j = 0; j < ny; j++) {
          const uc = 0.5 * (u[i * ny + j] + u[(i + 1) * ny + j]);
          const vc = 0.5 * (v[i * (ny + 1) + j] + v[i * (ny + 1) + j + 1]);
          out[i * ny + j] = Math.hypot(uc, vc);
        }
      }
    } else {
      for (let i = 0; i < nx; i++) {
        for (let j = 0; j < ny; j++) {
          let sum = 0;
          for (let ci = i; ci <= i + 1; ci++) {
            for (let cj = j; cj <= j + 1; cj++) {
              if (ci === 0 || ci === nx || cj === 0 || cj === ny) continue;
              sum += (v[ci * (ny + 1) + cj] - v[(ci - 1) * (ny + 1) + cj]) / h
                - (u[ci * ny + cj] - u[ci * ny + cj - 1]) / h;
            }
          }
          out[i * ny + j] = sum / 4;
        }
      }
    }

    const signed = field !== 'speed';
    const range = this.range(field, out, signed);
    const stops = (signed ? DIVERGING : SEQUENTIAL)[this.theme()];
    const solid = BODY_FILL[this.theme()];
    const px = this.image.data;

    for (let j = 0; j < ny; j++) {
      const rowBase = (ny - 1 - j) * nx * 4;
      for (let i = 0; i < nx; i++) {
        const k = rowBase + i * 4;
        if (this.chi[i * ny + j] > 0.5) {
          px[k] = solid[0];
          px[k + 1] = solid[1];
          px[k + 2] = solid[2];
          px[k + 3] = 255;
          continue;
        }
        const value = out[i * ny + j];
        const t = signed
          ? Math.max(-1, Math.min(1, value / range))
          : Math.max(0, Math.min(1, value / range));
        const [r, g, b] = ramp(stops, t);
        px[k] = r;
        px[k + 1] = g;
        px[k + 2] = b;
        px[k + 3] = 255;
      }
    }

    this.blit();
    this.paintLegend(field, stops, range, signed);
  }

  private range(field: FieldName, out: Float32Array, signed: boolean): number {
    const stride = Math.max(1, Math.floor(out.length / 4000));
    const sample: number[] = [];
    for (let k = 0; k < out.length; k += stride) {
      if (this.chi[k] > 0.5) continue;
      sample.push(signed ? Math.abs(out[k]) : out[k]);
    }
    if (sample.length === 0) return 1;
    sample.sort((a, b) => a - b);
    const p = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.995))];
    const target = Math.max(p, 1e-6);
    const prev = this.ranges.get(field);
    const next = prev === undefined ? target : prev * 0.85 + target * 0.15;
    this.ranges.set(field, next);
    return next;
  }

  private blit() {
    if (!this.image || !this.spec) return;
    this.offCtx.putImageData(this.image, 0, 0);
    const { width, height } = this.canvas;
    const r = this.viewport();
    this.ctx.clearRect(0, 0, width, height);
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = 'high';
    this.ctx.drawImage(this.off, r.x, r.y, r.w, r.h);
    this.strokeBody();
    this.scaleBar();
  }

  private strokeBody() {
    const spec = this.spec;
    if (!spec?.body) return;
    const r = this.viewport();
    const dom = spec.domain;
    const sx = (x: number) => r.x + (x / dom.lx) * r.w;
    const sy = (y: number) => r.y + (1 - y / dom.ly) * r.h;

    const pts = outlinePoints(spec.body);
    const ctx = this.ctx;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(sx(pts[0][0]), sy(pts[0][1]));
    for (const [x, y] of pts.slice(1)) ctx.lineTo(sx(x), sy(y));
    ctx.closePath();
    ctx.lineWidth = Math.max(1, devicePixelRatio || 1);
    ctx.strokeStyle = OUTLINE[this.theme()];
    ctx.stroke();
    ctx.restore();
  }

  private scaleBar() {
    const spec = this.spec!;
    const r = this.viewport();
    const len = (5 / spec.domain.lx) * r.w;
    const ctx = this.ctx;
    const pad = 10 * Math.min(2, devicePixelRatio || 1);
    const y = r.y + r.h - pad;
    ctx.save();
    ctx.strokeStyle = OUTLINE[this.theme()];
    ctx.fillStyle = OUTLINE[this.theme()];
    ctx.globalAlpha = 0.65;
    ctx.lineWidth = Math.max(1, devicePixelRatio || 1);
    ctx.beginPath();
    ctx.moveTo(r.x + pad, y);
    ctx.lineTo(r.x + pad + len, y);
    ctx.stroke();
    ctx.font = `${11 * Math.min(2, devicePixelRatio || 1)}px ui-monospace, monospace`;
    ctx.textBaseline = 'bottom';
    ctx.fillText('5 d', r.x + pad, y - 3);
    ctx.restore();
  }

  private paintLegend(field: FieldName, stops: Stop[], range: number, signed: boolean) {
    const unit = { vorticity: 'u∞/d', speed: 'u∞', pressure: 'u∞²' }[field];
    const lo = signed ? -range : 0;
    const digits = range < 0.1 ? 4 : range < 10 ? 3 : 2;
    this.legend.replaceChildren();
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = field;
    const low = document.createElement('span');
    low.textContent = lo.toFixed(digits);
    const bar = document.createElement('span');
    bar.className = 'bar';
    bar.style.background = gradientCss(stops, signed ? -1 : 0, 1);
    const high = document.createElement('span');
    high.textContent = `+${range.toFixed(digits)}`;
    const suffix = document.createElement('span');
    suffix.textContent = unit;
    this.legend.append(name, low, bar, high, suffix);
  }
}
