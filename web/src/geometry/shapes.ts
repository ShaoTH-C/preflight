// has to agree with wakelab/geometry.py

import type { Body } from '@contract';
import { refKind } from '@contract';

// a positive angle pitches the nose up
function rotate(dx: number, dy: number, angleDeg: number): [number, number] {
  if (angleDeg === 0) return [dx, dy];
  const a = (angleDeg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [c * dx - s * dy, s * dx + c * dy];
}

export function naca4(code: string, n = 200): number[][] {
  if (!/^\d{4}$/.test(code)) throw new Error(`not a 4-digit NACA code: ${code}`);
  const m = Number(code[0]) / 100;
  const p = Number(code[1]) / 10;
  const t = Number(code.slice(2)) / 100;

  const upper: number[][] = [];
  const lower: number[][] = [];
  for (let k = 0; k < n; k++) {
    const beta = (Math.PI * k) / (n - 1);
    const x = 0.5 * (1 - Math.cos(beta));
    let yt = 5 * t * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x
      + 0.2843 * x ** 3 - 0.1036 * x ** 4);
    if (k === n - 1) yt = 0;

    let yc = 0;
    let dyc = 0;
    if (m !== 0 && p !== 0) {
      if (x < p) {
        yc = (m / (p * p)) * (2 * p * x - x * x);
        dyc = ((2 * m) / (p * p)) * (p - x);
      } else {
        yc = (m / (1 - p) ** 2) * (1 - 2 * p + 2 * p * x - x * x);
        dyc = ((2 * m) / (1 - p) ** 2) * (p - x);
      }
    }
    const th = Math.atan(dyc);
    upper.push([x - yt * Math.sin(th), yc + yt * Math.cos(th)]);
    lower.push([x + yt * Math.sin(th), yc - yt * Math.cos(th)]);
  }
  return [...upper.reverse(), ...lower.slice(1)];
}

export function contour(body: Body): number[][] | null {
  if (body.kind === 'naca') return naca4(body.naca ?? '0012').map(([x, y]) => [x - 0.5, y]);
  if (body.kind === 'polygon') {
    if (!body.points?.length) throw new Error('polygon body needs points');
    return body.points;
  }
  return null;
}

// polygon distance by Inigo Quilez, https://iquilezles.org/articles/distfunctions2d/
function polygonSdf(px: number, py: number, poly: number[][]): number {
  let d2 = (px - poly[0][0]) ** 2 + (py - poly[0][1]) ** 2;
  let sign = 1;
  for (let i = 0; i < poly.length; i++) {
    const j = (i + 1) % poly.length;
    const ex = poly[j][0] - poly[i][0];
    const ey = poly[j][1] - poly[i][1];
    const wx = px - poly[i][0];
    const wy = py - poly[i][1];
    const ee = ex * ex + ey * ey;
    const t = ee > 0 ? Math.min(1, Math.max(0, (wx * ex + wy * ey) / ee)) : 0;
    const bx = wx - ex * t;
    const by = wy - ey * t;
    d2 = Math.min(d2, bx * bx + by * by);

    const c1 = py >= poly[i][1];
    const c2 = py < poly[j][1];
    const c3 = ex * wy > ey * wx;
    if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) sign = -sign;
  }
  return sign * Math.sqrt(d2);
}

export function sdf(body: Body, x: number, y: number, poly?: number[][] | null): number {
  const [rx, ry] = rotate(x - body.x, y - body.y, body.angle_deg);
  const dx = rx / body.d;
  const dy = ry / body.d;

  if (body.kind === 'circle') return (Math.hypot(dx, dy) - 0.5) * body.d;
  if (body.kind === 'square') {
    const qx = Math.abs(dx) - 0.5;
    const qy = Math.abs(dy) - 0.5;
    const outside = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
    const inside = Math.min(Math.max(qx, qy), 0);
    return (outside + inside) * body.d;
  }
  return polygonSdf(dx, dy, poly ?? contour(body)!) * body.d;
}

export function volumeFraction(
  body: Body, xs: Float64Array | number[], ys: Float64Array | number[], h: number,
): Float32Array {
  const poly = contour(body);
  const out = new Float32Array(xs.length * ys.length);
  for (let i = 0; i < xs.length; i++) {
    for (let j = 0; j < ys.length; j++) {
      const phi = sdf(body, xs[i], ys[j], poly);
      out[i * ys.length + j] = Math.min(1, Math.max(0, 0.5 - phi / h));
    }
  }
  return out;
}

export function nominalArea(body: Body): number {
  if (body.kind === 'circle') return Math.PI * (body.d / 2) ** 2;
  if (body.kind === 'square') return body.d * body.d;
  const poly = contour(body)!;
  let s = 0;
  for (let i = 0; i < poly.length; i++) {
    const j = (i + 1) % poly.length;
    s += poly[i][0] * poly[j][1] - poly[i][1] * poly[j][0];
  }
  return (Math.abs(s) / 2) * body.d * body.d;
}

export function referenceLength(body: Body): number {
  return refKind(body) === 'chord' ? body.d : frontalHeight(body);
}

export function frontalHeight(body: Body): number {
  if (body.kind === 'circle') return body.d;
  if (body.kind === 'square') {
    const a = (body.angle_deg * Math.PI) / 180;
    return body.d * (Math.abs(Math.cos(a)) + Math.abs(Math.sin(a)));
  }
  const poly = contour(body)!;
  let lo = Infinity;
  let hi = -Infinity;
  for (const [px, py] of poly) {
    const [, wy] = rotate(px, py, -body.angle_deg);
    lo = Math.min(lo, wy);
    hi = Math.max(hi, wy);
  }
  return (hi - lo) * body.d;
}

export function axis(n: number, h: number, staggered: boolean): Float64Array {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = staggered ? i * h : (i + 0.5) * h;
  return out;
}
