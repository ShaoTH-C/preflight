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

function stations(n: number): number[] {
  const x = new Array<number>(n);
  for (let k = 0; k < n; k++) x[k] = 0.5 * (1 - Math.cos((Math.PI * k) / (n - 1)));
  return x;
}

function thickness(x: number[], t: number): number[] {
  const yt = x.map((v) => 5 * t * (0.2969 * Math.sqrt(v) - 0.126 * v - 0.3516 * v * v
    + 0.2843 * v ** 3 - 0.1036 * v ** 4));
  yt[yt.length - 1] = 0;
  return yt;
}

function surfaces(x: number[], yt: number[], yc: number[], dyc: number[]): number[][] {
  const upper: number[][] = [];
  const lower: number[][] = [];
  for (let k = 0; k < x.length; k++) {
    const th = Math.atan(dyc[k]);
    upper.push([x[k] - yt[k] * Math.sin(th), yc[k] + yt[k] * Math.cos(th)]);
    lower.push([x[k] + yt[k] * Math.sin(th), yc[k] - yt[k] * Math.cos(th)]);
  }
  return [...upper.reverse(), ...lower.slice(1)];
}

export function naca4(code: string, n = 200): number[][] {
  if (!/^\d{4}$/.test(code)) throw new Error(`not a 4-digit NACA code: ${code}`);
  const m = Number(code[0]) / 100;
  const p = Number(code[1]) / 10;
  const t = Number(code.slice(2)) / 100;
  if (t === 0) {
    throw new Error(`NACA ${code} has no thickness: the two surfaces coincide `
      + 'and the outline encloses nothing');
  }

  const x = stations(n);
  const yt = thickness(x, t);
  const yc = new Array<number>(n).fill(0);
  const dyc = new Array<number>(n).fill(0);
  if (m !== 0 && p !== 0) {
    for (let k = 0; k < n; k++) {
      const v = x[k];
      if (v < p) {
        yc[k] = (m / (p * p)) * (2 * p * v - v * v);
        dyc[k] = ((2 * m) / (p * p)) * (p - v);
      } else {
        yc[k] = (m / (1 - p) ** 2) * (1 - 2 * p + 2 * p * v - v * v);
        dyc[k] = ((2 * m) / (1 - p) ** 2) * (p - v);
      }
    }
  }
  return surfaces(x, yt, yc, dyc);
}

// NASA TM-4741 p.8
export const MEAN_LINES: Record<string, [number, number, number]> = {
  210: [0.05, 0.0580, 361.400],
  220: [0.10, 0.1260, 51.640],
  230: [0.15, 0.2025, 15.957],
  240: [0.20, 0.2900, 6.643],
  250: [0.25, 0.3910, 3.230],
  221: [0.10, 0.1300, 51.990],
  231: [0.15, 0.2170, 15.793],
  241: [0.20, 0.3180, 6.520],
  251: [0.25, 0.4410, 3.191],
};

export function naca5(code: string, n = 200): number[][] {
  if (!/^\d{5}$/.test(code)) throw new Error(`not a 5-digit NACA code: ${code}`);
  const line = MEAN_LINES[code.slice(0, 3)];
  if (!line) {
    throw new Error(`no published mean line ${code.slice(0, 3)}; `
      + `have ${Object.keys(MEAN_LINES).sort().join(' ')}`);
  }
  const [p, r, k1] = line;
  const t = Number(code.slice(3)) / 100;
  if (t === 0) {
    throw new Error(`NACA ${code} has no thickness: the two surfaces coincide `
      + 'and the outline encloses nothing');
  }

  const x = stations(n);
  const yt = thickness(x, t);
  const yc = new Array<number>(n);
  const dyc = new Array<number>(n);

  if (code[2] === '1') {
    const k = (3 * (r - p) ** 2 - r ** 3) / (1 - r) ** 3;
    const slope = -k * (1 - r) ** 3 - r ** 3;
    for (let i = 0; i < n; i++) {
      const v = x[i];
      const tail = -k * (1 - r) ** 3 * v - r ** 3 * v + r ** 3;
      const c = v < r ? 1 : k;
      yc[i] = (k1 / 6) * (c * (v - r) ** 3 + tail);
      dyc[i] = (k1 / 6) * (3 * c * (v - r) ** 2 + slope);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const v = x[i];
      yc[i] = (k1 / 6) * (v < r ? v ** 3 - 3 * r * v * v + r * r * (3 - r) * v
        : r ** 3 * (1 - v));
      dyc[i] = (k1 / 6) * (v < r ? 3 * v * v - 6 * r * v + r * r * (3 - r) : -(r ** 3));
    }
  }
  return surfaces(x, yt, yc, dyc);
}

function aspectOf(body: Body): number {
  if (!(body.aspect > 0)) throw new Error(`${body.kind} needs aspect > 0, got ${body.aspect}`);
  return body.aspect;
}

const ELLIPSE_POINTS = 128;

function checkedPolygon(points: number[][] | null | undefined): number[][] {
  if (!points?.length) throw new Error('polygon body needs points');
  if (points.length < 3) throw new Error(`a polygon needs 3 points, got ${points.length}`);
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (p?.length !== 2) {
      throw new Error(`polygon points must be pairs, point ${i} has ${p?.length}`);
    }
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) {
      throw new Error(`polygon point ${i} is not finite: (${p[0]}, ${p[1]})`);
    }
  }
  return points;
}

export function contour(body: Body): number[][] | null {
  if (body.kind === 'naca') {
    const code = body.naca ?? '0012';
    const gen = code.length === 5 ? naca5 : naca4;
    return gen(code).map(([x, y]) => [x - 0.5, y]);
  }
  if (body.kind === 'polygon') return checkedPolygon(body.points);
  if (body.kind === 'rect') {
    const hy = 0.5 * aspectOf(body);
    return [[-0.5, -hy], [0.5, -hy], [0.5, hy], [-0.5, hy]];
  }
  if (body.kind === 'ellipse') {
    const hy = 0.5 * aspectOf(body);
    const out: number[][] = [];
    for (let k = 0; k < ELLIPSE_POINTS; k++) {
      const th = (2.0 * Math.PI * k) / ELLIPSE_POINTS;
      out.push([0.5 * Math.cos(th), hy * Math.sin(th)]);
    }
    return out;
  }
  return null;
}

const ELLIPSE_STEPS = 12;

function ellipseSdf(dx: number, dy: number, a: number, b: number): number {
  let u = Math.abs(dx);
  let v = Math.abs(dy);
  if (a < b) {
    [u, v, a, b] = [v, u, b, a];
  }
  const r0 = (a / b) ** 2;
  const k = r0 - 1;
  const n0 = (r0 * u) / a;
  const span = a * a - b * b;

  let dist: number;
  if (v === 0) {
    const xde = Math.min(1, Math.max(0, (a * u) / span));
    dist = a * u < span
      ? Math.hypot(a * xde - u, b * Math.sqrt(1 - xde * xde))
      : Math.abs(u - a);
  } else {
    const z1 = v / b;
    let w = Math.max(z1, n0 - k);
    for (let i = 0; i < ELLIPSE_STEPS; i++) {
      const p = w + k;
      const cu = n0 / p;
      const cv = z1 / w;
      const g = cu * cu + cv * cv - 1;
      w += g / (2 * ((cu * cu) / p + (cv * cv) / w));
    }
    dist = Math.hypot((r0 * u) / (w + k) - u, v / w - v);
  }
  return (u / a) ** 2 + (v / b) ** 2 < 1 ? -dist : dist;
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
  if (body.kind === 'ellipse') {
    const b = 0.5 * aspectOf(body);
    if (b === 0.5) return (Math.hypot(dx, dy) - 0.5) * body.d;
    return ellipseSdf(dx, dy, 0.5, b) * body.d;
  }
  if (body.kind === 'square' || body.kind === 'rect') {
    const hy = body.kind === 'rect' ? 0.5 * aspectOf(body) : 0.5;
    const qx = Math.abs(dx) - 0.5;
    const qy = Math.abs(dy) - hy;
    const outside = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
    const inside = Math.min(Math.max(qx, qy), 0);
    return (outside + inside) * body.d;
  }
  return polygonSdf(dx, dy, poly ?? contour(body)!) * body.d;
}

export function reach(body: Body, poly: number[][] | null): number {
  if (!poly || (body.kind !== 'naca' && body.kind !== 'polygon')) return Infinity;
  return body.d * poly.reduce((r, [x, y]) => Math.max(r, Math.hypot(x, y)), 0);
}

export function volumeFraction(
  body: Body | Body[], xs: Float64Array | number[], ys: Float64Array | number[], h: number,
): Float32Array {
  // not the sum of fractions, that goes past 1 where bodies touch
  const list = Array.isArray(body) ? body : [body];
  const polys = list.map((b) => contour(b));
  const reaches = list.map((b, k) => reach(b, polys[k]));
  const out = new Float32Array(xs.length * ys.length);
  for (let i = 0; i < xs.length; i++) {
    for (let j = 0; j < ys.length; j++) {
      let phi = Infinity;
      for (let k = 0; k < list.length; k++) {
        if ((xs[i] - list[k].x) ** 2 + (ys[j] - list[k].y) ** 2 > (reaches[k] + h) ** 2) continue;
        phi = Math.min(phi, sdf(list[k], xs[i], ys[j], polys[k]));
      }
      out[i * ys.length + j] = Math.min(1, Math.max(0, 0.5 - phi / h));
    }
  }
  return out;
}

export function nominalArea(body: Body): number {
  if (body.kind === 'circle') return Math.PI * (body.d / 2) ** 2;
  if (body.kind === 'square') return body.d * body.d;
  if (body.kind === 'ellipse') return (Math.PI / 4) * aspectOf(body) * body.d * body.d;
  if (body.kind === 'rect') return aspectOf(body) * body.d * body.d;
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
  const a = (body.angle_deg * Math.PI) / 180;
  if (body.kind === 'square') {
    return body.d * (Math.abs(Math.cos(a)) + Math.abs(Math.sin(a)));
  }
  if (body.kind === 'rect') {
    return body.d * (Math.abs(Math.sin(a)) + aspectOf(body) * Math.abs(Math.cos(a)));
  }
  if (body.kind === 'ellipse') {
    return body.d * Math.hypot(Math.sin(a), aspectOf(body) * Math.cos(a));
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

export interface Airfoil {
  name: string;
  points: number[][];
  fixes: string[]; // scaled / deduped / reversed / te_closed
}

// narrower than Number() because python has to read the same files
const NUMBER = /^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/;
const DESIGNATION = /^\s*(?:naca[\s\-_]*)?(\d{4,5})\s*$/i;

const SAME_POINT = 1e-6;

const COORDINATE_LINES = 5;

function pair(line: string): [number, number] | null {
  const parts = line.split(/\s+/).filter((s) => s.length > 0);
  if (parts.length !== 2 || !parts.every((v) => NUMBER.test(v))) return null;
  const x = Number(parts[0]);
  const y = Number(parts[1]);
  return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
}

function coordinates(lines: [number, string][]): number[][] {
  return lines.map(([lineno, text]) => {
    const xy = pair(text);
    if (!xy) throw new Error(`line ${lineno}: not a coordinate pair: ${JSON.stringify(text)}`);
    return xy;
  });
}

function isLednicer(head: [number, number], rest: number): boolean {
  if (!head.every((v) => Math.abs(v - Math.round(v)) < 1e-6 && v >= 3)) return false;
  if (Math.round(head[0]) + Math.round(head[1]) !== rest) {
    throw new Error(`header reads as ${head[0]} + ${head[1]} surface points `
      + `but the file has ${rest} coordinate lines`);
  }
  return true;
}

export function parseAirfoil(text: string): Airfoil {
  let lines: [number, string][] = text.split(/\r\n|\n|\r/)
    .map((ln, i): [number, string] => [i + 1, ln.trim()])
    .filter(([, ln]) => ln.length > 0);
  if (lines.length === 0) throw new Error('no data in airfoil file');

  let name = '';
  if (pair(lines[0][1]) === null) {
    name = lines[0][1];
    lines = lines.slice(1);
  }

  const head = lines.length > 0 ? pair(lines[0][1]) : null;
  let pts: number[][];
  if (head !== null && isLednicer(head, lines.length - 1)) {
    const rows = coordinates(lines.slice(1));
    const nu = Math.round(head[0]);
    pts = [...rows.slice(0, nu).reverse(), ...rows.slice(nu)];
  } else {
    pts = coordinates(lines);
  }

  if (pts.length < 20) {
    throw new Error(`${pts.length} points is too few to resolve a section`);
  }

  const fixes: string[] = [];
  let x0 = Infinity;
  let x1 = -Infinity;
  for (const [x] of pts) {
    x0 = Math.min(x0, x);
    x1 = Math.max(x1, x);
  }
  const chord = x1 - x0;
  if (chord <= 0) throw new Error('all points share one x; this is not an airfoil');
  if (Math.abs(chord - 1) > SAME_POINT || Math.abs(x0) > SAME_POINT) {
    pts = pts.map(([x, y]) => [(x - x0) / chord, y / chord]);
    fixes.push('scaled');
  }

  const closed = Math.hypot(pts[0][0] - pts[pts.length - 1][0],
    pts[0][1] - pts[pts.length - 1][1]) <= SAME_POINT;
  const kept = pts.filter((q, i) => {
    if (i === pts.length - 1 && closed) return false;
    return i === 0 || Math.hypot(q[0] - pts[i - 1][0], q[1] - pts[i - 1][1]) > SAME_POINT;
  });
  if (kept.length !== pts.length) {
    pts = kept;
    fixes.push('deduped');
  }
  if (!closed) fixes.push('te_closed');

  let twiceArea = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    twiceArea += pts[i][0] * pts[j][1] - pts[i][1] * pts[j][0];
  }
  if (twiceArea < 0) { // naca4 runs anticlockwise
    pts = pts.slice().reverse();
    fixes.push('reversed');
  }

  return { name, points: pts.map(([x, y]) => [x - 0.5, y]), fixes };
}

export function parseDesignation(s: string): { kind: 'naca4' | 'naca5'; code: string } | null {
  const m = DESIGNATION.exec(s);
  if (!m) return null;
  const code = m[1];
  if (code.endsWith('00')) return null;
  if (code.length === 5) {
    return MEAN_LINES[code.slice(0, 3)] ? { kind: 'naca5', code } : null;
  }
  return { kind: 'naca4', code };
}

export function looksLikeCoordinates(text: string): boolean {
  return text.split(/\r\n|\n|\r/).filter((l) => l.trim()).length > COORDINATE_LINES;
}

export function sectionPoints(text: string, n = 200): Airfoil | null {
  if (looksLikeCoordinates(text)) return parseAirfoil(text);
  const d = parseDesignation(text);
  if (d === null) return null;
  const gen = d.kind === 'naca5' ? naca5 : naca4;
  return {
    name: `NACA ${d.code}`,
    points: gen(d.code, n).map(([x, y]) => [x - 0.5, y]),
    fixes: [],
  };
}
