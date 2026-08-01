import type { Disk } from '@contract';

export function diskFraction(
  disk: Disk, xs: Float64Array, ys: Float64Array, h: number,
): Float64Array {
  const a = (disk.angle_deg * Math.PI) / 180;
  const ca = Math.cos(a);
  const sa = Math.sin(a);
  const out = new Float64Array(xs.length * ys.length);
  for (let i = 0; i < xs.length; i++) {
    const dx = xs[i] - disk.x;
    for (let j = 0; j < ys.length; j++) {
      const dy = ys[j] - disk.y;
      const axial = ca * dx + sa * dy;
      const lateral = ca * dy - sa * dx;
      const qx = Math.abs(axial) - 0.5 * disk.thickness;
      const qy = Math.abs(lateral) - 0.5 * disk.span;
      const phi = Math.hypot(Math.max(qx, 0), Math.max(qy, 0))
        + Math.min(Math.max(qx, qy), 0);
      out[i * ys.length + j] = Math.min(1, Math.max(0, 0.5 - phi / h));
    }
  }
  return out;
}

// Same as _disk_sources in wakelab/solver.py
export function diskSources(
  disks: Disk[], nx: number, ny: number, h: number, uInf: number,
  xu: Float64Array, yu: Float64Array, xv: Float64Array, yv: Float64Array,
): { fu: Float64Array; fv: Float64Array } {
  const fu = new Float64Array((nx + 1) * ny);
  const fv = new Float64Array(nx * (ny + 1));

  for (const disk of disks) {
    const a = (disk.angle_deg * Math.PI) / 180;
    const thrust = 0.5 * uInf ** 2 * disk.ct * disk.span;
    const wu = diskFraction(disk, xu, yu, h);
    const wv = diskFraction(disk, xv, yv, h);

    // boundary faces are not stepped
    for (let j = 0; j < ny; j++) {
      wu[j] = 0;
      wu[nx * ny + j] = 0;
    }
    for (let i = 0; i < nx; i++) {
      wv[i * (ny + 1)] = 0;
      wv[i * (ny + 1) + ny] = 0;
    }

    let qu = 0;
    for (const w of wu) qu += w;
    let qv = 0;
    for (const w of wv) qv += w;
    qu *= h * h;
    qv *= h * h;
    if (qu === 0 || qv === 0) {
      throw new Error(`disc at (${disk.x}, ${disk.y}) covers no interior cell: its `
        + `span and thickness are ${disk.span / h} and ${disk.thickness / h} cells`);
    }

    const su = (thrust * Math.cos(a)) / qu;
    const sv = (thrust * Math.sin(a)) / qv;
    for (let k = 0; k < fu.length; k++) fu[k] += su * wu[k];
    for (let k = 0; k < fv.length; k++) fv[k] += sv * wv[k];
  }
  return { fu, fv };
}
