import { summarise } from '../analysis';

// same limit as analysis.ts
const MIN_SPECTRUM_SAMPLES = 64;
const STEADY_CL_RMS = 5e-3;

// the oldest quarter goes when this is full
const MAX_SAMPLES = 1 << 17;

export class Series {
  readonly t: number[] = [];
  readonly cd: number[] = [];
  readonly cl: number[] = [];
  readonly cdBody: number[][] = [];
  readonly clBody: number[][] = [];

  push(t: number, cd: number, cl: number, cdBody?: number[], clBody?: number[]) {
    this.t.push(t);
    this.cd.push(cd);
    this.cl.push(cl);
    if (this.t.length > MAX_SAMPLES) {
      for (const a of [this.t, this.cd, this.cl, ...this.cdBody, ...this.clBody]) {
        a.splice(0, MAX_SAMPLES / 4);
      }
    }
    if (!cdBody || !clBody) return;
    while (this.cdBody.length < cdBody.length) {
      this.cdBody.push([]);
      this.clBody.push([]);
    }
    for (let k = 0; k < this.cdBody.length; k++) {
      this.cdBody[k].push(cdBody[k]);
      this.clBody[k].push(clBody[k]);
    }
  }

  clear() {
    this.t.length = 0;
    this.cd.length = 0;
    this.cl.length = 0;
    this.cdBody.length = 0;
    this.clBody.length = 0;
  }

  get length() {
    return this.t.length;
  }

  get last() {
    const n = this.t.length;
    return n === 0 ? null : { t: this.t[n - 1], cd: this.cd[n - 1], cl: this.cl[n - 1] };
  }

  from(t: number): number {
    let i = 0;
    while (i < this.t.length && this.t[i] < t) i++;
    return i;
  }
}

export interface Stats {
  n: number;
  enough: boolean;
  tFrom: number;
  tTo: number;
  cdMean: number;
  cdRms: number;
  cdMax: number;
  clMean: number;
  clRms: number;
  clMax: number;
  st: number | null;
  peakFraction: number;
  cycles: number;
  steady: boolean;
}

export interface BodyStats {
  cdMean: number;
  cdRms: number;
  clMean: number;
  clRms: number;
  clMax: number;
}

export function bodyStats(s: Series, tStart: number, k: number): BodyStats | null {
  const cd = s.cdBody[k];
  const cl = s.clBody[k];
  if (!cd || !cl || cd.length !== s.length) return null;
  const i0 = s.from(tStart);
  if (s.length - i0 < 2) return null;
  const mask = new Array<boolean>(s.length);
  for (let i = 0; i < s.length; i++) mask[i] = i >= i0;
  const w = summarise(s.t, cd, cl, mask);
  if (!w) return null;
  return {
    cdMean: w.cd_mean,
    cdRms: w.cd_rms,
    clMean: w.cl_mean,
    clRms: w.cl_rms,
    clMax: w.cl_max,
  };
}

export function stats(s: Series, tStart: number): Stats | null {
  const i0 = s.from(tStart);
  const n = s.length - i0;
  if (n < 2) return null;

  const mask = new Array<boolean>(s.length);
  for (let i = 0; i < s.length; i++) mask[i] = i >= i0;
  const w = summarise(s.t, s.cd, s.cl, mask);
  if (!w) return null;

  const steady = w.cl_rms < STEADY_CL_RMS;

  return {
    n,
    enough: n >= MIN_SPECTRUM_SAMPLES,
    tFrom: s.t[i0],
    tTo: s.t[s.length - 1],
    cdMean: w.cd_mean,
    cdRms: w.cd_rms,
    cdMax: w.cd_max,
    clMean: w.cl_mean,
    clRms: w.cl_rms,
    clMax: w.cl_max,
    st: steady ? null : w.st,
    peakFraction: steady ? 0 : w._peak_fraction,
    cycles: steady ? 0 : w._cycles,
    steady,
  };
}
