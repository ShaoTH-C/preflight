import { summarise } from '../analysis';

// same limit as analysis.ts
const MIN_SPECTRUM_SAMPLES = 64;
const STEADY_CL_RMS = 5e-3;

export const LIMIT_CYCLE_EXCURSION = Math.SQRT2;

export class Series {
  readonly t: number[] = [];
  readonly cd: number[] = [];
  readonly cl: number[] = [];

  push(t: number, cd: number, cl: number) {
    this.t.push(t);
    this.cd.push(cd);
    this.cl.push(cl);
  }

  clear() {
    this.t.length = 0;
    this.cd.length = 0;
    this.cl.length = 0;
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
  excursion: number;
}

export function stats(s: Series, tStart: number): Stats | null {
  const i0 = s.from(tStart);
  const n = s.length - i0;
  if (n < 2) return null;

  const mask = new Array<boolean>(s.length);
  for (let i = 0; i < s.length; i++) mask[i] = i >= i0;
  const w = summarise(s.t, s.cd, s.cl, mask);
  if (!w) return null;

  let peak = 0;
  for (let i = i0; i < s.length; i++) peak = Math.max(peak, Math.abs(s.cd[i] - w.cd_mean));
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
    excursion: w.cd_rms > 0 ? peak / w.cd_rms : 0,
  };
}
