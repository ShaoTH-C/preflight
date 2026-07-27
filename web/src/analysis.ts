function fftInPlace(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    for (let k = 0; k < half; k++) {
      const ang = (-2 * Math.PI * k) / len;
      const wr = Math.cos(ang);
      const wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        const ar = re[i + k];
        const ai = im[i + k];
        const br = re[i + k + half] * wr - im[i + k + half] * wi;
        const bi = re[i + k + half] * wi + im[i + k + half] * wr;
        re[i + k] = ar + br;
        im[i + k] = ai + bi;
        re[i + k + half] = ar - br;
        im[i + k + half] = ai - bi;
      }
    }
  }
}

function ifftInPlace(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 0; i < n; i++) im[i] = -im[i];
  fftInPlace(re, im);
  for (let i = 0; i < n; i++) {
    re[i] /= n;
    im[i] = -im[i] / n;
  }
}

// Bluestein because zero padding would add bins to the total
function rfftPower(x: Float64Array): Float64Array {
  const n = x.length;
  const n2 = 2 * n;
  const cr = new Float64Array(n);
  const ci = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    const ang = (Math.PI * ((j * j) % n2)) / n;
    cr[j] = Math.cos(ang);
    ci[j] = Math.sin(ang);
  }

  let m = 1;
  while (m < n2) m <<= 1;
  const ar = new Float64Array(m);
  const ai = new Float64Array(m);
  const br = new Float64Array(m);
  const bi = new Float64Array(m);
  for (let j = 0; j < n; j++) {
    ar[j] = x[j] * cr[j];
    ai[j] = -x[j] * ci[j];
    br[j] = cr[j];
    bi[j] = ci[j];
    if (j > 0) {
      br[m - j] = cr[j];
      bi[m - j] = ci[j];
    }
  }
  fftInPlace(ar, ai);
  fftInPlace(br, bi);
  for (let i = 0; i < m; i++) {
    const r = ar[i] * br[i] - ai[i] * bi[i];
    ai[i] = ar[i] * bi[i] + ai[i] * br[i];
    ar[i] = r;
  }
  ifftInPlace(ar, ai);

  const out = new Float64Array((n >> 1) + 1);
  for (let k = 0; k < out.length; k++) {
    const r = ar[k] * cr[k] + ai[k] * ci[k];
    const i = ai[k] * cr[k] - ar[k] * ci[k];
    out[k] = r * r + i * i;
  }
  return out;
}

export const PEAK_MIN_BIN = 3;

export function strouhal(
  t: ArrayLike<number>, cl: ArrayLike<number>, uInf = 1.0, d = 1.0,
): [number | null, number] {
  const n = cl.length;
  if (n < 64) return [null, 0.0];

  let ds = 0;
  for (let i = 1; i < t.length; i++) ds += t[i] - t[i - 1];
  const dt = ds / (t.length - 1);

  let mean = 0;
  for (let i = 0; i < n; i++) mean += cl[i];
  mean /= n;

  const im = (n - 1) / 2;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (i - im) * (cl[i] - mean);
    sxx += (i - im) ** 2;
  }
  const slope = sxy / sxx;

  const sig = new Float64Array(n);
  let raw2 = 0;
  let res2 = 0;
  for (let i = 0; i < n; i++) {
    raw2 += (cl[i] - mean) ** 2;
    sig[i] = cl[i] - mean - slope * (i - im);
    res2 += sig[i] ** 2;
  }
  if (raw2 <= 0 || res2 <= 1e-24 * raw2) return [null, 0.0];

  for (let i = 0; i < n; i++) {
    sig[i] *= 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  }

  const spec = rfftPower(sig);
  spec[0] = 0.0;

  let total = 0;
  for (let i = 0; i < spec.length; i++) total += spec[i];
  const last = spec.length - 1;
  if (total <= 0.0 || PEAK_MIN_BIN + 2 > last) return [null, 0.0];

  let k = PEAK_MIN_BIN;
  for (let i = PEAK_MIN_BIN + 1; i < last - 1; i++) if (spec[i] > spec[k]) k = i;

  const a = spec[k - 1];
  const b = spec[k];
  const c = spec[k + 1];
  let shift = 0.0;
  if (a > 0.0 && b > 0.0 && c > 0.0) {
    const la = Math.log(a);
    const lb = Math.log(b);
    const lc = Math.log(c);
    const denom = la - 2 * lb + lc;
    if (denom !== 0.0) shift = (0.5 * (la - lc)) / denom;
  }
  const df = 1 / (n * dt);
  const f = k * df + shift * df;

  return [(f * d) / uInf, (a + b + c) / total];
}

export function cyclesInWindow(
  t: ArrayLike<number>, st: number | null, uInf = 1.0, d = 1.0,
): number {
  if (!st || st <= 0 || t.length < 2) return 0.0;
  return ((t[t.length - 1] - t[0]) * st * uInf) / d;
}

// python rounds half to even
function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function recirculationLength(
  u: ArrayLike<number>, ny: number, h: number,
  bodyX: number, bodyY: number, d: number,
): number | null {
  const rows = u.length / ny;
  const j = roundHalfEven(bodyY / h - 0.5);
  const rear = bodyX + d / 2;

  let prevX = 0;
  let prevU = 0;
  let have = false;
  for (let i = 0; i < rows - 1; i++) {
    const x = (i + 0.5) * h;
    if (x <= rear) continue;
    const uc = 0.5 * (u[i * ny + j] + u[(i + 1) * ny + j]);
    if (have && prevU < 0 && uc >= 0) {
      const frac = -prevU / (uc - prevU);
      return (prevX + frac * (x - prevX) - rear) / d;
    }
    prevX = x;
    prevU = uc;
    have = true;
  }
  return null;
}

export interface Summary {
  cd_mean: number;
  cd_rms: number;
  cd_max: number;
  cl_mean: number;
  cl_rms: number;
  cl_max: number;
  st: number | null;
  _peak_fraction: number;
  _cycles: number;
}

function stats(x: Float64Array): [number, number, number] {
  let mean = 0;
  for (let i = 0; i < x.length; i++) mean += x[i];
  mean /= x.length;
  let v = 0;
  let max = -Infinity;
  for (let i = 0; i < x.length; i++) {
    v += (x[i] - mean) ** 2;
    if (x[i] > max) max = x[i];
  }
  return [mean, Math.sqrt(v / x.length), max];
}

function pick(x: ArrayLike<number>, mask: ArrayLike<boolean>): Float64Array {
  let n = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) n++;
  const out = new Float64Array(n);
  for (let i = 0, j = 0; i < mask.length; i++) if (mask[i]) out[j++] = x[i];
  return out;
}

export function summarise(
  t: ArrayLike<number>, cd: ArrayLike<number>, cl: ArrayLike<number>,
  mask: ArrayLike<boolean>,
): Summary | null {
  const tw = pick(t, mask);
  if (tw.length === 0) return null;
  const cdw = pick(cd, mask);
  const clw = pick(cl, mask);
  const [cdMean, cdRms, cdMax] = stats(cdw);
  const [clMean, clRms, clMax] = stats(clw);
  const [st, frac] = strouhal(tw, clw);
  return {
    cd_mean: cdMean,
    cd_rms: cdRms,
    cd_max: cdMax,
    cl_mean: clMean,
    cl_rms: clRms,
    cl_max: clMax,
    st,
    _peak_fraction: frac,
    _cycles: cyclesInWindow(tw, st),
  };
}
