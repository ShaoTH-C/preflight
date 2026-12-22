import type { Body, CaseSpec } from '@contract';
import { bodies, cellSize, lRef, nu as specNu } from '@contract';
import { axis, contour, reach, referenceLength, sdf, volumeFraction } from '../geometry/shapes';
import { diskSources } from './disc';
import kernels from './kernels.wgsl?raw';

const WG = 64;
const TILE = 8;
const STEP_STRIDE = 256; // minUniformBufferOffsetAlignment
const OMEGA = 1.85; // diverges from 1.92 up, see bench/pressure_residual.py --stability

const ENTRIES = ['rhs', 'advance', 'outflow', 'penalise', 'reduceForce',
  'partialBody', 'reduceBodies', 'divergence', 'correct'] as const;

export interface StepSample {
  t: number;
  fx: number;
  fy: number;
  fxBody: number[];
  fyBody: number[];
}

// Same rule as _owner in wakelab/solver.py
function owner(all: Body[], xs: Float64Array, ys: Float64Array): Float32Array {
  const polys = all.map((b) => contour(b));
  const reaches = all.map((b, k) => reach(b, polys[k]));
  const out = new Float32Array(xs.length * ys.length);
  for (let i = 0; i < xs.length; i++) {
    for (let j = 0; j < ys.length; j++) {
      let best = Infinity;
      let which = 0;
      for (let k = 0; k < all.length; k++) {
        // too far to win
        const far = Math.max(0, best + reaches[k] + 1e-9);
        if ((xs[i] - all[k].x) ** 2 + (ys[j] - all[k].y) ** 2 > far * far) continue;
        const phi = sdf(all[k], xs[i], ys[j], polys[k]);
        if (phi < best) {
          best = phi;
          which = k;
        }
      }
      out[i * ys.length + j] = which;
    }
  }
  return out;
}

export class GpuSolver {
  readonly spec: CaseSpec;
  readonly nx: number;
  readonly ny: number;
  readonly h: number;
  readonly dt: number;
  readonly nu: number;
  readonly hRef: number;
  readonly hRefBody: number[];
  readonly errors: string[] = [];
  adapterName = '';

  t = 0;
  steps = 0;
  // sweeps for the last projection of a step
  sorSweeps = 32;
  // sweeps for the earlier ones, 4 diverges on 360x240
  sorWarmup: number | null = 8;
  readonly omega: number;

  private device: GPUDevice;
  private pipes = new Map<string, GPUComputePipeline>();
  private bind0!: GPUBindGroup;
  private bindStep!: GPUBindGroup;
  private buf: Record<string, GPUBuffer> = {};
  private nU: number;
  private nV: number;
  private nP: number;
  private nGroups: number;
  private maxSteps: number;
  private nBodies: number;
  private readForce!: GPUBuffer;
  private readBody?: GPUBuffer;
  private readDiv!: GPUBuffer;
  private reads: Partial<Record<'u' | 'v' | 'p', GPUBuffer>> = {};
  private dead = false;

  private constructor(device: GPUDevice, spec: CaseSpec, maxSteps: number,
                      omega?: number) {
    this.device = device;
    this.spec = spec;
    this.nx = spec.domain.nx;
    this.ny = spec.domain.ny;
    this.h = cellSize(spec);
    this.nu = specNu(spec);
    this.dt = spec.time.dt ?? pickDt(spec, this.h, this.nu);
    this.hRef = spec.body ? referenceLength(spec.body) : lRef(spec);
    this.hRefBody = bodies(spec).map(referenceLength);
    this.nBodies = this.hRefBody.length;
    this.maxSteps = maxSteps;

    this.nU = (this.nx + 1) * this.ny;
    this.nV = this.nx * (this.ny + 1);
    this.nP = this.nx * this.ny;
    this.nGroups = Math.ceil(Math.max(this.nU, this.nV) / WG);
    this.omega = omega ?? OMEGA;
  }

  private get split(): boolean {
    return this.nBodies > 1;
  }

  static async create(spec: CaseSpec, maxSteps = 512, omega?: number): Promise<GpuSolver> {
    if (spec.kind !== 'external') throw new Error('the gpu solver only does external cases');
    // Dual-GPU laptops hand out the slow one by default
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no WebGPU adapter');
    const device = await adapter.requestDevice();

    const s = new GpuSolver(device, spec, maxSteps, omega);
    const info = adapter.info;
    s.adapterName = [info?.description || info?.device || info?.architecture,
      info?.vendor].filter(Boolean).join(', ') || 'adapter unnamed';
    // Without this a validation error only shows up as zeros
    device.addEventListener('uncapturederror', (e) => {
      s.errors.push((e as GPUUncapturedErrorEvent).error.message);
    });
    device.pushErrorScope('validation');
    s.build();
    const err = await device.popErrorScope();
    if (err) throw new Error(`setup: ${err.message}`);
    return s;
  }

  private storage(n: number) {
    return this.device.createBuffer({
      size: Math.max(4, n * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
  }

  private build() {
    const { device, nx, ny, h, nU, nV, nP } = this;
    const body = this.spec.body;
    const n = this.spec.numerics;

    const xu = axis(nx + 1, h, true);
    const yu = axis(ny, h, false);
    const xv = axis(nx, h, false);
    const yv = axis(ny + 1, h, true);

    const all = bodies(this.spec);
    const chiU = volumeFraction(all, xu, yu, h);
    const chiV = volumeFraction(all, xv, yv, h);

    // [decayU | decayV | kick | discU | discV | ownerU | ownerV]
    const coefLength = this.split ? 3 * nU + 4 * nV : 2 * nU + 3 * nV;
    const coef = new Float32Array(coefLength);
    for (let k = 0; k < nU; k++) coef[k] = Math.exp((-chiU[k] * this.dt) / n.eta);
    for (let k = 0; k < nV; k++) coef[nU + k] = Math.exp((-chiV[k] * this.dt) / n.eta);
    if (body) {
      for (let i = 0; i < nx; i++) {
        for (let j = 0; j <= ny; j++) {
          const r2 = (xv[i] - (body.x + body.d)) ** 2 + (yv[j] - body.y) ** 2;
          coef[nU + nV + i * (ny + 1) + j] =
            n.trigger_amp * this.spec.flow.u_inf * Math.exp(-r2 / (0.5 * body.d) ** 2);
        }
      }
    }
    if (this.spec.disks?.length) {
      const { fu, fv } = diskSources(
        this.spec.disks, nx, ny, h, this.spec.flow.u_inf, xu, yu, xv, yv,
      );
      coef.set(fu, nU + 2 * nV);
      coef.set(fv, 2 * nU + 2 * nV);
    }
    if (this.split) {
      coef.set(owner(all, xu, yu), 2 * nU + 3 * nV);
      coef.set(owner(all, xv, yv), 3 * nU + 3 * nV);
    }

    const vel0 = new Float32Array(nU + nV);
    vel0.fill(this.spec.flow.u_inf, 0, nU);

    const perBody = this.split ? this.nBodies * (this.nGroups + this.maxSteps) * 2 : 0;
    this.buf = {
      vel: this.storage(nU + nV),
      rhs: this.storage(nU + nV),
      prev: this.storage(nU + nV),
      coef: this.storage(coefLength),
      pres: this.storage(nP),
      div: this.storage(nP),
      acc: this.storage((this.nGroups + this.maxSteps) * 2 + perBody),
    };
    device.queue.writeBuffer(this.buf.vel, 0, vel0);
    device.queue.writeBuffer(this.buf.coef, 0, coef);

    const params = new ArrayBuffer(48);
    new Uint32Array(params, 0, 2).set([nx, ny]);
    new Float32Array(params, 8, 7).set([
      h, this.dt, this.nu,
      n.convection === 'blend' ? n.blend : n.convection === 'upwind' ? 1 : 0,
      this.spec.flow.u_inf,
      this.spec.flow.walls === 'noslip' ? -1 : 1,
      this.omega,
    ]);
    new Uint32Array(params, 36, 3).set([this.nGroups, this.maxSteps, this.nBodies]);
    this.buf.params = device.createBuffer({
      size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.buf.params, 0, params);
    this.buf.step = device.createBuffer({
      size: this.maxSteps * STEP_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const module = device.createShaderModule({ code: kernels });
    const rw = { type: 'storage' as const };
    const ro = { type: 'read-only-storage' as const };
    const layout0 = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: rw },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: rw },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: rw },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: ro },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: rw },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: rw },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: rw },
      ],
    });
    const layout1 = device.createBindGroupLayout({
      entries: [{
        binding: 0, visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 },
      }],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout0, layout1] });

    for (const entryPoint of ENTRIES) {
      this.pipes.set(entryPoint, device.createComputePipeline({
        layout: pipelineLayout, compute: { module, entryPoint },
      }));
    }
    for (const parity of [0, 1]) {
      this.pipes.set(`sor${parity}`, device.createComputePipeline({
        layout: pipelineLayout,
        compute: { module, entryPoint: 'sor', constants: { PARITY: parity } },
      }));
    }

    const names = ['vel', 'rhs', 'prev', 'coef', 'pres', 'div', 'acc'];
    this.bind0 = device.createBindGroup({
      layout: layout0,
      entries: [
        { binding: 0, resource: { buffer: this.buf.params } },
        ...names.map((name, k) => ({ binding: k + 1, resource: { buffer: this.buf[name] } })),
      ],
    });
    this.bindStep = device.createBindGroup({
      layout: layout1,
      entries: [{ binding: 0, resource: { buffer: this.buf.step, size: 16 } }],
    });

    this.readForce = device.createBuffer({
      size: this.maxSteps * 2 * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    if (this.split) {
      this.readBody = device.createBuffer({
        size: this.maxSteps * this.nBodies * 2 * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }
    this.readDiv = device.createBuffer({
      size: nP * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  private pass(p: GPUComputePassEncoder, name: string, gx: number, gy: number, slot: number) {
    p.setPipeline(this.pipes.get(name)!);
    p.setBindGroup(0, this.bind0);
    p.setBindGroup(1, this.bindStep, [slot * STEP_STRIDE]);
    p.dispatchWorkgroups(gx, gy);
  }

  async run(count: number): Promise<StepSample[]> {
    this.alive();
    if (count > this.maxSteps) throw new Error(`batch ${count} exceeds maxSteps ${this.maxSteps}`);
    const { device, nx, ny } = this;
    const n = this.spec.numerics;

    const stepData = new ArrayBuffer(count * STEP_STRIDE);
    for (let k = 0; k < count; k++) {
      const view = new DataView(stepData, k * STEP_STRIDE, 16);
      view.setUint32(0, k, true);
      view.setFloat32(4, this.steps + k === 0 ? 0 : 1, true);
      view.setFloat32(8, this.t + k * this.dt < n.trigger_t ? 1 : 0, true);
    }
    device.queue.writeBuffer(this.buf.step, 0, stepData);

    const gx = Math.ceil((nx + 1) / TILE);
    const gy = Math.ceil((ny + 1) / TILE);
    const gj = Math.ceil(ny / WG);
    const logOffset = this.nGroups * 2 * 4;
    const bodyLogOffset = ((this.nGroups + this.maxSteps + this.nBodies * this.nGroups)
      * 2) * 4;
    const bodyBytes = count * this.nBodies * 2 * 4;
    const velBytes = (this.nU + this.nV) * 4;

    device.pushErrorScope('validation');
    const enc = device.createCommandEncoder();
    enc.clearBuffer(this.buf.acc, logOffset, count * 2 * 4);
    if (this.split) enc.clearBuffer(this.buf.acc, bodyLogOffset, bodyBytes);
    for (let k = 0; k < count; k++) {
      // no buffer copies inside a compute pass
      const a = enc.beginComputePass();
      this.pass(a, 'rhs', gx, gy, k);
      this.pass(a, 'advance', gx, gy, k);
      a.end();
      enc.copyBufferToBuffer(this.buf.rhs, 0, this.buf.prev, 0, velBytes);
      const b = enc.beginComputePass();
      this.pass(b, 'outflow', gj, 1, k);
      for (let it = 0; it < n.penalty_iters; it++) {
        // before penalise overwrites the field it reads
        if (this.split) this.pass(b, 'partialBody', this.nGroups, 1, k);
        this.pass(b, 'penalise', this.nGroups, 1, k);
        this.pass(b, 'reduceForce', 1, 1, k);
        if (this.split) this.pass(b, 'reduceBodies', 1, 1, k);
        this.pass(b, 'divergence', gx, gy, k);
        const sweeps = it === n.penalty_iters - 1
          ? this.sorSweeps : Math.min(this.sorWarmup ?? this.sorSweeps, this.sorSweeps);
        for (let s = 0; s < sweeps; s++) {
          this.pass(b, 'sor0', gx, gy, k);
          this.pass(b, 'sor1', gx, gy, k);
        }
        this.pass(b, 'correct', gx, gy, k);
      }
      if (k === count - 1) this.pass(b, 'divergence', gx, gy, k);
      b.end();
    }
    enc.copyBufferToBuffer(this.buf.acc, logOffset, this.readForce, 0, count * 2 * 4);
    if (this.readBody) {
      enc.copyBufferToBuffer(this.buf.acc, bodyLogOffset, this.readBody, 0, bodyBytes);
    }
    enc.copyBufferToBuffer(this.buf.div, 0, this.readDiv, 0, this.nP * 4);
    device.queue.submit([enc.finish()]);
    const err = await device.popErrorScope();
    if (err) this.errors.push(err.message);

    await this.readForce.mapAsync(GPUMapMode.READ, 0, count * 2 * 4);
    const raw = new Float32Array(this.readForce.getMappedRange(0, count * 2 * 4)).slice();
    this.readForce.unmap();

    let perBodyLog: Float32Array | null = null;
    if (this.readBody) {
      await this.readBody.mapAsync(GPUMapMode.READ, 0, bodyBytes);
      perBodyLog = new Float32Array(this.readBody.getMappedRange(0, bodyBytes)).slice();
      this.readBody.unmap();
    }

    const out: StepSample[] = [];
    for (let k = 0; k < count; k++) {
      const fx = raw[2 * k];
      const fy = raw[2 * k + 1];
      const fxb: number[] = [];
      const fyb: number[] = [];
      for (let b = 0; b < this.nBodies; b++) {
        fxb.push(perBodyLog ? perBodyLog[(k * this.nBodies + b) * 2] : fx);
        fyb.push(perBodyLog ? perBodyLog[(k * this.nBodies + b) * 2 + 1] : fy);
      }
      out.push({ t: this.t + (k + 1) * this.dt, fx, fy, fxBody: fxb, fyBody: fyb });
    }
    this.t += count * this.dt;
    this.steps += count;
    return out;
  }

  // await a pending run() first
  destroy() {
    if (this.dead) return;
    this.dead = true;
    for (const b of Object.values(this.buf)) b.destroy();
    for (const b of [this.readForce, this.readBody, this.readDiv]) b?.destroy();
    for (const b of Object.values(this.reads)) b?.destroy();
    this.buf = {};
    this.reads = {};
    this.device.destroy();
  }

  private alive() {
    // A destroyed device reads back zeros instead of failing
    if (this.dead) throw new Error('this solver has been destroyed');
  }

  async maxDivergence(): Promise<number> {
    this.alive();
    await this.readDiv.mapAsync(GPUMapMode.READ);
    const d = new Float32Array(this.readDiv.getMappedRange());
    let m = 0;
    for (const x of d) m = Math.max(m, Math.abs(x));
    this.readDiv.unmap();
    return m;
  }

  coefficients(fx: number, fy: number): [number, number] {
    const q = 0.5 * this.spec.flow.u_inf ** 2 * this.hRef;
    return [fx / q, fy / q];
  }

  bodyCoefficients(fxBody: number[], fyBody: number[]): [number, number][] {
    const q = 0.5 * this.spec.flow.u_inf ** 2;
    return this.hRefBody.map((hr, b) => [fxBody[b] / (q * hr), fyBody[b] / (q * hr)]);
  }

  handles() {
    this.alive();
    return {
      device: this.device,
      vel: this.buf.vel,
      pres: this.buf.pres,
      nU: this.nU,
      nV: this.nV,
      nP: this.nP,
    };
  }

  async field(name: 'u' | 'v' | 'p'): Promise<Float32Array> {
    this.alive();
    const plan = {
      u: [this.buf.vel, 0, this.nU],
      v: [this.buf.vel, this.nU * 4, this.nV],
      p: [this.buf.pres, 0, this.nP],
    }[name] as [GPUBuffer, number, number];
    const [src, offset, count] = plan;

    // one staging buffer each, callers read all three at once
    let dst = this.reads[name];
    if (!dst) {
      dst = this.device.createBuffer({
        size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      this.reads[name] = dst;
    }
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(src, offset, dst, 0, count * 4);
    this.device.queue.submit([enc.finish()]);
    await dst.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(dst.getMappedRange()).slice();
    dst.unmap();
    return out;
  }
}

// Young's optimum. Only for the bench, the solver diverges there
export function sorOmega(nx: number, ny: number): number {
  const jacobi = 0.5 * (Math.cos(Math.PI / nx) + Math.cos(Math.PI / ny));
  return 2 / (1 + Math.sqrt(1 - jacobi * jacobi));
}

export function pickDt(spec: CaseSpec, h: number, nu: number): number {
  const conv = (spec.time.cfl_target * h) / (2 * spec.flow.u_inf);
  const diff = (0.1 * h * h) / nu; // AB2 limit is 1/8
  return Math.min(conv, diff);
}
