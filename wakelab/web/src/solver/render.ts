import type { CaseSpec } from '@contract';
import { cellSize } from '@contract';
import shader from './render.wgsl?raw';

const WG = 64;
const UNIFORM_BYTES = 48;
// x, y, span, thickness, cos a, sin a, ct, pad
const DISC_WORDS = 8;

export interface SolverHandles {
  device: GPUDevice;
  vel: GPUBuffer;
  pres: GPUBuffer;
  nU: number;
  nV: number;
  nP: number;
}

export interface Camera {
  x: number;
  y: number;
  // device pixels per d
  scale: number;
}

export interface Chi {
  centre: Float32Array;
  u: Float32Array;
  v: Float32Array;
}

export type FieldName = 'vorticity' | 'speed' | 'pressure';

// fraction of the peak where the colours end, same number in render.wgsl
export const VORTICITY_SPAN = 0.35;

const FIELD_CODE: Record<FieldName, number> = { vorticity: 0, speed: 1, pressure: 2 };

export interface Stats {
  range: number;
  maxVel: number;
  leak: number;
  leakMean: number;
}

export class FieldRenderer {
  private device: GPUDevice;
  private ctx: GPUCanvasContext;
  private uniform: GPUBuffer;
  private chi: GPUBuffer;
  private discs: GPUBuffer;
  private nDisc: number;
  private acc: GPUBuffer;
  private settled: GPUBuffer;
  private staging: GPUBuffer;
  private partial: GPUBuffer;
  private computeBind: GPUBindGroup;
  private renderBind: GPUBindGroup;
  private reduce: GPUComputePipeline;
  private settle: GPUComputePipeline;
  private pipeline: GPURenderPipeline;
  private groups: number;
  private words = new ArrayBuffer(UNIFORM_BYTES);
  private reading = false;

  readonly nx: number;
  readonly ny: number;
  readonly h: number;

  constructor(
    private canvas: HTMLCanvasElement,
    handles: SolverHandles,
    spec: CaseSpec,
    chi: Chi,
  ) {
    const { device } = handles;
    this.device = device;
    this.nx = spec.domain.nx;
    this.ny = spec.domain.ny;
    this.h = cellSize(spec);
    this.groups = Math.ceil(Math.max(handles.nP, handles.nU, handles.nV) / WG);

    const format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx = canvas.getContext('webgpu')!;
    this.ctx.configure({ device, format, alphaMode: 'premultiplied' });

    this.uniform = device.createBuffer({
      size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.chi = device.createBuffer({
      size: (chi.centre.length + chi.u.length + chi.v.length) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.chi, 0, chi.centre);
    device.queue.writeBuffer(this.chi, chi.centre.length * 4, chi.u);
    device.queue.writeBuffer(this.chi, (chi.centre.length + chi.u.length) * 4, chi.v);

    // a storage buffer cannot have size zero
    const disks = spec.disks ?? [];
    this.nDisc = disks.length;
    const record = new Float32Array(Math.max(1, disks.length) * DISC_WORDS);
    disks.forEach((k, n) => {
      const a = (k.angle_deg * Math.PI) / 180;
      record.set([k.x, k.y, k.span, k.thickness, Math.cos(a), Math.sin(a), k.ct, 0],
        n * DISC_WORDS);
    });
    this.discs = device.createBuffer({
      size: record.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.discs, 0, record);

    this.acc = device.createBuffer({
      size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.settled = device.createBuffer({
      size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.staging = device.createBuffer({
      size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.partial = device.createBuffer({
      size: this.groups * 8, usage: GPUBufferUsage.STORAGE,
    });

    const uniform = { type: 'uniform' as const };
    const ro = { type: 'read-only-storage' as const };
    const rw = { type: 'storage' as const };
    const COMPUTE = GPUShaderStage.COMPUTE;
    const FRAGMENT = GPUShaderStage.FRAGMENT;

    const computeLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: COMPUTE, buffer: uniform },
        { binding: 1, visibility: COMPUTE, buffer: ro },
        { binding: 2, visibility: COMPUTE, buffer: ro },
        { binding: 3, visibility: COMPUTE, buffer: ro },
        { binding: 4, visibility: COMPUTE, buffer: rw },
        { binding: 5, visibility: COMPUTE, buffer: rw },
        { binding: 7, visibility: COMPUTE, buffer: rw },
      ],
    });
    const renderLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: FRAGMENT, buffer: uniform },
        { binding: 1, visibility: FRAGMENT, buffer: ro },
        { binding: 2, visibility: FRAGMENT, buffer: ro },
        { binding: 3, visibility: FRAGMENT, buffer: ro },
        { binding: 6, visibility: FRAGMENT, buffer: ro },
        { binding: 8, visibility: FRAGMENT, buffer: ro },
      ],
    });

    const shared = [
      { binding: 0, resource: { buffer: this.uniform } },
      { binding: 1, resource: { buffer: handles.vel } },
      { binding: 2, resource: { buffer: handles.pres } },
      { binding: 3, resource: { buffer: this.chi } },
    ];
    this.computeBind = device.createBindGroup({
      layout: computeLayout,
      entries: [...shared,
        { binding: 4, resource: { buffer: this.acc } },
        { binding: 5, resource: { buffer: this.settled } },
        { binding: 7, resource: { buffer: this.partial } }],
    });
    this.renderBind = device.createBindGroup({
      layout: renderLayout,
      entries: [...shared,
        { binding: 6, resource: { buffer: this.settled } },
        { binding: 8, resource: { buffer: this.discs } }],
    });

    const module = device.createShaderModule({ code: shader });
    this.reduce = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [computeLayout] }),
      compute: { module, entryPoint: 'reduce' },
    });
    this.settle = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [computeLayout] }),
      compute: { module, entryPoint: 'settle' },
    });
    this.pipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [renderLayout] }),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
  }

  private writeUniform(field: FieldName, cam: Camera, barPx: number) {
    const u32 = new Uint32Array(this.words, 0, 3);
    const f32 = new Float32Array(this.words, 12, 8);
    const tail = new Uint32Array(this.words, 44, 1);
    const height = this.canvas.height;
    const floor = height + cam.y * cam.scale;
    const barY = Math.min(height - 18, Math.max(4, floor - 12));
    u32.set([this.nx, this.ny, FIELD_CODE[field]]);
    f32.set([this.h, 1, cam.x, cam.y, cam.scale, barPx, barY, height]);
    tail.set([this.nDisc]);
    this.device.queue.writeBuffer(this.uniform, 0, this.words);
  }

  draw(field: FieldName, cam: Camera, barPx: number) {
    this.writeUniform(field, cam, barPx);
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.acc, 0, 4); // per frame, the rest accumulates

    const pass = enc.beginComputePass();
    pass.setBindGroup(0, this.computeBind);
    pass.setPipeline(this.reduce);
    pass.dispatchWorkgroups(this.groups);
    pass.setPipeline(this.settle);
    pass.dispatchWorkgroups(1);
    pass.end();

    const view = this.ctx.getCurrentTexture().createView();
    const draw = enc.beginRenderPass({
      colorAttachments: [{
        view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 },
      }],
    });
    draw.setPipeline(this.pipeline);
    draw.setBindGroup(0, this.renderBind);
    draw.draw(3);
    draw.end();

    this.device.queue.submit([enc.finish()]);
  }

  // also resets the running maxima
  async readStats(): Promise<Stats | null> {
    if (this.reading) return null;
    this.reading = true;
    try {
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.settled, 0, this.staging, 0, 16);
      enc.clearBuffer(this.acc, 4, 8);
      this.device.queue.submit([enc.finish()]);
      await this.staging.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(this.staging.getMappedRange()).slice();
      this.staging.unmap();
      return { range: out[0], maxVel: out[1], leak: out[2], leakMean: out[3] };
    } finally {
      this.reading = false;
    }
  }

  destroy() {
    for (const b of [this.uniform, this.chi, this.discs, this.acc, this.settled,
      this.staging, this.partial]) {
      b.destroy();
    }
    this.ctx.unconfigure();
  }
}
