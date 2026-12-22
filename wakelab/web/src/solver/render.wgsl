struct View {
  nx: u32,
  ny: u32,
  field: u32,   // 0 vorticity, 1 speed, 2 pressure
  h: f32,
  uinf: f32,
  camX: f32,
  camY: f32,
  scale: f32,
  barPx: f32,
  barY: f32,
  canvasH: f32,
  nDisc: u32,
};

struct Disc {
  x: f32,
  y: f32,
  span: f32,
  thickness: f32,
  ca: f32,
  sa: f32,
  ct: f32,
  pad: f32,
};

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> vel: array<f32>;
@group(0) @binding(2) var<storage, read> pres: array<f32>;
// [chi at centres | chi at u faces | chi at v faces]
@group(0) @binding(3) var<storage, read> chi: array<f32>;
@group(0) @binding(4) var<storage, read_write> acc: array<atomic<u32>, 3>;
@group(0) @binding(5) var<storage, read_write> settled: array<f32, 4>;
@group(0) @binding(6) var<storage, read> range: array<f32, 4>;
// (sum, count) per workgroup
@group(0) @binding(7) var<storage, read_write> partial: array<vec2f>;
@group(0) @binding(8) var<storage, read> discs: array<Disc>;

fn nU() -> u32 { return (V.nx + 1u) * V.ny; }

fn chiCell(i: i32, j: i32) -> f32 {
  let ci = clamp(i, 0, i32(V.nx) - 1);
  let cj = clamp(j, 0, i32(V.ny) - 1);
  return chi[u32(ci) * V.ny + u32(cj)];
}

// Interpolated, or a circle looks like a staircase
fn chiAt(wx: f32, wy: f32) -> f32 {
  let gx = wx / V.h - 0.5;
  let gy = wy / V.h - 0.5;
  let i0 = i32(floor(gx));
  let j0 = i32(floor(gy));
  let fx = clamp(gx - f32(i0), 0.0, 1.0);
  let fy = clamp(gy - f32(j0), 0.0, 1.0);
  let a = mix(chiCell(i0, j0), chiCell(i0 + 1, j0), fx);
  let b = mix(chiCell(i0, j0 + 1), chiCell(i0 + 1, j0 + 1), fx);
  return clamp(mix(a, b, fy), 0.0, 1.0);
}

fn uAt(i: i32, j: i32) -> f32 { return vel[u32(i) * V.ny + u32(j)]; }
fn vAt(i: i32, j: i32) -> f32 { return vel[nU() + u32(i) * (V.ny + 1u) + u32(j)]; }

fn curl(ci: i32, cj: i32) -> f32 {
  return (vAt(ci, cj) - vAt(ci - 1, cj)) / V.h - (uAt(ci, cj) - uAt(ci, cj - 1)) / V.h;
}

fn vorticity(i: i32, j: i32) -> f32 {
  var sum = 0.0;
  var n = 0.0;
  for (var ci = i; ci <= i + 1; ci++) {
    for (var cj = j; cj <= j + 1; cj++) {
      if (ci >= 1 && ci < i32(V.nx) && cj >= 1 && cj < i32(V.ny)) {
        sum = sum + curl(ci, cj);
        n = n + 1.0;
      }
    }
  }
  if (n == 0.0) { return 0.0; }
  return sum / n;
}

fn sampleField(i: i32, j: i32) -> f32 {
  if (V.field == 2u) { return pres[u32(i) * V.ny + u32(j)]; }
  if (V.field == 1u) {
    let uc = 0.5 * (uAt(i, j) + uAt(i + 1, j));
    let vc = 0.5 * (vAt(i, j) + vAt(i, j + 1));
    return length(vec2f(uc, vc));
  }
  return vorticity(i, j);
}

fn diverging(t: f32) -> vec3f {
  let a = vec3f(26.0, 71.0, 148.0);
  let b = vec3f(106.0, 158.0, 220.0);
  let c = vec3f(247.0, 247.0, 249.0);
  let d = vec3f(226.0, 128.0, 88.0);
  let e = vec3f(152.0, 26.0, 22.0);
  let x = clamp(t, -1.0, 1.0);
  var rgb = mix(d, e, (x - 0.45) / 0.55);
  if (x < -0.45) { rgb = mix(a, b, (x + 1.0) / 0.55); }
  else if (x < 0.0) { rgb = mix(b, c, (x + 0.45) / 0.45); }
  else if (x < 0.45) { rgb = mix(c, d, x / 0.45); }
  return rgb / 255.0;
}

fn sequential(t: f32) -> vec3f {
  let a = vec3f(250.0, 250.0, 252.0);
  let b = vec3f(152.0, 194.0, 232.0);
  let c = vec3f(46.0, 104.0, 178.0);
  let d = vec3f(16.0, 28.0, 66.0);
  let x = clamp(t, 0.0, 1.0);
  var rgb = mix(c, d, (x - 0.62) / 0.38);
  if (x < 0.3) { rgb = mix(a, b, x / 0.3); }
  else if (x < 0.62) { rgb = mix(b, c, (x - 0.3) / 0.32); }
  return rgb / 255.0;
}

const BODY = vec3f(51.0, 51.0, 51.0) / 255.0;
const RULE = vec3f(51.0, 51.0, 51.0) / 255.0;
const PAPER = vec3f(247.0, 247.0, 249.0) / 255.0;

const DASH_PX = 7.0;
const DASH_ON = 0.55;
const ARROW_SPAN = 0.5;
const HEAD_SPAN = 0.18;
const OUTLINE_INK = 0.45;

fn discInk(k: Disc, wx: f32, wy: f32, px: f32, grow: f32) -> f32 {
  let dx = wx - k.x;
  let dy = wy - k.y;
  let axial = k.ca * dx + k.sa * dy;
  let lateral = k.ca * dy - k.sa * dx;
  let half = 0.5 * k.span;
  let w = px + grow;

  let onSpan = 1.0 - smoothstep(half - px, half + px, abs(lateral));
  let dash = select(0.0, 1.0, fract(lateral / (DASH_PX * px)) < DASH_ON);
  var ink = dash * onSpan * (1.0 - smoothstep(w, w + px, abs(axial)));

  // same box distance as disc.ts
  let qx = abs(axial) - 0.5 * k.thickness;
  let qy = abs(lateral) - half;
  let phi = length(max(vec2f(qx, qy), vec2f(0.0))) + min(max(qx, qy), 0.0);
  ink = max(ink, OUTLINE_INK * (1.0 - smoothstep(w, w + px, abs(phi))));

  if (k.ct > 0.0) {
    let a0 = 0.5 * k.thickness;
    let head = HEAD_SPAN * k.span;
    let tip = a0 + ARROW_SPAN * k.span;
    let shaft = (1.0 - smoothstep(w, w + px, abs(lateral)))
      * step(a0, axial) * step(axial, tip - head);
    let taper = 0.5 * head * clamp((tip - axial) / head, 0.0, 1.0);
    let point = (1.0 - smoothstep(taper - px, taper + px, abs(lateral)))
      * step(tip - head, axial) * step(axial, tip);
    ink = max(ink, max(shaft, point));
  }
  return clamp(ink, 0.0, 1.0);
}

// device pixels per cell, above this cells are drawn flat with the grid on top
const GRID_MIN_PX = 16.0;
// same as VORTICITY_SPAN in render.ts
const VORTICITY_SPAN = 0.35;
const GRID_INK = 0.12;

fn gridCoverage(wx: f32, wy: f32, pxPerCell: f32) -> f32 {
  let fx = fract(wx / V.h);
  let fy = fract(wy / V.h);
  let near = min(min(fx, 1.0 - fx), min(fy, 1.0 - fy)) * pxPerCell;
  return 1.0 - smoothstep(0.0, 1.0, near);
}

fn smoothField(wx: f32, wy: f32) -> f32 {
  let gx = clamp(wx / V.h - 0.5, 0.0, f32(V.nx) - 1.0);
  let gy = clamp(wy / V.h - 0.5, 0.0, f32(V.ny) - 1.0);
  let i0 = i32(gx);
  let j0 = i32(gy);
  let i1 = min(i0 + 1, i32(V.nx) - 1);
  let j1 = min(j0 + 1, i32(V.ny) - 1);
  let a = mix(sampleField(i0, j0), sampleField(i1, j0), fract(gx));
  let b = mix(sampleField(i0, j1), sampleField(i1, j1), fract(gx));
  return mix(a, b, fract(gy));
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var corner = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(corner[vi], 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let wx = V.camX + pos.x / V.scale;
  let wy = V.camY + (V.canvasH - pos.y) / V.scale;

  // fwidth needs uniform control flow, so before any branch
  let c = chiAt(wx, wy);
  let w = max(fwidth(c), 1e-6);

  if (V.barPx > 0.0
      && pos.y >= V.barY && pos.y <= V.barY + 2.0
      && pos.x >= 16.0 && pos.x <= 16.0 + V.barPx) {
    return vec4f(RULE, 1.0);
  }
  if (wx < 0.0 || wx >= f32(V.nx) * V.h || wy < 0.0 || wy >= f32(V.ny) * V.h) {
    return vec4f(0.0);
  }

  let pxPerCell = V.h * V.scale;
  let blocks = pxPerCell >= GRID_MIN_PX;
  var value = 0.0;
  if (blocks) {
    value = sampleField(clamp(i32(wx / V.h), 0, i32(V.nx) - 1),
                        clamp(i32(wy / V.h), 0, i32(V.ny) - 1));
  } else {
    value = smoothField(wx, wy);
  }
  var r = max(range[0], 1e-9);
  if (V.field == 0u) { r = VORTICITY_SPAN * r; }
  var rgb = diverging(value / r);
  if (V.field == 1u) { rgb = sequential(value / r); }
  if (blocks) {
    rgb = mix(rgb, RULE, GRID_INK * gridCoverage(wx, wy, pxPerCell));
  }

  rgb = mix(rgb, BODY, c);
  rgb = mix(rgb, RULE, 1.0 - smoothstep(0.0, 1.5 * w, abs(c - 0.5)));

  if (V.nDisc > 0u) {
    let px = 1.0 / V.scale;
    var ink = 0.0;
    var halo = 0.0;
    for (var k = 0u; k < V.nDisc; k++) {
      ink = max(ink, discInk(discs[k], wx, wy, px, 0.0));
      halo = max(halo, discInk(discs[k], wx, wy, px, 1.5 * px));
    }
    rgb = mix(rgb, PAPER, 0.8 * halo);
    rgb = mix(rgb, RULE, ink);
  }
  return vec4f(rgb, 1.0);
}

var<workgroup> wField: atomic<u32>;
var<workgroup> wVel: atomic<u32>;
var<workgroup> wLeak: atomic<u32>;

// WGSL has no float atomicAdd, so each workgroup keeps its own sum
var<workgroup> wSum: array<f32, 64>;
var<workgroup> wCount: array<f32, 64>;

// Non-negative floats order like their bits, so an integer max works
@compute @workgroup_size(64)
fn reduce(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    atomicStore(&wField, 0u);
    atomicStore(&wVel, 0u);
    atomicStore(&wLeak, 0u);
  }
  workgroupBarrier();

  wSum[li] = 0.0;
  wCount[li] = 0.0;
  workgroupBarrier();

  let k = g.x;
  let nP = V.nx * V.ny;
  let nu = nU();
  let nv = V.nx * (V.ny + 1u);

  if (k < nP && chi[k] <= 0.5) {
    let i = i32(k / V.ny);
    let j = i32(k % V.ny);
    atomicMax(&wField, bitcast<u32>(abs(sampleField(i, j))));
  }
  if (k < nu) {
    let a = abs(vel[k]);
    atomicMax(&wVel, bitcast<u32>(a));
    if (chi[nP + k] > 0.5) {
      atomicMax(&wLeak, bitcast<u32>(a));
      wSum[li] = wSum[li] + a;
      wCount[li] = wCount[li] + 1.0;
    }
  }
  if (k < nv) {
    let a = abs(vel[nu + k]);
    atomicMax(&wVel, bitcast<u32>(a));
    if (chi[nP + nu + k] > 0.5) {
      atomicMax(&wLeak, bitcast<u32>(a));
      wSum[li] = wSum[li] + a;
      wCount[li] = wCount[li] + 1.0;
    }
  }

  workgroupBarrier();
  if (li == 0u) {
    atomicMax(&acc[0], atomicLoad(&wField));
    atomicMax(&acc[1], atomicLoad(&wVel));
    atomicMax(&acc[2], atomicLoad(&wLeak));
    var s = 0.0;
    var c = 0.0;
    for (var t = 0u; t < 64u; t++) {
      s = s + wSum[t];
      c = c + wCount[t];
    }
    partial[g.x / 64u] = vec2f(s, c);
  }
}

@compute @workgroup_size(1)
fn settle() {
  let raw = bitcast<f32>(atomicLoad(&acc[0]));
  let prev = settled[0];
  var next = raw;
  if (prev > 0.0) { next = mix(prev, raw, 0.15); }
  settled[0] = max(next, 1e-9);
  settled[1] = bitcast<f32>(atomicLoad(&acc[1]));
  settled[2] = bitcast<f32>(atomicLoad(&acc[2]));

  var s = 0.0;
  var c = 0.0;
  for (var i = 0u; i < arrayLength(&partial); i++) {
    s = s + partial[i].x;
    c = c + partial[i].y;
  }
  settled[3] = select(0.0, s / c, c > 0.0);
}
