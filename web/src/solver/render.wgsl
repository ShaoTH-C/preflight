struct View {
  nx: u32,
  ny: u32,
  field: u32,   // 0 vorticity, 1 speed, 2 pressure
  dark: u32,
  h: f32,
  uinf: f32,
  camX: f32,
  camY: f32,
  scale: f32,
  barPx: f32,
  canvasW: f32,
  canvasH: f32,
};

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> vel: array<f32>;
@group(0) @binding(2) var<storage, read> pres: array<f32>;
// [chi at centres | chi at u faces | chi at v faces]
@group(0) @binding(3) var<storage, read> chi: array<f32>;
@group(0) @binding(4) var<storage, read_write> acc: array<atomic<u32>, 3>;
@group(0) @binding(5) var<storage, read_write> settled: array<f32, 4>;
@group(0) @binding(6) var<storage, read> range: array<f32, 4>;

fn nU() -> u32 { return (V.nx + 1u) * V.ny; }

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

fn diverging(t: f32, dark: bool) -> vec3f {
  var a = vec3f(26.0, 71.0, 148.0);
  var b = vec3f(106.0, 158.0, 220.0);
  var c = vec3f(247.0, 247.0, 249.0);
  var d = vec3f(226.0, 128.0, 88.0);
  var e = vec3f(152.0, 26.0, 22.0);
  if (dark) {
    a = vec3f(96.0, 168.0, 255.0);
    b = vec3f(42.0, 92.0, 156.0);
    c = vec3f(17.0, 20.0, 26.0);
    d = vec3f(152.0, 72.0, 42.0);
    e = vec3f(255.0, 138.0, 88.0);
  }
  let x = clamp(t, -1.0, 1.0);
  var rgb = mix(d, e, (x - 0.45) / 0.55);
  if (x < -0.45) { rgb = mix(a, b, (x + 1.0) / 0.55); }
  else if (x < 0.0) { rgb = mix(b, c, (x + 0.45) / 0.45); }
  else if (x < 0.45) { rgb = mix(c, d, x / 0.45); }
  return rgb / 255.0;
}

fn sequential(t: f32, dark: bool) -> vec3f {
  var a = vec3f(250.0, 250.0, 252.0);
  var b = vec3f(152.0, 194.0, 232.0);
  var c = vec3f(46.0, 104.0, 178.0);
  var d = vec3f(16.0, 28.0, 66.0);
  if (dark) {
    a = vec3f(12.0, 15.0, 20.0);
    b = vec3f(26.0, 82.0, 108.0);
    c = vec3f(52.0, 158.0, 142.0);
    d = vec3f(198.0, 214.0, 152.0);
  }
  let x = clamp(t, 0.0, 1.0);
  var rgb = mix(c, d, (x - 0.62) / 0.38);
  if (x < 0.3) { rgb = mix(a, b, x / 0.3); }
  else if (x < 0.62) { rgb = mix(b, c, (x - 0.3) / 0.32); }
  return rgb / 255.0;
}

fn bodyColour(dark: bool) -> vec3f {
  if (dark) { return vec3f(126.0, 136.0, 150.0) / 255.0; }
  return vec3f(58.0, 64.0, 74.0) / 255.0;
}

fn outline(dark: bool) -> vec3f {
  if (dark) { return vec3f(223.0, 228.0, 236.0) / 255.0; }
  return vec3f(15.0, 18.0, 22.0) / 255.0;
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  var corner = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(corner[vi], 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  if (V.barPx > 0.0) {
    let top = V.canvasH - 18.0;
    if (pos.y >= top && pos.y <= top + 2.0 && pos.x >= 16.0 && pos.x <= 16.0 + V.barPx) {
      return vec4f(outline(V.dark != 0u), 1.0);
    }
  }

  let wx = V.camX + pos.x / V.scale;
  let wy = V.camY + (V.canvasH - pos.y) / V.scale;
  if (wx < 0.0 || wx >= f32(V.nx) * V.h || wy < 0.0 || wy >= f32(V.ny) * V.h) {
    return vec4f(0.0);
  }

  let i = clamp(i32(wx / V.h), 0, i32(V.nx) - 1);
  let j = clamp(i32(wy / V.h), 0, i32(V.ny) - 1);
  let dark = V.dark != 0u;
  if (chi[u32(i) * V.ny + u32(j)] > 0.5) { return vec4f(bodyColour(dark), 1.0); }

  let value = sampleField(i, j);
  let r = max(range[0], 1e-9);
  if (V.field == 1u) { return vec4f(sequential(value / r, dark), 1.0); }
  return vec4f(diverging(value / r, dark), 1.0);
}

var<workgroup> wField: atomic<u32>;
var<workgroup> wVel: atomic<u32>;
var<workgroup> wLeak: atomic<u32>;

// Non-negative floats order like their bits, so an integer max works
@compute @workgroup_size(64)
fn reduce(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    atomicStore(&wField, 0u);
    atomicStore(&wVel, 0u);
    atomicStore(&wLeak, 0u);
  }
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
    if (chi[nP + k] > 0.5) { atomicMax(&wLeak, bitcast<u32>(a)); }
  }
  if (k < nv) {
    let a = abs(vel[nu + k]);
    atomicMax(&wVel, bitcast<u32>(a));
    if (chi[nP + nu + k] > 0.5) { atomicMax(&wLeak, bitcast<u32>(a)); }
  }

  workgroupBarrier();
  if (li == 0u) {
    atomicMax(&acc[0], atomicLoad(&wField));
    atomicMax(&acc[1], atomicLoad(&wVel));
    atomicMax(&acc[2], atomicLoad(&wLeak));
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
}
