// Same scheme as wakelab/solver.py apart from the SOR pressure solve

struct Params {
  nx: u32,
  ny: u32,
  h: f32,
  dt: f32,
  nu: f32,
  beta: f32,
  u_inf: f32,
  wall_sign: f32,  // +1 slip, -1 no-slip
  omega: f32,
  n_groups: u32,
  max_steps: u32,
  n_bodies: u32,
};

struct Step {
  index: u32,
  ab2: f32,   // 0 on the first step
  kick: f32,
};

override PARITY: u32 = 0u;  // red/black pass

// WebGPU guarantees 8 storage buffers per stage, so arrays share them
@group(0) @binding(0) var<uniform> P: Params;
@group(1) @binding(0) var<uniform> S: Step;
@group(0) @binding(1) var<storage, read_write> vel: array<f32>;      // u then v
@group(0) @binding(2) var<storage, read_write> rhsBuf: array<f32>;   // ru then rv
@group(0) @binding(3) var<storage, read_write> prevBuf: array<f32>;  // ruPrev then rvPrev
// decayU, decayV, kick, discU, discV, ownerU, ownerV
@group(0) @binding(4) var<storage, read> coef: array<f32>;
@group(0) @binding(5) var<storage, read_write> pres: array<f32>;
@group(0) @binding(6) var<storage, read_write> divg: array<f32>;
// total partials | force log | per-body partials | per-body force log
@group(0) @binding(7) var<storage, read_write> acc: array<f32>;

fn nU() -> u32 { return (P.nx + 1u) * P.ny; }
fn nV() -> u32 { return P.nx * (P.ny + 1u); }

fn iu(i: i32, j: i32) -> u32 { return u32(i) * P.ny + u32(j); }
fn iv(i: i32, j: i32) -> u32 { return nU() + u32(i) * (P.ny + 1u) + u32(j); }
fn ip(i: i32, j: i32) -> u32 { return u32(i) * P.ny + u32(j); }
fn iLog(k: u32) -> u32 { return P.n_groups * 2u + k; }

fn iOwnU(k: u32) -> u32 { return 2u * nU() + 3u * nV() + k; }
fn iOwnV(k: u32) -> u32 { return 3u * nU() + 3u * nV() + k; }

fn iBodyPart(b: u32, w: u32) -> u32 {
  return (P.n_groups + P.max_steps) * 2u + (b * P.n_groups + w) * 2u;
}

fn iBodyLog(step: u32, b: u32) -> u32 {
  return (P.n_groups + P.max_steps + P.n_bodies * P.n_groups) * 2u
       + (step * P.n_bodies + b) * 2u;
}

// out of range in j is a wall ghost
fn U(i: i32, j: i32) -> f32 {
  let ny = i32(P.ny);
  if (j < 0) { return P.wall_sign * vel[iu(i, 0)]; }
  if (j >= ny) { return P.wall_sign * vel[iu(i, ny - 1)]; }
  return vel[iu(i, j)];
}

// inlet ghost is -v, the outlet is zero gradient
fn V(i: i32, j: i32) -> f32 {
  let nx = i32(P.nx);
  if (i < 0) { return -vel[iv(0, j)]; }
  if (i >= nx) { return vel[iv(nx - 1, j)]; }
  return vel[iv(i, j)];
}

fn PR(i: i32, j: i32) -> f32 { return pres[ip(i, j)]; }

@compute @workgroup_size(8, 8)
fn rhs(@builtin(global_invocation_id) g: vec3<u32>) {
  let nx = i32(P.nx);
  let ny = i32(P.ny);
  let i = i32(g.x);
  let j = i32(g.y);
  let h = P.h;
  let b = 0.5 * P.beta;

  if (i >= 1 && i < nx && j < ny) {
    let ucR = 0.5 * (U(i, j) + U(i + 1, j));
    let ucL = 0.5 * (U(i - 1, j) + U(i, j));
    var fR = ucR * ucR - b * abs(ucR) * (U(i + 1, j) - U(i, j));
    var fL = ucL * ucL - b * abs(ucL) * (U(i, j) - U(i - 1, j));

    let vT = 0.5 * (V(i - 1, j + 1) + V(i, j + 1));
    let vB = 0.5 * (V(i - 1, j) + V(i, j));
    let uT = 0.5 * (U(i, j) + U(i, j + 1));
    let uB = 0.5 * (U(i, j - 1) + U(i, j));
    let gT = vT * uT - b * abs(vT) * (U(i, j + 1) - U(i, j));
    let gB = vB * uB - b * abs(vB) * (U(i, j) - U(i, j - 1));

    let lap = (U(i - 1, j) - 2.0 * U(i, j) + U(i + 1, j)
             + U(i, j - 1) - 2.0 * U(i, j) + U(i, j + 1)) / (h * h);
    rhsBuf[iu(i, j)] = P.nu * lap - (fR - fL) / h - (gT - gB) / h;
  }

  if (i < nx && j >= 1 && j < ny) {
    let vcT = 0.5 * (V(i, j) + V(i, j + 1));
    let vcB = 0.5 * (V(i, j - 1) + V(i, j));
    let fT = vcT * vcT - b * abs(vcT) * (V(i, j + 1) - V(i, j));
    let fB = vcB * vcB - b * abs(vcB) * (V(i, j) - V(i, j - 1));

    let uR = 0.5 * (U(i + 1, j - 1) + U(i + 1, j));
    let uL = 0.5 * (U(i, j - 1) + U(i, j));
    let vR = 0.5 * (V(i, j) + V(i + 1, j));
    let vL = 0.5 * (V(i - 1, j) + V(i, j));
    let gR = uR * vR - b * abs(uR) * (V(i + 1, j) - V(i, j));
    let gL = uL * vL - b * abs(uL) * (V(i, j) - V(i - 1, j));

    let lap = (V(i - 1, j) - 2.0 * V(i, j) + V(i + 1, j)
             + V(i, j - 1) - 2.0 * V(i, j) + V(i, j + 1)) / (h * h);
    rhsBuf[iv(i, j)] = P.nu * lap - (fT - fB) / h - (gR - gL) / h;
  }
}

@compute @workgroup_size(8, 8)
fn advance(@builtin(global_invocation_id) g: vec3<u32>) {
  let nx = i32(P.nx);
  let ny = i32(P.ny);
  let i = i32(g.x);
  let j = i32(g.y);
  let w1 = 1.0 + 0.5 * S.ab2;
  let w0 = 0.5 * S.ab2;

  if (i >= 1 && i < nx && j < ny) {
    let k = iu(i, j);
    vel[k] = vel[k] + P.dt * (w1 * rhsBuf[k] - w0 * prevBuf[k])
           + P.dt * coef[nU() + 2u * nV() + k];
  }
  if (i < nx && j >= 1 && j < ny) {
    let k = iv(i, j);
    vel[k] = vel[k] + P.dt * (w1 * rhsBuf[k] - w0 * prevBuf[k])
           + P.dt * S.kick * coef[nU() + nV() + (k - nU())]
           + P.dt * coef[2u * nU() + 2u * nV() + (k - nU())];
  }
}

@compute @workgroup_size(64)
fn outflow(@builtin(global_invocation_id) g: vec3<u32>) {
  let j = i32(g.x);
  if (j >= i32(P.ny)) { return; }
  let nx = i32(P.nx);
  let a = vel[iu(nx, j)];
  let bb = vel[iu(nx - 1, j)];
  vel[iu(nx, j)] = a - P.dt * P.u_inf * (a - bb) / P.h;
}

const WG: u32 = 64u;
var<workgroup> scratch: array<vec2<f32>, WG>;

@compute @workgroup_size(WG)
fn penalise(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(workgroup_id) wid: vec3<u32>) {
  let k = gid.x;

  var d = vec2<f32>(0.0, 0.0);
  if (k < nU()) {
    let before = vel[k];
    let after = before * coef[k];
    vel[k] = after;
    d.x = before - after;
  }
  if (k < nV()) {
    let m = nU() + k;
    let before = vel[m];
    let after = before * coef[m];
    vel[m] = after;
    d.y = before - after;
  }

  scratch[lid.x] = d;
  workgroupBarrier();
  var stride = WG / 2u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { scratch[lid.x] = scratch[lid.x] + scratch[lid.x + stride]; }
    stride = stride / 2u;
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    acc[wid.x * 2u] = scratch[0].x;
    acc[wid.x * 2u + 1u] = scratch[0].y;
  }
}

@compute @workgroup_size(WG)
fn reduceForce(@builtin(local_invocation_id) lid: vec3<u32>) {
  var sum = vec2<f32>(0.0, 0.0);
  var k = lid.x;
  loop {
    if (k >= P.n_groups) { break; }
    sum = sum + vec2<f32>(acc[k * 2u], acc[k * 2u + 1u]);
    k = k + WG;
  }
  scratch[lid.x] = sum;
  workgroupBarrier();
  var stride = WG / 2u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { scratch[lid.x] = scratch[lid.x] + scratch[lid.x + stride]; }
    stride = stride / 2u;
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    // adds up over the penalty_iters passes
    let scale = P.h * P.h / P.dt;
    acc[iLog(S.index * 2u)] += scratch[0].x * scale;
    acc[iLog(S.index * 2u + 1u)] += scratch[0].y * scale;
  }
}

// has to run before penalise, coef underflows to zero inside a body
@compute @workgroup_size(WG)
fn partialBody(@builtin(global_invocation_id) gid: vec3<u32>,
               @builtin(local_invocation_id) lid: vec3<u32>,
               @builtin(workgroup_id) wid: vec3<u32>) {
  let k = gid.x;
  var d = vec2<f32>(0.0, 0.0);
  var own = vec2<u32>(0xffffffffu, 0xffffffffu);  // no body
  if (k < nU()) {
    d.x = vel[k] * (1.0 - coef[k]);
    own.x = u32(coef[iOwnU(k)]);
  }
  if (k < nV()) {
    let m = nU() + k;
    d.y = vel[m] * (1.0 - coef[m]);
    own.y = u32(coef[iOwnV(k)]);
  }

  for (var b = 0u; b < P.n_bodies; b = b + 1u) {
    var mine = vec2<f32>(0.0, 0.0);
    if (own.x == b) { mine.x = d.x; }
    if (own.y == b) { mine.y = d.y; }
    scratch[lid.x] = mine;
    workgroupBarrier();
    var stride = WG / 2u;
    loop {
      if (stride == 0u) { break; }
      if (lid.x < stride) { scratch[lid.x] = scratch[lid.x] + scratch[lid.x + stride]; }
      stride = stride / 2u;
      workgroupBarrier();
    }
    if (lid.x == 0u) {
      acc[iBodyPart(b, wid.x)] = scratch[0].x;
      acc[iBodyPart(b, wid.x) + 1u] = scratch[0].y;
    }
    workgroupBarrier();  // scratch gets reused
  }
}

@compute @workgroup_size(WG)
fn reduceBodies(@builtin(local_invocation_id) lid: vec3<u32>) {
  let scale = P.h * P.h / P.dt;
  for (var b = 0u; b < P.n_bodies; b = b + 1u) {
    var sum = vec2<f32>(0.0, 0.0);
    var k = lid.x;
    loop {
      if (k >= P.n_groups) { break; }
      sum = sum + vec2<f32>(acc[iBodyPart(b, k)], acc[iBodyPart(b, k) + 1u]);
      k = k + WG;
    }
    scratch[lid.x] = sum;
    workgroupBarrier();
    var stride = WG / 2u;
    loop {
      if (stride == 0u) { break; }
      if (lid.x < stride) { scratch[lid.x] = scratch[lid.x] + scratch[lid.x + stride]; }
      stride = stride / 2u;
      workgroupBarrier();
    }
    if (lid.x == 0u) {
      acc[iBodyLog(S.index, b)] += scratch[0].x * scale;
      acc[iBodyLog(S.index, b) + 1u] += scratch[0].y * scale;
    }
    workgroupBarrier();
  }
}

@compute @workgroup_size(8, 8)
fn divergence(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = i32(g.x);
  let j = i32(g.y);
  if (i >= i32(P.nx) || j >= i32(P.ny)) { return; }
  divg[ip(i, j)] = (vel[iu(i + 1, j)] - vel[iu(i, j)]) / P.h
                 + (vel[iv(i, j + 1)] - vel[iv(i, j)]) / P.h;
}

// Neumann at the inlet and walls, Dirichlet on the outlet face
@compute @workgroup_size(8, 8)
fn sor(@builtin(global_invocation_id) g: vec3<u32>) {
  let nx = i32(P.nx);
  let ny = i32(P.ny);
  let i = i32(g.x);
  let j = i32(g.y);
  if (i >= nx || j >= ny) { return; }
  if ((u32(i + j) & 1u) != PARITY) { return; }

  var s = 0.0;
  var diag = 4.0;

  if (i == 0) { diag = diag - 1.0; } else { s = s + PR(i - 1, j); }
  if (i == nx - 1) { diag = diag + 1.0; } else { s = s + PR(i + 1, j); }
  if (j == 0) { diag = diag - 1.0; } else { s = s + PR(i, j - 1); }
  if (j == ny - 1) { diag = diag - 1.0; } else { s = s + PR(i, j + 1); }

  let gs = (s - P.h * P.h * divg[ip(i, j)] / P.dt) / diag;
  let k = ip(i, j);
  pres[k] = pres[k] + P.omega * (gs - pres[k]);
}

@compute @workgroup_size(8, 8)
fn correct(@builtin(global_invocation_id) g: vec3<u32>) {
  let nx = i32(P.nx);
  let ny = i32(P.ny);
  let i = i32(g.x);
  let j = i32(g.y);
  if (j >= ny) { return; }

  if (i >= 1 && i < nx) {
    vel[iu(i, j)] = vel[iu(i, j)] - P.dt * (PR(i, j) - PR(i - 1, j)) / P.h;
  }
  // outlet ghost is -p[nx-1], as in sor()
  if (i == nx) {
    vel[iu(nx, j)] = vel[iu(nx, j)] - P.dt * (-2.0 * PR(nx - 1, j)) / P.h;
  }
  if (i < nx && j >= 1) {
    vel[iv(i, j)] = vel[iv(i, j)] - P.dt * (PR(i, j) - PR(i, j - 1)) / P.h;
  }
}
