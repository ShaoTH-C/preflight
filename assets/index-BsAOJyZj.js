(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const r of document.querySelectorAll('link[rel="modulepreload"]'))i(r);new MutationObserver(r=>{for(const s of r)if(s.type==="childList")for(const o of s.addedNodes)o.tagName==="LINK"&&o.rel==="modulepreload"&&i(o)}).observe(document,{childList:!0,subtree:!0});function n(r){const s={};return r.integrity&&(s.integrity=r.integrity),r.referrerPolicy&&(s.referrerPolicy=r.referrerPolicy),r.crossOrigin==="use-credentials"?s.credentials="include":r.crossOrigin==="anonymous"?s.credentials="omit":s.credentials="same-origin",s}function i(r){if(r.ep)return;r.ep=!0;const s=n(r);fetch(r.href,s)}})();const Lt=3,be=["OK","MARGINAL","UNVALIDATED","INVALID"];function ke(e){return e.ref??(e.kind==="naca"?"chord":"frontal")}function ut(e){if(!(e>=0&&e<1))throw new Error(`momentum theory needs 0 <= ct < 1, got ${e}`);const t=(1-Math.sqrt(1-e))/2;return e/(1-t)}function U(e){return[...e.body?[e.body]:[],...e.extra??[]]}const It={convection:"blend",blend:.1,ib:"brinkman",eta:1e-4,poisson_tol:1e-9,poisson_max_iter:2e3,penalty_iters:4,trigger_t:2,trigger_amp:.1};function Ue(e){let t="OK";for(const n of e)be.indexOf(n.status)>be.indexOf(t)&&(t=n.status);return t}function Le(e){return e.kind==="cavity"?e.domain.lx:e.body?e.body.d:e.disks[0].span}function ft(e){return e.flow.u_inf*Le(e)/e.flow.re}function O(e){return e.domain.lx/e.domain.nx}function pt(e,t,n){if(n===0)return[e,t];const i=n*Math.PI/180,r=Math.cos(i),s=Math.sin(i);return[r*e-s*t,s*e+r*t]}function gt(e){const t=new Array(e);for(let n=0;n<e;n++)t[n]=.5*(1-Math.cos(Math.PI*n/(e-1)));return t}function mt(e,t){const n=e.map(i=>5*t*(.2969*Math.sqrt(i)-.126*i-.3516*i*i+.2843*i**3-.1036*i**4));return n[n.length-1]=0,n}function yt(e,t,n,i){const r=[],s=[];for(let o=0;o<e.length;o++){const a=Math.atan(i[o]);r.push([e[o]-t[o]*Math.sin(a),n[o]+t[o]*Math.cos(a)]),s.push([e[o]+t[o]*Math.sin(a),n[o]-t[o]*Math.cos(a)])}return[...r.reverse(),...s.slice(1)]}function Dt(e,t=200){if(!/^\d{4}$/.test(e))throw new Error(`not a 4-digit NACA code: ${e}`);const n=Number(e[0])/100,i=Number(e[1])/10,r=Number(e.slice(2))/100;if(r===0)throw new Error(`NACA ${e} has no thickness: the two surfaces coincide and the outline encloses nothing`);const s=gt(t),o=mt(s,r),a=new Array(t).fill(0),l=new Array(t).fill(0);if(n!==0&&i!==0)for(let d=0;d<t;d++){const h=s[d];h<i?(a[d]=n/(i*i)*(2*i*h-h*h),l[d]=2*n/(i*i)*(i-h)):(a[d]=n/(1-i)**2*(1-2*i+2*i*h-h*h),l[d]=2*n/(1-i)**2*(i-h))}return yt(s,o,a,l)}const we={210:[.05,.058,361.4],220:[.1,.126,51.64],230:[.15,.2025,15.957],240:[.2,.29,6.643],250:[.25,.391,3.23],221:[.1,.13,51.99],231:[.15,.217,15.793],241:[.2,.318,6.52],251:[.25,.441,3.191]};function Tt(e,t=200){if(!/^\d{5}$/.test(e))throw new Error(`not a 5-digit NACA code: ${e}`);const n=we[e.slice(0,3)];if(!n)throw new Error(`no published mean line ${e.slice(0,3)}; have ${Object.keys(we).sort().join(" ")}`);const[i,r,s]=n,o=Number(e.slice(3))/100;if(o===0)throw new Error(`NACA ${e} has no thickness: the two surfaces coincide and the outline encloses nothing`);const a=gt(t),l=mt(a,o),d=new Array(t),h=new Array(t);if(e[2]==="1"){const c=(3*(r-i)**2-r**3)/(1-r)**3,u=-c*(1-r)**3-r**3;for(let g=0;g<t;g++){const p=a[g],m=-c*(1-r)**3*p-r**3*p+r**3,w=p<r?1:c;d[g]=s/6*(w*(p-r)**3+m),h[g]=s/6*(3*w*(p-r)**2+u)}}else for(let c=0;c<t;c++){const u=a[c];d[c]=s/6*(u<r?u**3-3*r*u*u+r*r*(3-r)*u:r**3*(1-u)),h[c]=s/6*(u<r?3*u*u-6*r*u+r*r*(3-r):-(r**3))}return yt(a,l,d,h)}function H(e){if(!(e.aspect>0))throw new Error(`${e.kind} needs aspect > 0, got ${e.aspect}`);return e.aspect}const Ke=128;function Ft(e){if(!e?.length)throw new Error("polygon body needs points");if(e.length<3)throw new Error(`a polygon needs 3 points, got ${e.length}`);for(let t=0;t<e.length;t++){const n=e[t];if(n?.length!==2)throw new Error(`polygon points must be pairs, point ${t} has ${n?.length}`);if(!Number.isFinite(n[0])||!Number.isFinite(n[1]))throw new Error(`polygon point ${t} is not finite: (${n[0]}, ${n[1]})`)}return e}function q(e){if(e.kind==="naca"){const t=e.naca??"0012";return(t.length===5?Tt:Dt)(t).map(([i,r])=>[i-.5,r])}if(e.kind==="polygon")return Ft(e.points);if(e.kind==="rect"){const t=.5*H(e);return[[-.5,-t],[.5,-t],[.5,t],[-.5,t]]}if(e.kind==="ellipse"){const t=.5*H(e),n=[];for(let i=0;i<Ke;i++){const r=2*Math.PI*i/Ke;n.push([.5*Math.cos(r),t*Math.sin(r)])}return n}return null}const Vt=12;function Gt(e,t,n,i){let r=Math.abs(e),s=Math.abs(t);n<i&&([r,s,n,i]=[s,r,i,n]);const o=(n/i)**2,a=o-1,l=o*r/n,d=n*n-i*i;let h;if(s===0){const c=Math.min(1,Math.max(0,n*r/d));h=n*r<d?Math.hypot(n*c-r,i*Math.sqrt(1-c*c)):Math.abs(r-n)}else{const c=s/i;let u=Math.max(c,l-a);for(let g=0;g<Vt;g++){const p=u+a,m=l/p,w=c/u,x=m*m+w*w-1;u+=x/(2*(m*m/p+w*w/u))}h=Math.hypot(o*r/(u+a)-r,s/u-s)}return(r/n)**2+(s/i)**2<1?-h:h}function Ot(e,t,n){let i=(e-n[0][0])**2+(t-n[0][1])**2,r=1;for(let s=0;s<n.length;s++){const o=(s+1)%n.length,a=n[o][0]-n[s][0],l=n[o][1]-n[s][1],d=e-n[s][0],h=t-n[s][1],c=a*a+l*l,u=c>0?Math.min(1,Math.max(0,(d*a+h*l)/c)):0,g=d-a*u,p=h-l*u;i=Math.min(i,g*g+p*p);const m=t>=n[s][1],w=t<n[o][1],x=a*h>l*d;(m&&w&&x||!m&&!w&&!x)&&(r=-r)}return r*Math.sqrt(i)}function Ie(e,t,n,i){const[r,s]=pt(t-e.x,n-e.y,e.angle_deg),o=r/e.d,a=s/e.d;if(e.kind==="circle")return(Math.hypot(o,a)-.5)*e.d;if(e.kind==="ellipse"){const l=.5*H(e);return l===.5?(Math.hypot(o,a)-.5)*e.d:Gt(o,a,.5,l)*e.d}if(e.kind==="square"||e.kind==="rect"){const l=e.kind==="rect"?.5*H(e):.5,d=Math.abs(o)-.5,h=Math.abs(a)-l,c=Math.hypot(Math.max(d,0),Math.max(h,0)),u=Math.min(Math.max(d,h),0);return(c+u)*e.d}return Ot(o,a,i??q(e))*e.d}function vt(e,t){return!t||e.kind!=="naca"&&e.kind!=="polygon"?1/0:e.d*t.reduce((n,[i,r])=>Math.max(n,Math.hypot(i,r)),0)}function oe(e,t,n,i){const r=Array.isArray(e)?e:[e],s=r.map(l=>q(l)),o=r.map((l,d)=>vt(l,s[d])),a=new Float32Array(t.length*n.length);for(let l=0;l<t.length;l++)for(let d=0;d<n.length;d++){let h=1/0;for(let c=0;c<r.length;c++)(t[l]-r[c].x)**2+(n[d]-r[c].y)**2>(o[c]+i)**2||(h=Math.min(h,Ie(r[c],t[l],n[d],s[c])));a[l*n.length+d]=Math.min(1,Math.max(0,.5-h/i))}return a}function qt(e){if(e.kind==="circle")return Math.PI*(e.d/2)**2;if(e.kind==="square")return e.d*e.d;if(e.kind==="ellipse")return Math.PI/4*H(e)*e.d*e.d;if(e.kind==="rect")return H(e)*e.d*e.d;const t=q(e);let n=0;for(let i=0;i<t.length;i++){const r=(i+1)%t.length;n+=t[i][0]*t[r][1]-t[i][1]*t[r][0]}return Math.abs(n)/2*e.d*e.d}function Xe(e){return ke(e)==="chord"?e.d:Wt(e)}function Wt(e){if(e.kind==="circle")return e.d;const t=e.angle_deg*Math.PI/180;if(e.kind==="square")return e.d*(Math.abs(Math.cos(t))+Math.abs(Math.sin(t)));if(e.kind==="rect")return e.d*(Math.abs(Math.sin(t))+H(e)*Math.abs(Math.cos(t)));if(e.kind==="ellipse")return e.d*Math.hypot(Math.sin(t),H(e)*Math.cos(t));const n=q(e);let i=1/0,r=-1/0;for(const[s,o]of n){const[,a]=pt(s,o,-e.angle_deg);i=Math.min(i,a),r=Math.max(r,a)}return(r-i)*e.d}function G(e,t,n){const i=new Float64Array(e);for(let r=0;r<e;r++)i[r]=n?r*t:(r+.5)*t;return i}const Yt=/^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/,zt=/^\s*(?:naca[\s\-_]*)?(\d{4,5})\s*$/i,he=1e-6,Ht=5;function Re(e){const t=e.split(/\s+/).filter(r=>r.length>0);if(t.length!==2||!t.every(r=>Yt.test(r)))return null;const n=Number(t[0]),i=Number(t[1]);return Number.isFinite(n)&&Number.isFinite(i)?[n,i]:null}function Je(e){return e.map(([t,n])=>{const i=Re(n);if(!i)throw new Error(`line ${t}: not a coordinate pair: ${JSON.stringify(n)}`);return i})}function Kt(e,t){if(!e.every(n=>Math.abs(n-Math.round(n))<1e-6&&n>=3))return!1;if(Math.round(e[0])+Math.round(e[1])!==t)throw new Error(`header reads as ${e[0]} + ${e[1]} surface points but the file has ${t} coordinate lines`);return!0}function Xt(e){let t=e.split(/\r\n|\n|\r/).map((u,g)=>[g+1,u.trim()]).filter(([,u])=>u.length>0);if(t.length===0)throw new Error("no data in airfoil file");let n="";Re(t[0][1])===null&&(n=t[0][1],t=t.slice(1));const i=t.length>0?Re(t[0][1]):null;let r;if(i!==null&&Kt(i,t.length-1)){const u=Je(t.slice(1)),g=Math.round(i[0]);r=[...u.slice(0,g).reverse(),...u.slice(g)]}else r=Je(t);if(r.length<20)throw new Error(`${r.length} points is too few to resolve a section`);const s=[];let o=1/0,a=-1/0;for(const[u]of r)o=Math.min(o,u),a=Math.max(a,u);const l=a-o;if(l<=0)throw new Error("all points share one x; this is not an airfoil");(Math.abs(l-1)>he||Math.abs(o)>he)&&(r=r.map(([u,g])=>[(u-o)/l,g/l]),s.push("scaled"));const d=Math.hypot(r[0][0]-r[r.length-1][0],r[0][1]-r[r.length-1][1])<=he,h=r.filter((u,g)=>g===r.length-1&&d?!1:g===0||Math.hypot(u[0]-r[g-1][0],u[1]-r[g-1][1])>he);h.length!==r.length&&(r=h,s.push("deduped")),d||s.push("te_closed");let c=0;for(let u=0;u<r.length;u++){const g=(u+1)%r.length;c+=r[u][0]*r[g][1]-r[u][1]*r[g][0]}return c<0&&(r=r.slice().reverse(),s.push("reversed")),{name:n,points:r.map(([u,g])=>[u-.5,g]),fixes:s}}function De(e){const t=zt.exec(e);if(!t)return null;const n=t[1];return n.endsWith("00")?null:n.length===5?we[n.slice(0,3)]?{kind:"naca5",code:n}:null:{kind:"naca4",code:n}}function Jt(e){return e.split(/\r\n|\n|\r/).filter(t=>t.trim()).length>Ht}function Qe(e,t,n,i){const r=e.angle_deg*Math.PI/180,s=Math.cos(r),o=Math.sin(r),a=new Float64Array(t.length*n.length);for(let l=0;l<t.length;l++){const d=t[l]-e.x;for(let h=0;h<n.length;h++){const c=n[h]-e.y,u=s*d+o*c,g=s*c-o*d,p=Math.abs(u)-.5*e.thickness,m=Math.abs(g)-.5*e.span,w=Math.hypot(Math.max(p,0),Math.max(m,0))+Math.min(Math.max(p,m),0);a[l*n.length+h]=Math.min(1,Math.max(0,.5-w/i))}}return a}function Qt(e,t,n,i,r,s,o,a,l){const d=new Float64Array((t+1)*n),h=new Float64Array(t*(n+1));for(const c of e){const u=c.angle_deg*Math.PI/180,g=.5*r**2*c.ct*c.span,p=Qe(c,s,o,i),m=Qe(c,a,l,i);for(let y=0;y<n;y++)p[y]=0,p[t*n+y]=0;for(let y=0;y<t;y++)m[y*(n+1)]=0,m[y*(n+1)+n]=0;let w=0;for(const y of p)w+=y;let x=0;for(const y of m)x+=y;if(w*=i*i,x*=i*i,w===0||x===0)throw new Error(`disc at (${c.x}, ${c.y}) covers no interior cell: its span and thickness are ${c.span/i} and ${c.thickness/i} cells`);const k=g*Math.cos(u)/w,v=g*Math.sin(u)/x;for(let y=0;y<d.length;y++)d[y]+=k*p[y];for(let y=0;y<h.length;y++)h[y]+=v*m[y]}return{fu:d,fv:h}}const Zt=`// Same scheme as wakelab/solver.py apart from the SOR pressure solve\r
\r
struct Params {\r
  nx: u32,\r
  ny: u32,\r
  h: f32,\r
  dt: f32,\r
  nu: f32,\r
  beta: f32,\r
  u_inf: f32,\r
  wall_sign: f32,  // +1 slip, -1 no-slip\r
  omega: f32,\r
  n_groups: u32,\r
  max_steps: u32,\r
  n_bodies: u32,\r
};\r
\r
struct Step {\r
  index: u32,\r
  ab2: f32,   // 0 on the first step\r
  kick: f32,\r
};\r
\r
override PARITY: u32 = 0u;  // red/black pass\r
\r
// WebGPU guarantees 8 storage buffers per stage, so arrays share them\r
@group(0) @binding(0) var<uniform> P: Params;\r
@group(1) @binding(0) var<uniform> S: Step;\r
@group(0) @binding(1) var<storage, read_write> vel: array<f32>;      // u then v\r
@group(0) @binding(2) var<storage, read_write> rhsBuf: array<f32>;   // ru then rv\r
@group(0) @binding(3) var<storage, read_write> prevBuf: array<f32>;  // ruPrev then rvPrev\r
// decayU, decayV, kick, discU, discV, ownerU, ownerV\r
@group(0) @binding(4) var<storage, read> coef: array<f32>;\r
@group(0) @binding(5) var<storage, read_write> pres: array<f32>;\r
@group(0) @binding(6) var<storage, read_write> divg: array<f32>;\r
// total partials | force log | per-body partials | per-body force log\r
@group(0) @binding(7) var<storage, read_write> acc: array<f32>;\r
\r
fn nU() -> u32 { return (P.nx + 1u) * P.ny; }\r
fn nV() -> u32 { return P.nx * (P.ny + 1u); }\r
\r
fn iu(i: i32, j: i32) -> u32 { return u32(i) * P.ny + u32(j); }\r
fn iv(i: i32, j: i32) -> u32 { return nU() + u32(i) * (P.ny + 1u) + u32(j); }\r
fn ip(i: i32, j: i32) -> u32 { return u32(i) * P.ny + u32(j); }\r
fn iLog(k: u32) -> u32 { return P.n_groups * 2u + k; }\r
\r
fn iOwnU(k: u32) -> u32 { return 2u * nU() + 3u * nV() + k; }\r
fn iOwnV(k: u32) -> u32 { return 3u * nU() + 3u * nV() + k; }\r
\r
fn iBodyPart(b: u32, w: u32) -> u32 {\r
  return (P.n_groups + P.max_steps) * 2u + (b * P.n_groups + w) * 2u;\r
}\r
\r
fn iBodyLog(step: u32, b: u32) -> u32 {\r
  return (P.n_groups + P.max_steps + P.n_bodies * P.n_groups) * 2u\r
       + (step * P.n_bodies + b) * 2u;\r
}\r
\r
// out of range in j is a wall ghost\r
fn U(i: i32, j: i32) -> f32 {\r
  let ny = i32(P.ny);\r
  if (j < 0) { return P.wall_sign * vel[iu(i, 0)]; }\r
  if (j >= ny) { return P.wall_sign * vel[iu(i, ny - 1)]; }\r
  return vel[iu(i, j)];\r
}\r
\r
// inlet ghost is -v, the outlet is zero gradient\r
fn V(i: i32, j: i32) -> f32 {\r
  let nx = i32(P.nx);\r
  if (i < 0) { return -vel[iv(0, j)]; }\r
  if (i >= nx) { return vel[iv(nx - 1, j)]; }\r
  return vel[iv(i, j)];\r
}\r
\r
fn PR(i: i32, j: i32) -> f32 { return pres[ip(i, j)]; }\r
\r
@compute @workgroup_size(8, 8)\r
fn rhs(@builtin(global_invocation_id) g: vec3<u32>) {\r
  let nx = i32(P.nx);\r
  let ny = i32(P.ny);\r
  let i = i32(g.x);\r
  let j = i32(g.y);\r
  let h = P.h;\r
  let b = 0.5 * P.beta;\r
\r
  if (i >= 1 && i < nx && j < ny) {\r
    let ucR = 0.5 * (U(i, j) + U(i + 1, j));\r
    let ucL = 0.5 * (U(i - 1, j) + U(i, j));\r
    var fR = ucR * ucR - b * abs(ucR) * (U(i + 1, j) - U(i, j));\r
    var fL = ucL * ucL - b * abs(ucL) * (U(i, j) - U(i - 1, j));\r
\r
    let vT = 0.5 * (V(i - 1, j + 1) + V(i, j + 1));\r
    let vB = 0.5 * (V(i - 1, j) + V(i, j));\r
    let uT = 0.5 * (U(i, j) + U(i, j + 1));\r
    let uB = 0.5 * (U(i, j - 1) + U(i, j));\r
    let gT = vT * uT - b * abs(vT) * (U(i, j + 1) - U(i, j));\r
    let gB = vB * uB - b * abs(vB) * (U(i, j) - U(i, j - 1));\r
\r
    let lap = (U(i - 1, j) - 2.0 * U(i, j) + U(i + 1, j)\r
             + U(i, j - 1) - 2.0 * U(i, j) + U(i, j + 1)) / (h * h);\r
    rhsBuf[iu(i, j)] = P.nu * lap - (fR - fL) / h - (gT - gB) / h;\r
  }\r
\r
  if (i < nx && j >= 1 && j < ny) {\r
    let vcT = 0.5 * (V(i, j) + V(i, j + 1));\r
    let vcB = 0.5 * (V(i, j - 1) + V(i, j));\r
    let fT = vcT * vcT - b * abs(vcT) * (V(i, j + 1) - V(i, j));\r
    let fB = vcB * vcB - b * abs(vcB) * (V(i, j) - V(i, j - 1));\r
\r
    let uR = 0.5 * (U(i + 1, j - 1) + U(i + 1, j));\r
    let uL = 0.5 * (U(i, j - 1) + U(i, j));\r
    let vR = 0.5 * (V(i, j) + V(i + 1, j));\r
    let vL = 0.5 * (V(i - 1, j) + V(i, j));\r
    let gR = uR * vR - b * abs(uR) * (V(i + 1, j) - V(i, j));\r
    let gL = uL * vL - b * abs(uL) * (V(i, j) - V(i - 1, j));\r
\r
    let lap = (V(i - 1, j) - 2.0 * V(i, j) + V(i + 1, j)\r
             + V(i, j - 1) - 2.0 * V(i, j) + V(i, j + 1)) / (h * h);\r
    rhsBuf[iv(i, j)] = P.nu * lap - (fT - fB) / h - (gR - gL) / h;\r
  }\r
}\r
\r
@compute @workgroup_size(8, 8)\r
fn advance(@builtin(global_invocation_id) g: vec3<u32>) {\r
  let nx = i32(P.nx);\r
  let ny = i32(P.ny);\r
  let i = i32(g.x);\r
  let j = i32(g.y);\r
  let w1 = 1.0 + 0.5 * S.ab2;\r
  let w0 = 0.5 * S.ab2;\r
\r
  if (i >= 1 && i < nx && j < ny) {\r
    let k = iu(i, j);\r
    vel[k] = vel[k] + P.dt * (w1 * rhsBuf[k] - w0 * prevBuf[k])\r
           + P.dt * coef[nU() + 2u * nV() + k];\r
  }\r
  if (i < nx && j >= 1 && j < ny) {\r
    let k = iv(i, j);\r
    vel[k] = vel[k] + P.dt * (w1 * rhsBuf[k] - w0 * prevBuf[k])\r
           + P.dt * S.kick * coef[nU() + nV() + (k - nU())]\r
           + P.dt * coef[2u * nU() + 2u * nV() + (k - nU())];\r
  }\r
}\r
\r
@compute @workgroup_size(64)\r
fn outflow(@builtin(global_invocation_id) g: vec3<u32>) {\r
  let j = i32(g.x);\r
  if (j >= i32(P.ny)) { return; }\r
  let nx = i32(P.nx);\r
  let a = vel[iu(nx, j)];\r
  let bb = vel[iu(nx - 1, j)];\r
  vel[iu(nx, j)] = a - P.dt * P.u_inf * (a - bb) / P.h;\r
}\r
\r
const WG: u32 = 64u;\r
var<workgroup> scratch: array<vec2<f32>, WG>;\r
\r
@compute @workgroup_size(WG)\r
fn penalise(@builtin(global_invocation_id) gid: vec3<u32>,\r
            @builtin(local_invocation_id) lid: vec3<u32>,\r
            @builtin(workgroup_id) wid: vec3<u32>) {\r
  let k = gid.x;\r
\r
  var d = vec2<f32>(0.0, 0.0);\r
  if (k < nU()) {\r
    let before = vel[k];\r
    let after = before * coef[k];\r
    vel[k] = after;\r
    d.x = before - after;\r
  }\r
  if (k < nV()) {\r
    let m = nU() + k;\r
    let before = vel[m];\r
    let after = before * coef[m];\r
    vel[m] = after;\r
    d.y = before - after;\r
  }\r
\r
  scratch[lid.x] = d;\r
  workgroupBarrier();\r
  var stride = WG / 2u;\r
  loop {\r
    if (stride == 0u) { break; }\r
    if (lid.x < stride) { scratch[lid.x] = scratch[lid.x] + scratch[lid.x + stride]; }\r
    stride = stride / 2u;\r
    workgroupBarrier();\r
  }\r
  if (lid.x == 0u) {\r
    acc[wid.x * 2u] = scratch[0].x;\r
    acc[wid.x * 2u + 1u] = scratch[0].y;\r
  }\r
}\r
\r
@compute @workgroup_size(WG)\r
fn reduceForce(@builtin(local_invocation_id) lid: vec3<u32>) {\r
  var sum = vec2<f32>(0.0, 0.0);\r
  var k = lid.x;\r
  loop {\r
    if (k >= P.n_groups) { break; }\r
    sum = sum + vec2<f32>(acc[k * 2u], acc[k * 2u + 1u]);\r
    k = k + WG;\r
  }\r
  scratch[lid.x] = sum;\r
  workgroupBarrier();\r
  var stride = WG / 2u;\r
  loop {\r
    if (stride == 0u) { break; }\r
    if (lid.x < stride) { scratch[lid.x] = scratch[lid.x] + scratch[lid.x + stride]; }\r
    stride = stride / 2u;\r
    workgroupBarrier();\r
  }\r
  if (lid.x == 0u) {\r
    // adds up over the penalty_iters passes\r
    let scale = P.h * P.h / P.dt;\r
    acc[iLog(S.index * 2u)] += scratch[0].x * scale;\r
    acc[iLog(S.index * 2u + 1u)] += scratch[0].y * scale;\r
  }\r
}\r
\r
// has to run before penalise, coef underflows to zero inside a body\r
@compute @workgroup_size(WG)\r
fn partialBody(@builtin(global_invocation_id) gid: vec3<u32>,\r
               @builtin(local_invocation_id) lid: vec3<u32>,\r
               @builtin(workgroup_id) wid: vec3<u32>) {\r
  let k = gid.x;\r
  var d = vec2<f32>(0.0, 0.0);\r
  var own = vec2<u32>(0xffffffffu, 0xffffffffu);  // no body\r
  if (k < nU()) {\r
    d.x = vel[k] * (1.0 - coef[k]);\r
    own.x = u32(coef[iOwnU(k)]);\r
  }\r
  if (k < nV()) {\r
    let m = nU() + k;\r
    d.y = vel[m] * (1.0 - coef[m]);\r
    own.y = u32(coef[iOwnV(k)]);\r
  }\r
\r
  for (var b = 0u; b < P.n_bodies; b = b + 1u) {\r
    var mine = vec2<f32>(0.0, 0.0);\r
    if (own.x == b) { mine.x = d.x; }\r
    if (own.y == b) { mine.y = d.y; }\r
    scratch[lid.x] = mine;\r
    workgroupBarrier();\r
    var stride = WG / 2u;\r
    loop {\r
      if (stride == 0u) { break; }\r
      if (lid.x < stride) { scratch[lid.x] = scratch[lid.x] + scratch[lid.x + stride]; }\r
      stride = stride / 2u;\r
      workgroupBarrier();\r
    }\r
    if (lid.x == 0u) {\r
      acc[iBodyPart(b, wid.x)] = scratch[0].x;\r
      acc[iBodyPart(b, wid.x) + 1u] = scratch[0].y;\r
    }\r
    workgroupBarrier();  // scratch gets reused\r
  }\r
}\r
\r
@compute @workgroup_size(WG)\r
fn reduceBodies(@builtin(local_invocation_id) lid: vec3<u32>) {\r
  let scale = P.h * P.h / P.dt;\r
  for (var b = 0u; b < P.n_bodies; b = b + 1u) {\r
    var sum = vec2<f32>(0.0, 0.0);\r
    var k = lid.x;\r
    loop {\r
      if (k >= P.n_groups) { break; }\r
      sum = sum + vec2<f32>(acc[iBodyPart(b, k)], acc[iBodyPart(b, k) + 1u]);\r
      k = k + WG;\r
    }\r
    scratch[lid.x] = sum;\r
    workgroupBarrier();\r
    var stride = WG / 2u;\r
    loop {\r
      if (stride == 0u) { break; }\r
      if (lid.x < stride) { scratch[lid.x] = scratch[lid.x] + scratch[lid.x + stride]; }\r
      stride = stride / 2u;\r
      workgroupBarrier();\r
    }\r
    if (lid.x == 0u) {\r
      acc[iBodyLog(S.index, b)] += scratch[0].x * scale;\r
      acc[iBodyLog(S.index, b) + 1u] += scratch[0].y * scale;\r
    }\r
    workgroupBarrier();\r
  }\r
}\r
\r
@compute @workgroup_size(8, 8)\r
fn divergence(@builtin(global_invocation_id) g: vec3<u32>) {\r
  let i = i32(g.x);\r
  let j = i32(g.y);\r
  if (i >= i32(P.nx) || j >= i32(P.ny)) { return; }\r
  divg[ip(i, j)] = (vel[iu(i + 1, j)] - vel[iu(i, j)]) / P.h\r
                 + (vel[iv(i, j + 1)] - vel[iv(i, j)]) / P.h;\r
}\r
\r
// Neumann at the inlet and walls, Dirichlet on the outlet face\r
@compute @workgroup_size(8, 8)\r
fn sor(@builtin(global_invocation_id) g: vec3<u32>) {\r
  let nx = i32(P.nx);\r
  let ny = i32(P.ny);\r
  let i = i32(g.x);\r
  let j = i32(g.y);\r
  if (i >= nx || j >= ny) { return; }\r
  if ((u32(i + j) & 1u) != PARITY) { return; }\r
\r
  var s = 0.0;\r
  var diag = 4.0;\r
\r
  if (i == 0) { diag = diag - 1.0; } else { s = s + PR(i - 1, j); }\r
  if (i == nx - 1) { diag = diag + 1.0; } else { s = s + PR(i + 1, j); }\r
  if (j == 0) { diag = diag - 1.0; } else { s = s + PR(i, j - 1); }\r
  if (j == ny - 1) { diag = diag - 1.0; } else { s = s + PR(i, j + 1); }\r
\r
  let gs = (s - P.h * P.h * divg[ip(i, j)] / P.dt) / diag;\r
  let k = ip(i, j);\r
  pres[k] = pres[k] + P.omega * (gs - pres[k]);\r
}\r
\r
@compute @workgroup_size(8, 8)\r
fn correct(@builtin(global_invocation_id) g: vec3<u32>) {\r
  let nx = i32(P.nx);\r
  let ny = i32(P.ny);\r
  let i = i32(g.x);\r
  let j = i32(g.y);\r
  if (j >= ny) { return; }\r
\r
  if (i >= 1 && i < nx) {\r
    vel[iu(i, j)] = vel[iu(i, j)] - P.dt * (PR(i, j) - PR(i - 1, j)) / P.h;\r
  }\r
  // outlet ghost is -p[nx-1], as in sor()\r
  if (i == nx) {\r
    vel[iu(nx, j)] = vel[iu(nx, j)] - P.dt * (-2.0 * PR(nx - 1, j)) / P.h;\r
  }\r
  if (i < nx && j >= 1) {\r
    vel[iv(i, j)] = vel[iv(i, j)] - P.dt * (PR(i, j) - PR(i, j - 1)) / P.h;\r
  }\r
}\r
`,Ze=64,et=8,ue=256,en=1.85,tn=["rhs","advance","outflow","penalise","reduceForce","partialBody","reduceBodies","divergence","correct"];function tt(e,t,n){const i=e.map(o=>q(o)),r=e.map((o,a)=>vt(o,i[a])),s=new Float32Array(t.length*n.length);for(let o=0;o<t.length;o++)for(let a=0;a<n.length;a++){let l=1/0,d=0;for(let h=0;h<e.length;h++){const c=Math.max(0,l+r[h]+1e-9);if((t[o]-e[h].x)**2+(n[a]-e[h].y)**2>c*c)continue;const u=Ie(e[h],t[o],n[a],i[h]);u<l&&(l=u,d=h)}s[o*n.length+a]=d}return s}class Te{spec;nx;ny;h;dt;nu;hRef;hRefBody;errors=[];adapterName="";t=0;steps=0;sorSweeps=32;sorWarmup=8;omega;device;pipes=new Map;bind0;bindStep;buf={};nU;nV;nP;nGroups;maxSteps;nBodies;readForce;readBody;readDiv;reads={};dead=!1;constructor(t,n,i,r){this.device=t,this.spec=n,this.nx=n.domain.nx,this.ny=n.domain.ny,this.h=O(n),this.nu=ft(n),this.dt=n.time.dt??bt(n,this.h,this.nu),this.hRef=n.body?Xe(n.body):Le(n),this.hRefBody=U(n).map(Xe),this.nBodies=this.hRefBody.length,this.maxSteps=i,this.nU=(this.nx+1)*this.ny,this.nV=this.nx*(this.ny+1),this.nP=this.nx*this.ny,this.nGroups=Math.ceil(Math.max(this.nU,this.nV)/Ze),this.omega=r??en}get split(){return this.nBodies>1}static async create(t,n=512,i){if(t.kind!=="external")throw new Error("the gpu solver only does external cases");const r=await navigator.gpu?.requestAdapter({powerPreference:"high-performance"});if(!r)throw new Error("no WebGPU adapter");const s=await r.requestDevice(),o=new Te(s,t,n,i),a=r.info;o.adapterName=[a?.description||a?.device||a?.architecture,a?.vendor].filter(Boolean).join(", ")||"adapter unnamed",s.addEventListener("uncapturederror",d=>{o.errors.push(d.error.message)}),s.pushErrorScope("validation"),o.build();const l=await s.popErrorScope();if(l)throw new Error(`setup: ${l.message}`);return o}storage(t){return this.device.createBuffer({size:Math.max(4,t*4),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})}build(){const{device:t,nx:n,ny:i,h:r,nU:s,nV:o,nP:a}=this,l=this.spec.body,d=this.spec.numerics,h=G(n+1,r,!0),c=G(i,r,!1),u=G(n,r,!1),g=G(i+1,r,!0),p=U(this.spec),m=oe(p,h,c,r),w=oe(p,u,g,r),x=this.split?3*s+4*o:2*s+3*o,k=new Float32Array(x);for(let P=0;P<s;P++)k[P]=Math.exp(-m[P]*this.dt/d.eta);for(let P=0;P<o;P++)k[s+P]=Math.exp(-w[P]*this.dt/d.eta);if(l)for(let P=0;P<n;P++)for(let Y=0;Y<=i;Y++){const jt=(u[P]-(l.x+l.d))**2+(g[Y]-l.y)**2;k[s+o+P*(i+1)+Y]=d.trigger_amp*this.spec.flow.u_inf*Math.exp(-jt/(.5*l.d)**2)}if(this.spec.disks?.length){const{fu:P,fv:Y}=Qt(this.spec.disks,n,i,r,this.spec.flow.u_inf,h,c,u,g);k.set(P,s+2*o),k.set(Y,2*s+2*o)}this.split&&(k.set(tt(p,h,c),2*s+3*o),k.set(tt(p,u,g),3*s+3*o));const v=new Float32Array(s+o);v.fill(this.spec.flow.u_inf,0,s);const y=this.split?this.nBodies*(this.nGroups+this.maxSteps)*2:0;this.buf={vel:this.storage(s+o),rhs:this.storage(s+o),prev:this.storage(s+o),coef:this.storage(x),pres:this.storage(a),div:this.storage(a),acc:this.storage((this.nGroups+this.maxSteps)*2+y)},t.queue.writeBuffer(this.buf.vel,0,v),t.queue.writeBuffer(this.buf.coef,0,k);const _=new ArrayBuffer(48);new Uint32Array(_,0,2).set([n,i]),new Float32Array(_,8,7).set([r,this.dt,this.nu,d.convection==="blend"?d.blend:d.convection==="upwind"?1:0,this.spec.flow.u_inf,this.spec.flow.walls==="noslip"?-1:1,this.omega]),new Uint32Array(_,36,3).set([this.nGroups,this.maxSteps,this.nBodies]),this.buf.params=t.createBuffer({size:48,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),t.queue.writeBuffer(this.buf.params,0,_),this.buf.step=t.createBuffer({size:this.maxSteps*ue,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});const I=t.createShaderModule({code:Zt}),E={type:"storage"},V={type:"read-only-storage"},b=t.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:E},{binding:2,visibility:GPUShaderStage.COMPUTE,buffer:E},{binding:3,visibility:GPUShaderStage.COMPUTE,buffer:E},{binding:4,visibility:GPUShaderStage.COMPUTE,buffer:V},{binding:5,visibility:GPUShaderStage.COMPUTE,buffer:E},{binding:6,visibility:GPUShaderStage.COMPUTE,buffer:E},{binding:7,visibility:GPUShaderStage.COMPUTE,buffer:E}]}),le=t.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform",hasDynamicOffset:!0,minBindingSize:16}}]}),ie=t.createPipelineLayout({bindGroupLayouts:[b,le]});for(const P of tn)this.pipes.set(P,t.createComputePipeline({layout:ie,compute:{module:I,entryPoint:P}}));for(const P of[0,1])this.pipes.set(`sor${P}`,t.createComputePipeline({layout:ie,compute:{module:I,entryPoint:"sor",constants:{PARITY:P}}}));const de=["vel","rhs","prev","coef","pres","div","acc"];this.bind0=t.createBindGroup({layout:b,entries:[{binding:0,resource:{buffer:this.buf.params}},...de.map((P,Y)=>({binding:Y+1,resource:{buffer:this.buf[P]}}))]}),this.bindStep=t.createBindGroup({layout:le,entries:[{binding:0,resource:{buffer:this.buf.step,size:16}}]}),this.readForce=t.createBuffer({size:this.maxSteps*2*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}),this.split&&(this.readBody=t.createBuffer({size:this.maxSteps*this.nBodies*2*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})),this.readDiv=t.createBuffer({size:a*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})}pass(t,n,i,r,s){t.setPipeline(this.pipes.get(n)),t.setBindGroup(0,this.bind0),t.setBindGroup(1,this.bindStep,[s*ue]),t.dispatchWorkgroups(i,r)}async run(t){if(this.alive(),t>this.maxSteps)throw new Error(`batch ${t} exceeds maxSteps ${this.maxSteps}`);const{device:n,nx:i,ny:r}=this,s=this.spec.numerics,o=new ArrayBuffer(t*ue);for(let v=0;v<t;v++){const y=new DataView(o,v*ue,16);y.setUint32(0,v,!0),y.setFloat32(4,this.steps+v===0?0:1,!0),y.setFloat32(8,this.t+v*this.dt<s.trigger_t?1:0,!0)}n.queue.writeBuffer(this.buf.step,0,o);const a=Math.ceil((i+1)/et),l=Math.ceil((r+1)/et),d=Math.ceil(r/Ze),h=this.nGroups*2*4,c=(this.nGroups+this.maxSteps+this.nBodies*this.nGroups)*2*4,u=t*this.nBodies*2*4,g=(this.nU+this.nV)*4;n.pushErrorScope("validation");const p=n.createCommandEncoder();p.clearBuffer(this.buf.acc,h,t*2*4),this.split&&p.clearBuffer(this.buf.acc,c,u);for(let v=0;v<t;v++){const y=p.beginComputePass();this.pass(y,"rhs",a,l,v),this.pass(y,"advance",a,l,v),y.end(),p.copyBufferToBuffer(this.buf.rhs,0,this.buf.prev,0,g);const _=p.beginComputePass();this.pass(_,"outflow",d,1,v);for(let I=0;I<s.penalty_iters;I++){this.split&&this.pass(_,"partialBody",this.nGroups,1,v),this.pass(_,"penalise",this.nGroups,1,v),this.pass(_,"reduceForce",1,1,v),this.split&&this.pass(_,"reduceBodies",1,1,v),this.pass(_,"divergence",a,l,v);const E=I===s.penalty_iters-1?this.sorSweeps:Math.min(this.sorWarmup??this.sorSweeps,this.sorSweeps);for(let V=0;V<E;V++)this.pass(_,"sor0",a,l,v),this.pass(_,"sor1",a,l,v);this.pass(_,"correct",a,l,v)}v===t-1&&this.pass(_,"divergence",a,l,v),_.end()}p.copyBufferToBuffer(this.buf.acc,h,this.readForce,0,t*2*4),this.readBody&&p.copyBufferToBuffer(this.buf.acc,c,this.readBody,0,u),p.copyBufferToBuffer(this.buf.div,0,this.readDiv,0,this.nP*4),n.queue.submit([p.finish()]);const m=await n.popErrorScope();m&&this.errors.push(m.message),await this.readForce.mapAsync(GPUMapMode.READ,0,t*2*4);const w=new Float32Array(this.readForce.getMappedRange(0,t*2*4)).slice();this.readForce.unmap();let x=null;this.readBody&&(await this.readBody.mapAsync(GPUMapMode.READ,0,u),x=new Float32Array(this.readBody.getMappedRange(0,u)).slice(),this.readBody.unmap());const k=[];for(let v=0;v<t;v++){const y=w[2*v],_=w[2*v+1],I=[],E=[];for(let V=0;V<this.nBodies;V++)I.push(x?x[(v*this.nBodies+V)*2]:y),E.push(x?x[(v*this.nBodies+V)*2+1]:_);k.push({t:this.t+(v+1)*this.dt,fx:y,fy:_,fxBody:I,fyBody:E})}return this.t+=t*this.dt,this.steps+=t,k}destroy(){if(!this.dead){this.dead=!0;for(const t of Object.values(this.buf))t.destroy();for(const t of[this.readForce,this.readBody,this.readDiv])t?.destroy();for(const t of Object.values(this.reads))t?.destroy();this.buf={},this.reads={},this.device.destroy()}}alive(){if(this.dead)throw new Error("this solver has been destroyed")}async maxDivergence(){this.alive(),await this.readDiv.mapAsync(GPUMapMode.READ);const t=new Float32Array(this.readDiv.getMappedRange());let n=0;for(const i of t)n=Math.max(n,Math.abs(i));return this.readDiv.unmap(),n}coefficients(t,n){const i=.5*this.spec.flow.u_inf**2*this.hRef;return[t/i,n/i]}bodyCoefficients(t,n){const i=.5*this.spec.flow.u_inf**2;return this.hRefBody.map((r,s)=>[t[s]/(i*r),n[s]/(i*r)])}handles(){return this.alive(),{device:this.device,vel:this.buf.vel,pres:this.buf.pres,nU:this.nU,nV:this.nV,nP:this.nP}}async field(t){this.alive();const n={u:[this.buf.vel,0,this.nU],v:[this.buf.vel,this.nU*4,this.nV],p:[this.buf.pres,0,this.nP]}[t],[i,r,s]=n;let o=this.reads[t];o||(o=this.device.createBuffer({size:s*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}),this.reads[t]=o);const a=this.device.createCommandEncoder();a.copyBufferToBuffer(i,r,o,0,s*4),this.device.queue.submit([a.finish()]),await o.mapAsync(GPUMapMode.READ);const l=new Float32Array(o.getMappedRange()).slice();return o.unmap(),l}}function bt(e,t,n){const i=e.time.cfl_target*t/(2*e.flow.u_inf),r=.1*t*t/n;return Math.min(i,r)}const nn="Ghia U., Ghia K.N., Shin C.T. (1982), High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method, J. Comput. Phys. 48(3) 387-411, Tables I and II",rn=190;function sn(e){return e.toExponential(2).replace(/e([+-])(\d)$/,"e$10$2")}function j(e,t,n,i){return e==null?"UNVALIDATED":Number.isFinite(e)?i?e>=t?"OK":e>=n?"MARGINAL":"INVALID":e<=t?"OK":e<=n?"MARGINAL":"INVALID":"INVALID"}function nt(e){const t=q(e);if(t===null)return[e.d,e.d];let n=1/0,i=-1/0,r=1/0,s=-1/0;for(const[o,a]of t)n=Math.min(n,o),i=Math.max(i,o),r=Math.min(r,a),s=Math.max(s,a);return[Math.min(i-n,s-r)*e.d,e.d]}function on(e,t){if(!e.body)return[];const n=e.body.d,i=U(e);let[r,s]=nt(i[0]);for(const h of i.slice(1)){const[c,u]=nt(h);c<r&&(r=c,s=u)}const o=r/t,a=r<.5*s,l=i.length===1?"":" (the narrowest body)",d=n/Math.sqrt(e.flow.re);return[{id:"resolution_body",status:j(o,20,10,!0),measured:o,threshold:">=20 cells across the narrowest part of the body (>=10 marginal)",note:a?`counted across the thickness, ${(r/s).toFixed(3)} of the nominal size${l}`:`cells across the body${l}`,ref:"common practice"},{id:"resolution_bl",status:j(d/t,3,1.5,!0),measured:d/t,threshold:">=3 cells in delta ~ d/sqrt(Re)",note:"cells in the wall layer",ref:"common practice"}]}function an(e){if(!e.body)return[];const t=e.domain,n=U(e),i=Math.max(...n.map(a=>a.d/t.ly)),r=Math.min(...n.map(a=>a.x/a.d)),s=Math.min(...n.map(a=>(t.lx-a.x)/a.d)),o=n.length===1?"":" (the worst body)";return[{id:"blockage",status:j(i,.05,.1,!1),measured:i,threshold:"<=5% of the channel height (<=10% marginal)",note:"confinement speeds up the flow past the body and raises Cd"+o,ref:"wind tunnel practice"},{id:"domain_upstream",status:j(r,8,6,!0),measured:r,threshold:">=8 d ahead of the body (>=6 marginal)",note:"keeps the inlet outside the body's upstream influence"+o,ref:"Cd 1.788 at 4 d and 1.646 at 8 d, Re=40, 12 cells/d"},{id:"domain_downstream",status:j(s,10,8,!0),measured:s,threshold:">=10 d behind the body (>=8 marginal)",note:"keeps the outflow condition out of the wake"+o,ref:"bench/converge.py: Cd 1.3830 / 1.3840 / 1.3839 / 1.3839 at 10 / 14 / 22 / 34 d, Re=100, 16 cells/d"}]}function cn(e,t,n,i,r){const s=t===null?null:t*r/i;return[{id:"cfl",status:j(e,.5,.7,!1),measured:e,threshold:"<=0.5 (<=0.7 marginal)",note:"the largest value of the run",ref:"stable up to a measured 0.665, Re=100, 8 cells/d"},{id:"diffusion_number",status:j(n,.1,.125,!1),measured:n,threshold:"nu*dt/h^2 <= 0.1 (hard limit 0.125)",note:"AB2 with explicit diffusion diverges above 0.125",ref:"AB2 real-axis stability interval (-1,0) with lambda_max = 8/h^2"},{id:"pressure_residual",status:j(s,.01,.05,!1),measured:s,threshold:"<=1e-2 d/u after projection (<=5e-2 marginal)",note:"divergence left by the fixed number of SOR sweeps",ref:"Cd 1.3550 at 3.6e-15 and 1.3560 at 2.6e-3, 1.400 at 2.4e-3 and 1.399 at 1.1e-2"}]}function ln(e,t,n){if(!(t>n*n))return[{id:"geometry",status:"INVALID",measured:null,threshold:"<=1% area error vs the nominal shape",note:"the outline encloses no area: it crosses itself or is smaller than a cell",ref:"area of the outline"}];const i=Math.abs(e-t)/t;return[{id:"geometry",status:j(i,.01,.05,!1),measured:i,threshold:"<=1% area error vs the nominal shape",note:"area on the grid against the area of the outline",ref:"area of the outline"}]}function dn(e,t,n){return n?[{id:"statistics",status:"OK",measured:null,threshold:"steady case, no shedding statistics needed",note:"",ref:""}]:[{id:"statistics",status:j(e,10,4,!0),measured:e,threshold:">=10 shedding cycles inside the averaging window",note:"shedding cycles behind the averages",ref:"common practice"},{id:"shedding_peak",status:j(t,.8,.4,!0),measured:t,threshold:"peak and its two neighbours hold >=80% of the lift spectrum (>=40% marginal)",note:"how much of the lift spectrum sits at the reported St",ref:"bench/peakfrac.py"}]}function hn(e,t){return[{id:"force_consistency",status:"UNVALIDATED",measured:null,threshold:"two independent force routes within 5%",note:"no control-volume estimate for this run",ref:"momentum balance"}]}function un(e){const t=e.flow.re;if(e.kind==="cavity")return[{id:"physics_regime",status:t<=1e4?"OK":"UNVALIDATED",measured:t,threshold:"Re<=10000 for the 2D cavity",note:"the last Reynolds number of the reference tables",ref:nn}];const n=rn;if(!e.body)return[{id:"physics_regime",status:"UNVALIDATED",measured:t,threshold:"the wake of a rotor disc is three-dimensional at every Re",note:"a plane section through the propeller wash",ref:"Madsen 2023 WES 8:1853"}];let i,r;return e.body.kind==="circle"?(i=t<n?"OK":"UNVALIDATED",r="the wake is three-dimensional above this Re"):(i=t>n?"UNVALIDATED":"OK",r="the value for a cylinder, used for every shape"),[{id:"physics_regime",status:i,measured:t,threshold:`Re<${n.toFixed(0)} for a 2D circular cylinder wake`,note:r,ref:"mode A transition of the circular cylinder wake"}]}function fn(e,t,n,i){if(U(e).length===0)return[];let r="";n!==null&&(r=`. Mean ${sn(n/i)}`);const s=t===null?null:t/i;return[{id:"body_leakage",status:j(s,.005,.02,!1),measured:s,threshold:"<=0.5% of u_inf left inside the body (<=2% marginal), bounding the Cd bias at 0.25% and 1%",note:"largest velocity inside the body. More penalty_iters or a smaller time step lowers it"+r,ref:"bench/ib.py, Cd bias against leak on three grids"}]}function pn(e){if(!Number.isFinite(e))return String(e);if(e===0)return"0";const[t,n]=e.toExponential(19).split("e"),i=t.replace("-","").replace(".","");let r;if(/^50*$/.test(i.slice(2))){let o=Number(i.slice(0,2));o%2!==0&&(o+=1),r=Math.sign(e)*o*10**(Number(n)-1)}else r=Number(e.toExponential(1));const s=Math.floor(Math.log10(Math.abs(r)));return s<-4||s>=2?r.toExponential(1).replace(/\.?0+e/,"e").replace(/e([+-])(\d)$/,"e$10$2"):String(Number(r.toPrecision(2)))}function gn(e,t){const n=e.disks??[];if(n.length===0)return[];const i=Math.min(...n.map(s=>s.span))/t,r=Math.min(...n.map(s=>s.thickness))/t;return[{id:"actuator_disc",status:"UNVALIDATED",measured:n.length,threshold:"a model of the propeller at any resolution",note:"a uniform body force over a segment, without swirl, blades or tip vortices. ct is a 2D coefficient, Disk.momentum_to_2d converts from momentum theory",ref:"Madsen 2023 WES 8:1853"},{id:"disc_resolution",status:j(i,12,6,!0),measured:i,threshold:">=12 cells across the shortest disc's span (>=6 marginal)",note:`over N cells the induction moves by between 19 and 22% / N with the position of the disc inside a cell. The thinnest disc here is ${pn(r)} cells thick`,ref:"bench/disc.py: 4.9 / 3.2 / 2.4 / 1.6 / 1.2 / 0.9% of the induction at a span of 4 / 6 / 8 / 12 / 16 / 24 cells, ct=0.4, Re=200"}]}function mn(e){const t=e.body;if(!t||t.kind!=="naca"&&t.kind!=="polygon")return[];const n=q(t);let i=1/0,r=-1/0;for(const[,a]of n)i=Math.min(i,a),r=Math.max(r,a);const s=r-i,o=s>0?1/(Math.sqrt(e.flow.re)*s):1/0;return[{id:"section_regime",status:j(o,.3,1,!1),measured:o,threshold:"boundary layer thinner than 0.3 of the section (1.0 is buried)",note:"c/sqrt(Re) over the section thickness. Above 1 the section behaves like a bluff body",ref:"laminar boundary layer scaling"}]}function yn(e){return e.view!=="top"?[]:[{id:"plan_view",status:"UNVALIDATED",measured:null,threshold:"coefficients of a top slice belong to the slice, not the aircraft",note:"the wing's lift acts out of this plane. A fin with an aspect ratio of 1.2 to 1.8 has a 2D side-force slope 3.6 to 2.6 times the 3D one",ref:"Helmbold's low-aspect-ratio slope, 2*pi*A/(2 + sqrt(A^2 + 4)), against the 2D 2*pi: 3.61 at A=1.2 and 2.61 at A=1.8"}]}function vn(e){const t=U(e).length;return t<=1?[]:[{id:"multi_body",status:"UNVALIDATED",measured:t,threshold:"one body, or per-body coefficients read in place of the total",note:"each body has its own Cd and Cl over its own reference length, in scalars.per_body and series.cd_body. The top-level pair is the summed force over the reference length of the first body",ref:"each cell of the penalisation goes to the body it is furthest inside"}]}function bn(e){const t=e.spec,n=[];return n.push(...cn(e.maxCfl,e.maxDiv,e.diffusionNumber,t.flow.u_inf,Le(t))),n.push(...un(t)),t.kind==="cavity"?{verdict:Ue(n),checks:n}:(n.push(...yn(t)),n.push(...vn(t)),n.push(...gn(t,O(t))),n.push(...mn(t)),n.push(...on(t,O(t))),n.push(...an(t)),e.areaNominal!=null&&t.body!=null&&n.push(...ln(e.areaRaster??NaN,e.areaNominal,O(t))),n.push(...fn(t,e.leakMax??null,e.leakMean??null,t.flow.u_inf)),n.push(...dn(e.cycles??0,e.peakFraction??0,e.steady??!1)),n.push(...hn()),{verdict:Ue(n),checks:n})}const wn=`struct View {\r
  nx: u32,\r
  ny: u32,\r
  field: u32,   // 0 vorticity, 1 speed, 2 pressure\r
  h: f32,\r
  uinf: f32,\r
  camX: f32,\r
  camY: f32,\r
  scale: f32,\r
  barPx: f32,\r
  barY: f32,\r
  canvasH: f32,\r
  nDisc: u32,\r
};\r
\r
struct Disc {\r
  x: f32,\r
  y: f32,\r
  span: f32,\r
  thickness: f32,\r
  ca: f32,\r
  sa: f32,\r
  ct: f32,\r
  pad: f32,\r
};\r
\r
@group(0) @binding(0) var<uniform> V: View;\r
@group(0) @binding(1) var<storage, read> vel: array<f32>;\r
@group(0) @binding(2) var<storage, read> pres: array<f32>;\r
// [chi at centres | chi at u faces | chi at v faces]\r
@group(0) @binding(3) var<storage, read> chi: array<f32>;\r
@group(0) @binding(4) var<storage, read_write> acc: array<atomic<u32>, 3>;\r
@group(0) @binding(5) var<storage, read_write> settled: array<f32, 4>;\r
@group(0) @binding(6) var<storage, read> range: array<f32, 4>;\r
// (sum, count) per workgroup\r
@group(0) @binding(7) var<storage, read_write> partial: array<vec2f>;\r
@group(0) @binding(8) var<storage, read> discs: array<Disc>;\r
\r
fn nU() -> u32 { return (V.nx + 1u) * V.ny; }\r
\r
fn chiCell(i: i32, j: i32) -> f32 {\r
  let ci = clamp(i, 0, i32(V.nx) - 1);\r
  let cj = clamp(j, 0, i32(V.ny) - 1);\r
  return chi[u32(ci) * V.ny + u32(cj)];\r
}\r
\r
// Interpolated, or a circle looks like a staircase\r
fn chiAt(wx: f32, wy: f32) -> f32 {\r
  let gx = wx / V.h - 0.5;\r
  let gy = wy / V.h - 0.5;\r
  let i0 = i32(floor(gx));\r
  let j0 = i32(floor(gy));\r
  let fx = clamp(gx - f32(i0), 0.0, 1.0);\r
  let fy = clamp(gy - f32(j0), 0.0, 1.0);\r
  let a = mix(chiCell(i0, j0), chiCell(i0 + 1, j0), fx);\r
  let b = mix(chiCell(i0, j0 + 1), chiCell(i0 + 1, j0 + 1), fx);\r
  return clamp(mix(a, b, fy), 0.0, 1.0);\r
}\r
\r
fn uAt(i: i32, j: i32) -> f32 { return vel[u32(i) * V.ny + u32(j)]; }\r
fn vAt(i: i32, j: i32) -> f32 { return vel[nU() + u32(i) * (V.ny + 1u) + u32(j)]; }\r
\r
fn curl(ci: i32, cj: i32) -> f32 {\r
  return (vAt(ci, cj) - vAt(ci - 1, cj)) / V.h - (uAt(ci, cj) - uAt(ci, cj - 1)) / V.h;\r
}\r
\r
fn vorticity(i: i32, j: i32) -> f32 {\r
  var sum = 0.0;\r
  var n = 0.0;\r
  for (var ci = i; ci <= i + 1; ci++) {\r
    for (var cj = j; cj <= j + 1; cj++) {\r
      if (ci >= 1 && ci < i32(V.nx) && cj >= 1 && cj < i32(V.ny)) {\r
        sum = sum + curl(ci, cj);\r
        n = n + 1.0;\r
      }\r
    }\r
  }\r
  if (n == 0.0) { return 0.0; }\r
  return sum / n;\r
}\r
\r
fn sampleField(i: i32, j: i32) -> f32 {\r
  if (V.field == 2u) { return pres[u32(i) * V.ny + u32(j)]; }\r
  if (V.field == 1u) {\r
    let uc = 0.5 * (uAt(i, j) + uAt(i + 1, j));\r
    let vc = 0.5 * (vAt(i, j) + vAt(i, j + 1));\r
    return length(vec2f(uc, vc));\r
  }\r
  return vorticity(i, j);\r
}\r
\r
fn diverging(t: f32) -> vec3f {\r
  let a = vec3f(26.0, 71.0, 148.0);\r
  let b = vec3f(106.0, 158.0, 220.0);\r
  let c = vec3f(247.0, 247.0, 249.0);\r
  let d = vec3f(226.0, 128.0, 88.0);\r
  let e = vec3f(152.0, 26.0, 22.0);\r
  let x = clamp(t, -1.0, 1.0);\r
  var rgb = mix(d, e, (x - 0.45) / 0.55);\r
  if (x < -0.45) { rgb = mix(a, b, (x + 1.0) / 0.55); }\r
  else if (x < 0.0) { rgb = mix(b, c, (x + 0.45) / 0.45); }\r
  else if (x < 0.45) { rgb = mix(c, d, x / 0.45); }\r
  return rgb / 255.0;\r
}\r
\r
fn sequential(t: f32) -> vec3f {\r
  let a = vec3f(250.0, 250.0, 252.0);\r
  let b = vec3f(152.0, 194.0, 232.0);\r
  let c = vec3f(46.0, 104.0, 178.0);\r
  let d = vec3f(16.0, 28.0, 66.0);\r
  let x = clamp(t, 0.0, 1.0);\r
  var rgb = mix(c, d, (x - 0.62) / 0.38);\r
  if (x < 0.3) { rgb = mix(a, b, x / 0.3); }\r
  else if (x < 0.62) { rgb = mix(b, c, (x - 0.3) / 0.32); }\r
  return rgb / 255.0;\r
}\r
\r
const BODY = vec3f(51.0, 51.0, 51.0) / 255.0;\r
const RULE = vec3f(51.0, 51.0, 51.0) / 255.0;\r
const PAPER = vec3f(247.0, 247.0, 249.0) / 255.0;\r
\r
const DASH_PX = 7.0;\r
const DASH_ON = 0.55;\r
const ARROW_SPAN = 0.5;\r
const HEAD_SPAN = 0.18;\r
const OUTLINE_INK = 0.45;\r
\r
fn discInk(k: Disc, wx: f32, wy: f32, px: f32, grow: f32) -> f32 {\r
  let dx = wx - k.x;\r
  let dy = wy - k.y;\r
  let axial = k.ca * dx + k.sa * dy;\r
  let lateral = k.ca * dy - k.sa * dx;\r
  let half = 0.5 * k.span;\r
  let w = px + grow;\r
\r
  let onSpan = 1.0 - smoothstep(half - px, half + px, abs(lateral));\r
  let dash = select(0.0, 1.0, fract(lateral / (DASH_PX * px)) < DASH_ON);\r
  var ink = dash * onSpan * (1.0 - smoothstep(w, w + px, abs(axial)));\r
\r
  // same box distance as disc.ts\r
  let qx = abs(axial) - 0.5 * k.thickness;\r
  let qy = abs(lateral) - half;\r
  let phi = length(max(vec2f(qx, qy), vec2f(0.0))) + min(max(qx, qy), 0.0);\r
  ink = max(ink, OUTLINE_INK * (1.0 - smoothstep(w, w + px, abs(phi))));\r
\r
  if (k.ct > 0.0) {\r
    let a0 = 0.5 * k.thickness;\r
    let head = HEAD_SPAN * k.span;\r
    let tip = a0 + ARROW_SPAN * k.span;\r
    let shaft = (1.0 - smoothstep(w, w + px, abs(lateral)))\r
      * step(a0, axial) * step(axial, tip - head);\r
    let taper = 0.5 * head * clamp((tip - axial) / head, 0.0, 1.0);\r
    let point = (1.0 - smoothstep(taper - px, taper + px, abs(lateral)))\r
      * step(tip - head, axial) * step(axial, tip);\r
    ink = max(ink, max(shaft, point));\r
  }\r
  return clamp(ink, 0.0, 1.0);\r
}\r
\r
// device pixels per cell, above this cells are drawn flat with the grid on top\r
const GRID_MIN_PX = 16.0;\r
// same as VORTICITY_SPAN in render.ts\r
const VORTICITY_SPAN = 0.35;\r
const GRID_INK = 0.12;\r
\r
fn gridCoverage(wx: f32, wy: f32, pxPerCell: f32) -> f32 {\r
  let fx = fract(wx / V.h);\r
  let fy = fract(wy / V.h);\r
  let near = min(min(fx, 1.0 - fx), min(fy, 1.0 - fy)) * pxPerCell;\r
  return 1.0 - smoothstep(0.0, 1.0, near);\r
}\r
\r
fn smoothField(wx: f32, wy: f32) -> f32 {\r
  let gx = clamp(wx / V.h - 0.5, 0.0, f32(V.nx) - 1.0);\r
  let gy = clamp(wy / V.h - 0.5, 0.0, f32(V.ny) - 1.0);\r
  let i0 = i32(gx);\r
  let j0 = i32(gy);\r
  let i1 = min(i0 + 1, i32(V.nx) - 1);\r
  let j1 = min(j0 + 1, i32(V.ny) - 1);\r
  let a = mix(sampleField(i0, j0), sampleField(i1, j0), fract(gx));\r
  let b = mix(sampleField(i0, j1), sampleField(i1, j1), fract(gx));\r
  return mix(a, b, fract(gy));\r
}\r
\r
@vertex\r
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {\r
  var corner = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\r
  return vec4f(corner[vi], 0.0, 1.0);\r
}\r
\r
@fragment\r
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {\r
  let wx = V.camX + pos.x / V.scale;\r
  let wy = V.camY + (V.canvasH - pos.y) / V.scale;\r
\r
  // fwidth needs uniform control flow, so before any branch\r
  let c = chiAt(wx, wy);\r
  let w = max(fwidth(c), 1e-6);\r
\r
  if (V.barPx > 0.0\r
      && pos.y >= V.barY && pos.y <= V.barY + 2.0\r
      && pos.x >= 16.0 && pos.x <= 16.0 + V.barPx) {\r
    return vec4f(RULE, 1.0);\r
  }\r
  if (wx < 0.0 || wx >= f32(V.nx) * V.h || wy < 0.0 || wy >= f32(V.ny) * V.h) {\r
    return vec4f(0.0);\r
  }\r
\r
  let pxPerCell = V.h * V.scale;\r
  let blocks = pxPerCell >= GRID_MIN_PX;\r
  var value = 0.0;\r
  if (blocks) {\r
    value = sampleField(clamp(i32(wx / V.h), 0, i32(V.nx) - 1),\r
                        clamp(i32(wy / V.h), 0, i32(V.ny) - 1));\r
  } else {\r
    value = smoothField(wx, wy);\r
  }\r
  var r = max(range[0], 1e-9);\r
  if (V.field == 0u) { r = VORTICITY_SPAN * r; }\r
  var rgb = diverging(value / r);\r
  if (V.field == 1u) { rgb = sequential(value / r); }\r
  if (blocks) {\r
    rgb = mix(rgb, RULE, GRID_INK * gridCoverage(wx, wy, pxPerCell));\r
  }\r
\r
  rgb = mix(rgb, BODY, c);\r
  rgb = mix(rgb, RULE, 1.0 - smoothstep(0.0, 1.5 * w, abs(c - 0.5)));\r
\r
  if (V.nDisc > 0u) {\r
    let px = 1.0 / V.scale;\r
    var ink = 0.0;\r
    var halo = 0.0;\r
    for (var k = 0u; k < V.nDisc; k++) {\r
      ink = max(ink, discInk(discs[k], wx, wy, px, 0.0));\r
      halo = max(halo, discInk(discs[k], wx, wy, px, 1.5 * px));\r
    }\r
    rgb = mix(rgb, PAPER, 0.8 * halo);\r
    rgb = mix(rgb, RULE, ink);\r
  }\r
  return vec4f(rgb, 1.0);\r
}\r
\r
var<workgroup> wField: atomic<u32>;\r
var<workgroup> wVel: atomic<u32>;\r
var<workgroup> wLeak: atomic<u32>;\r
\r
// WGSL has no float atomicAdd, so each workgroup keeps its own sum\r
var<workgroup> wSum: array<f32, 64>;\r
var<workgroup> wCount: array<f32, 64>;\r
\r
// Non-negative floats order like their bits, so an integer max works\r
@compute @workgroup_size(64)\r
fn reduce(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {\r
  if (li == 0u) {\r
    atomicStore(&wField, 0u);\r
    atomicStore(&wVel, 0u);\r
    atomicStore(&wLeak, 0u);\r
  }\r
  workgroupBarrier();\r
\r
  wSum[li] = 0.0;\r
  wCount[li] = 0.0;\r
  workgroupBarrier();\r
\r
  let k = g.x;\r
  let nP = V.nx * V.ny;\r
  let nu = nU();\r
  let nv = V.nx * (V.ny + 1u);\r
\r
  if (k < nP && chi[k] <= 0.5) {\r
    let i = i32(k / V.ny);\r
    let j = i32(k % V.ny);\r
    atomicMax(&wField, bitcast<u32>(abs(sampleField(i, j))));\r
  }\r
  if (k < nu) {\r
    let a = abs(vel[k]);\r
    atomicMax(&wVel, bitcast<u32>(a));\r
    if (chi[nP + k] > 0.5) {\r
      atomicMax(&wLeak, bitcast<u32>(a));\r
      wSum[li] = wSum[li] + a;\r
      wCount[li] = wCount[li] + 1.0;\r
    }\r
  }\r
  if (k < nv) {\r
    let a = abs(vel[nu + k]);\r
    atomicMax(&wVel, bitcast<u32>(a));\r
    if (chi[nP + nu + k] > 0.5) {\r
      atomicMax(&wLeak, bitcast<u32>(a));\r
      wSum[li] = wSum[li] + a;\r
      wCount[li] = wCount[li] + 1.0;\r
    }\r
  }\r
\r
  workgroupBarrier();\r
  if (li == 0u) {\r
    atomicMax(&acc[0], atomicLoad(&wField));\r
    atomicMax(&acc[1], atomicLoad(&wVel));\r
    atomicMax(&acc[2], atomicLoad(&wLeak));\r
    var s = 0.0;\r
    var c = 0.0;\r
    for (var t = 0u; t < 64u; t++) {\r
      s = s + wSum[t];\r
      c = c + wCount[t];\r
    }\r
    partial[g.x / 64u] = vec2f(s, c);\r
  }\r
}\r
\r
@compute @workgroup_size(1)\r
fn settle() {\r
  let raw = bitcast<f32>(atomicLoad(&acc[0]));\r
  let prev = settled[0];\r
  var next = raw;\r
  if (prev > 0.0) { next = mix(prev, raw, 0.15); }\r
  settled[0] = max(next, 1e-9);\r
  settled[1] = bitcast<f32>(atomicLoad(&acc[1]));\r
  settled[2] = bitcast<f32>(atomicLoad(&acc[2]));\r
\r
  var s = 0.0;\r
  var c = 0.0;\r
  for (var i = 0u; i < arrayLength(&partial); i++) {\r
    s = s + partial[i].x;\r
    c = c + partial[i].y;\r
  }\r
  settled[3] = select(0.0, s / c, c > 0.0);\r
}\r
`,xn=64,it=48,rt=8,kn=.35,Mn={vorticity:0,speed:1,pressure:2};class _n{constructor(t,n,i,r){this.canvas=t;const{device:s}=n;this.device=s,this.nx=i.domain.nx,this.ny=i.domain.ny,this.h=O(i),this.groups=Math.ceil(Math.max(n.nP,n.nU,n.nV)/xn);const o=navigator.gpu.getPreferredCanvasFormat();this.ctx=t.getContext("webgpu"),this.ctx.configure({device:s,format:o,alphaMode:"premultiplied"}),this.uniform=s.createBuffer({size:it,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),this.chi=s.createBuffer({size:(r.centre.length+r.u.length+r.v.length)*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),s.queue.writeBuffer(this.chi,0,r.centre),s.queue.writeBuffer(this.chi,r.centre.length*4,r.u),s.queue.writeBuffer(this.chi,(r.centre.length+r.u.length)*4,r.v);const a=i.disks??[];this.nDisc=a.length;const l=new Float32Array(Math.max(1,a.length)*rt);a.forEach((k,v)=>{const y=k.angle_deg*Math.PI/180;l.set([k.x,k.y,k.span,k.thickness,Math.cos(y),Math.sin(y),k.ct,0],v*rt)}),this.discs=s.createBuffer({size:l.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),s.queue.writeBuffer(this.discs,0,l),this.acc=s.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),this.settled=s.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST}),this.staging=s.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}),this.partial=s.createBuffer({size:this.groups*8,usage:GPUBufferUsage.STORAGE});const d={type:"uniform"},h={type:"read-only-storage"},c={type:"storage"},u=GPUShaderStage.COMPUTE,g=GPUShaderStage.FRAGMENT,p=s.createBindGroupLayout({entries:[{binding:0,visibility:u,buffer:d},{binding:1,visibility:u,buffer:h},{binding:2,visibility:u,buffer:h},{binding:3,visibility:u,buffer:h},{binding:4,visibility:u,buffer:c},{binding:5,visibility:u,buffer:c},{binding:7,visibility:u,buffer:c}]}),m=s.createBindGroupLayout({entries:[{binding:0,visibility:g,buffer:d},{binding:1,visibility:g,buffer:h},{binding:2,visibility:g,buffer:h},{binding:3,visibility:g,buffer:h},{binding:6,visibility:g,buffer:h},{binding:8,visibility:g,buffer:h}]}),w=[{binding:0,resource:{buffer:this.uniform}},{binding:1,resource:{buffer:n.vel}},{binding:2,resource:{buffer:n.pres}},{binding:3,resource:{buffer:this.chi}}];this.computeBind=s.createBindGroup({layout:p,entries:[...w,{binding:4,resource:{buffer:this.acc}},{binding:5,resource:{buffer:this.settled}},{binding:7,resource:{buffer:this.partial}}]}),this.renderBind=s.createBindGroup({layout:m,entries:[...w,{binding:6,resource:{buffer:this.settled}},{binding:8,resource:{buffer:this.discs}}]});const x=s.createShaderModule({code:wn});this.reduce=s.createComputePipeline({layout:s.createPipelineLayout({bindGroupLayouts:[p]}),compute:{module:x,entryPoint:"reduce"}}),this.settle=s.createComputePipeline({layout:s.createPipelineLayout({bindGroupLayouts:[p]}),compute:{module:x,entryPoint:"settle"}}),this.pipeline=s.createRenderPipeline({layout:s.createPipelineLayout({bindGroupLayouts:[m]}),vertex:{module:x,entryPoint:"vs"},fragment:{module:x,entryPoint:"fs",targets:[{format:o}]},primitive:{topology:"triangle-list"}})}device;ctx;uniform;chi;discs;nDisc;acc;settled;staging;partial;computeBind;renderBind;reduce;settle;pipeline;groups;words=new ArrayBuffer(it);reading=!1;nx;ny;h;writeUniform(t,n,i){const r=new Uint32Array(this.words,0,3),s=new Float32Array(this.words,12,8),o=new Uint32Array(this.words,44,1),a=this.canvas.height,l=a+n.y*n.scale,d=Math.min(a-18,Math.max(4,l-12));r.set([this.nx,this.ny,Mn[t]]),s.set([this.h,1,n.x,n.y,n.scale,i,d,a]),o.set([this.nDisc]),this.device.queue.writeBuffer(this.uniform,0,this.words)}draw(t,n,i){this.writeUniform(t,n,i);const r=this.device.createCommandEncoder();r.clearBuffer(this.acc,0,4);const s=r.beginComputePass();s.setBindGroup(0,this.computeBind),s.setPipeline(this.reduce),s.dispatchWorkgroups(this.groups),s.setPipeline(this.settle),s.dispatchWorkgroups(1),s.end();const o=this.ctx.getCurrentTexture().createView(),a=r.beginRenderPass({colorAttachments:[{view:o,loadOp:"clear",storeOp:"store",clearValue:{r:0,g:0,b:0,a:0}}]});a.setPipeline(this.pipeline),a.setBindGroup(0,this.renderBind),a.draw(3),a.end(),this.device.queue.submit([r.finish()])}async readStats(){if(this.reading)return null;this.reading=!0;try{const t=this.device.createCommandEncoder();t.copyBufferToBuffer(this.settled,0,this.staging,0,16),t.clearBuffer(this.acc,4,8),this.device.queue.submit([t.finish()]),await this.staging.mapAsync(GPUMapMode.READ);const n=new Float32Array(this.staging.getMappedRange()).slice();return this.staging.unmap(),{range:n[0],maxVel:n[1],leak:n[2],leakMean:n[3]}}finally{this.reading=!1}}destroy(){for(const t of[this.uniform,this.chi,this.discs,this.acc,this.settled,this.staging,this.partial])t.destroy();this.ctx.unconfigure()}}const wt="wakelab-lang";function Pn(){return(new URLSearchParams(location.search).get("lang")??localStorage.getItem(wt)??navigator.language).toLowerCase().startsWith("zh")?"zh":"en"}const Fe=Pn();function Sn(){localStorage.setItem(wt,Fe==="zh"?"en":"zh");const e=new URL(location.href);e.searchParams.delete("lang"),location.assign(e)}const $n={other:"中文",comma:", ",start:"Start",pause:"Pause",restart:"Restart",try:"Try",cases:{cylinder:"cylinder",wing:"stalled wing",tail:"wing and tail",disc:"propeller"},hint:"Drag a body to move it, scroll to zoom, double-click to reset the view.",hintTouch:"Drag a body to move it.",field:{vorticity:"vorticity",speed:"speed",pressure:"pressure"},show:"Show",bar:e=>`bar = ${e}`,tooThin:"the thinnest body is too thin to see at this zoom",moving:(e,t,n)=>`${e} to x = ${t}, y = ${n}. The flow starts over when you let go.`,body:e=>`body ${e}`,disc:e=>`propeller ${e}`,building:"setting up",running:"running",paused:"paused",steps:e=>`${e} steps/s`,gpu:e=>`GPU: ${e}`,diverged:(e,t)=>`The solve blew up at t = ${e}. `+(t===null?"More pressure sweeps or a finer grid usually fixes it.":`${t} pressure sweeps is too few; use 8 or more.`),noGpu:"This browser has no WebGPU, so this is a recording of a cylinder at Re = 100.",flow:"Flow",re:"Reynolds number",slice:"slice",side:"side view",top:"top view",bodies:"Bodies",addBody:"add body",remove:"remove",shape:"shape",shapes:{circle:"cylinder",square:"square",section:"wing section",ellipse:"ellipse",rect:"rectangle"},chord:"size",x:"x",y:"y",aoa:"angle of attack",yaw:"yaw",aspect:"width / length",lost:"A pasted section does not fit in a link. Paste it again; until then this is a cylinder.",propellers:"Propellers",addDisc:"add propeller",thrust:"thrust coefficient",thrustText:(e,t)=>`${e} (${t} in 2D)`,span:"diameter",direction:"direction",grid:"Grid and averaging",cells:"cells per d",length:"length",height:"height",sweeps:"pressure sweeps",starved:"Below 8 the solve blows up.",tstats:"start averaging at",cost:(e,t,n,i)=>`${e} cells`+(t===null?"":`, ${t} steps to t = ${n}`)+(i===null?"":`, about ${i}`),section:"section",sectionHint:"A NACA code, or paste or drop a .dat file from airfoiltools.com.",sectionPlaceholder:"naca2412, 23012, or a .dat",notNaca:"Not a 4- or 5-digit NACA code, and too short to be a coordinate file.",nacaZero:e=>`NACA ${e} has no thickness.`,nacaLine:(e,t)=>`NACA ${e} was never published. The five-digit mean lines are ${t}.`,nacaOk:e=>`NACA ${e}`,points:(e,t)=>`${e||"unnamed section"}, ${t} points`,fixes:{scaled:"rescaled to unit chord",deduped:"dropped a repeated point",reversed:"reversed the winding",te_closed:"closed a blunt trailing edge"},unreadable:e=>`Could not read ${e}.`,cd:"Drag",cl:"Lift",st:"Shedding",opensIn:e=>`averaging starts in ${e}`,opensAt:e=>`averaging starts at t = ${e}`,steady:"steady, no shedding",noPeak:"no clear frequency yet",noBodyHere:"no body",period:e=>`one cycle every ${e} d/U`,allBodies:"all bodies together",status:{OK:"ok",MARGINAL:"borderline",UNVALIDATED:"unproven",INVALID:"fails"},quote:{OK:"every check passes",MARGINAL:"borderline",UNVALIDATED:"unproven",INVALID:"do not quote this"},trust:"Can these numbers be trusted?",allPass:e=>`All ${e} checks pass.`,notAll:(e,t)=>`Not yet: ${e} of ${t} checks do not pass.`,head:{check:"check",measured:"measured",need:"needs",result:"result"},perBody:"Each body",perBodyHead:["body","divided by","Cd","Cd rms","Cl","Cl rms"],history:"Force history",more:"All numbers",rows:{div:"max |div u|",cfl:"max CFL",rate:"speed",window:"averaging window",samples:"samples",cdMean:"Cd mean",cdRms:"Cd rms",cdMax:"Cd max",clMean:"Cl mean",clRms:"Cl rms",clMax:"Cl max",st:"St",ld:"L/D",ref:"divided by",latest:"latest step"},refs:{frontal:"frontal height",chord:"chord",disc:"propeller diameter"},notSampled:"not yet",windowOpens:e=>`from t = ${e}`,windowSpan:(e,t)=>`t = ${e} to ${t}`,startupInWindow:"The average includes the start-up jolt. Start averaging later.",triggerInWindow:e=>`The average starts while the wake is still being nudged, until t = ${e}.`,raw:"Raw output",getTxt:"download .txt",getCsv:"download .csv",source:"source and method",software:"The browser is solving this on the processor, not the graphics card, so it will be slow.",integrated:"Running on integrated graphics. If this machine has a separate graphics card, the browser is not using it.",windowsFix:"On Windows: Settings, System, Display, Graphics, pick the browser, High performance, then restart it.",seconds:e=>`${e} s`,minutes:e=>`${e} min`,hours:e=>`${e} h`,days:"more than two days",advance:e=>`${e} d/U per second`,checks:{cfl:{name:"Time step",need:"CFL ≤ 0.5"},diffusion_number:{name:"Viscous time step",need:"≤ 0.1"},pressure_residual:{name:"Residual divergence",need:"≤ 0.01"},physics_regime:{name:"Flow is still 2D",need:"Re < 190"},plan_view:{name:"Slice",need:"side view"},multi_body:{name:"Bodies",need:"1"},actuator_disc:{name:"Propellers",need:"0"},disc_resolution:{name:"Cells across the propeller",need:"≥ 12"},section_regime:{name:"Boundary layer / thickness",need:"≤ 0.3"},resolution_body:{name:"Cells across the body",need:"≥ 20"},resolution_bl:{name:"Cells in the wall layer",need:"≥ 3"},blockage:{name:"Channel blockage",need:"≤ 5%"},domain_upstream:{name:"Upstream distance",need:"≥ 8 d"},domain_downstream:{name:"Downstream distance",need:"≥ 10 d"},geometry:{name:"Shape error",need:"≤ 1%"},body_leakage:{name:"Flow through the body",need:"≤ 0.5%"},statistics:{name:"Averaging time",need:"≥ 10 cycles"},shedding_peak:{name:"Main frequency share",need:"≥ 80%"},force_consistency:{name:"Two force methods apart",need:"≤ 5%"}}},An={other:"English",comma:"，",start:"开始",pause:"暂停",restart:"重来",try:"试试",cases:{cylinder:"圆柱",wing:"失速机翼",tail:"机翼和尾翼",disc:"螺旋桨"},hint:"拖动物体可以移动它，滚轮缩放，双击恢复视图。",hintTouch:"拖动物体可以移动它。",field:{vorticity:"涡量",speed:"速度",pressure:"压力"},show:"显示",bar:e=>`标尺 = ${e}`,tooThin:"最薄的物体在这个缩放下看不清",moving:(e,t,n)=>`${e} 移到 x = ${t}，y = ${n}。松手后流动重新开始。`,body:e=>`物体 ${e}`,disc:e=>`螺旋桨 ${e}`,building:"准备中",running:"运行中",paused:"已暂停",steps:e=>`每秒 ${e} 步`,gpu:e=>`显卡：${e}`,diverged:(e,t)=>`计算在 t = ${e} 发散。`+(t===null?"增加压力迭代次数或加密网格通常可以解决。":`压力迭代 ${t} 次太少，至少要 8 次。`),noGpu:"这个浏览器不支持 WebGPU，下面是 Re = 100 圆柱绕流的录像。",flow:"来流",re:"雷诺数",slice:"切面",side:"侧视",top:"俯视",bodies:"物体",addBody:"添加物体",remove:"删除",shape:"形状",shapes:{circle:"圆柱",square:"方柱",section:"翼型",ellipse:"椭圆",rect:"矩形"},chord:"尺寸",x:"x",y:"y",aoa:"迎角",yaw:"偏航角",aspect:"宽 / 长",lost:"粘贴的翼型放不进链接，请重新粘贴；在那之前这里是圆柱。",propellers:"螺旋桨",addDisc:"添加螺旋桨",thrust:"推力系数",thrustText:(e,t)=>`${e}（二维 ${t}）`,span:"直径",direction:"方向",grid:"网格与平均",cells:"每 d 网格数",length:"长度",height:"高度",sweeps:"压力迭代",starved:"低于 8 次会发散。",tstats:"开始平均的时刻",cost:(e,t,n,i)=>`${e} 个网格`+(t===null?"":`，到 t = ${n} 需 ${t} 步`)+(i===null?"":`，约 ${i}`),section:"翼型",sectionHint:"NACA 编号，或者粘贴、拖入 airfoiltools.com 的 .dat 文件。",sectionPlaceholder:"naca2412、23012 或 .dat",notNaca:"不是四位或五位 NACA 编号，行数也不够一个坐标文件。",nacaZero:e=>`NACA ${e} 厚度为零。`,nacaLine:(e,t)=>`NACA ${e} 没有公布过。五位数系列的中弧线只有 ${t}。`,nacaOk:e=>`NACA ${e}`,points:(e,t)=>`${e||"未命名翼型"}，${t} 个点`,fixes:{scaled:"已缩放到单位弦长",deduped:"去掉了一个重复点",reversed:"调整了点的顺序",te_closed:"封闭了钝尾缘"},unreadable:e=>`读不了 ${e}。`,cd:"阻力",cl:"升力",st:"涡脱落",opensIn:e=>`${e}后开始平均`,opensAt:e=>`t = ${e} 开始平均`,steady:"定常，没有涡脱落",noPeak:"还没有清楚的频率",noBodyHere:"没有物体",period:e=>`每 ${e} d/U 一个周期`,allBodies:"所有物体合计",status:{OK:"通过",MARGINAL:"勉强",UNVALIDATED:"无依据",INVALID:"不通过"},quote:{OK:"检查全部通过",MARGINAL:"勉强可用",UNVALIDATED:"缺少依据",INVALID:"不能引用"},trust:"这些数字可信吗？",allPass:e=>`${e} 项检查全部通过。`,notAll:(e,t)=>`还不行：${t} 项检查里有 ${e} 项没通过。`,head:{check:"检查",measured:"实测",need:"要求",result:"结果"},perBody:"各个物体",perBodyHead:["物体","参考长度","Cd","Cd rms","Cl","Cl rms"],history:"受力曲线",more:"全部数值",rows:{div:"最大 |div u|",cfl:"最大 CFL",rate:"速度",window:"平均窗口",samples:"样本数",cdMean:"Cd 平均",cdRms:"Cd 均方根",cdMax:"Cd 最大",clMean:"Cl 平均",clRms:"Cl 均方根",clMax:"Cl 最大",st:"St",ld:"升阻比",ref:"参考长度",latest:"最新一步"},refs:{frontal:"迎风高度",chord:"弦长",disc:"螺旋桨直径"},notSampled:"暂无",windowOpens:e=>`从 t = ${e} 开始`,windowSpan:(e,t)=>`t = ${e} 到 ${t}`,startupInWindow:"平均值里包含了启动时的冲击，请推迟开始平均的时刻。",triggerInWindow:e=>`t = ${e} 之前尾流还在被人为扰动，平均开始得太早。`,raw:"原始输出",getTxt:"下载 .txt",getCsv:"下载 .csv",source:"源码与方法",software:"浏览器正在用处理器而不是显卡计算，会很慢。",integrated:"正在使用核显。如果这台机器有独立显卡，浏览器没有用上它。",windowsFix:"Windows：设置 → 系统 → 屏幕 → 显示卡，选择浏览器，改为高性能，再重启浏览器。",seconds:e=>`${e} 秒`,minutes:e=>`${e} 分钟`,hours:e=>`${e} 小时`,days:"两天以上",advance:e=>`每秒 ${e} d/U`,checks:{cfl:{name:"时间步长",need:"CFL ≤ 0.5"},diffusion_number:{name:"粘性时间步长",need:"≤ 0.1"},pressure_residual:{name:"残余散度",need:"≤ 0.01"},physics_regime:{name:"流动仍是二维",need:"Re < 190"},plan_view:{name:"切面",need:"侧视"},multi_body:{name:"物体数量",need:"1"},actuator_disc:{name:"螺旋桨数量",need:"0"},disc_resolution:{name:"螺旋桨上的网格数",need:"≥ 12"},section_regime:{name:"边界层 / 厚度",need:"≤ 0.3"},resolution_body:{name:"物体上的网格数",need:"≥ 20"},resolution_bl:{name:"边界层内的网格数",need:"≥ 3"},blockage:{name:"通道堵塞比",need:"≤ 5%"},domain_upstream:{name:"上游距离",need:"≥ 8 d"},domain_downstream:{name:"下游距离",need:"≥ 10 d"},geometry:{name:"形状误差",need:"≤ 1%"},body_leakage:{name:"穿过物体的流量",need:"≤ 0.5%"},statistics:{name:"平均时长",need:"≥ 10 个周期"},shedding_peak:{name:"主频占比",need:"≥ 80%"},force_consistency:{name:"两种受力算法之差",need:"≤ 5%"}}},f=Fe==="zh"?An:$n,Bn=70,Un=220,Rn=[.05,.1,.2,.5,1,2,5,10,20,50,100],Cn={vorticity:"U/d",speed:"U",pressure:"U²"},En=18,Nn=34,jn=14,Ln=.16,fe=.5,In=3,Dn=10,st=.25;function Tn(e,t,n){const i=e.angle_deg*Math.PI/180,r=Math.cos(i),s=Math.sin(i),o=t-e.x,a=n-e.y,l=Math.abs(r*o+s*a)-.5*e.thickness,d=Math.abs(r*a-s*o)-.5*e.span;return Math.hypot(Math.max(l,0),Math.max(d,0))+Math.min(Math.max(l,d),0)}function Fn(e){const t=q(e);if(t)return t;if(e.kind==="square")return[[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]];const n=[];for(let i=0;i<64;i++){const r=2*Math.PI*i/64;n.push([.5*Math.cos(r),.5*Math.sin(r)])}return n}class Ve{constructor(t,n,i){this.canvas=t,this.ghost=n,this.legend=i,new ResizeObserver(()=>this.resize()).observe(t),this.bindInput(),this.resize()}renderer=null;spec=null;cam={x:0,y:0,scale:1};fitScale=1;field="vorticity";range=0;dragging=null;polys=[];hover=null;moving=null;onMove=()=>{};dpr(){return Math.min(2,devicePixelRatio||1)}resize(){const t=this.dpr(),n=Math.max(1,Math.round(this.canvas.clientWidth*t)),i=Math.max(1,Math.round(this.canvas.clientHeight*t));if(this.canvas.width===n&&this.canvas.height===i)return;const r=this.spec!==null&&Math.abs(this.cam.scale-this.fitScale)<1e-9;this.canvas.width=n,this.canvas.height=i,this.ghost.width=n,this.ghost.height=i,this.spec&&(this.computeFit(),r&&this.reset()),this.draw(this.field)}static extent(t){const n=q(t);if(!n)return{thin:t.d,long:t.d};let i=1/0,r=-1/0,s=1/0,o=-1/0;for(const[d,h]of n)i=Math.min(i,d),r=Math.max(r,d),s=Math.min(s,h),o=Math.max(o,h);const a=(r-i)*t.d,l=(o-s)*t.d;return{thin:Math.min(a,l),long:Math.max(a,l)}}bodySpan(){let t=1/0,n=0;for(const i of U(this.spec)){const r=Ve.extent(i);t=Math.min(t,r.thin),n=Math.max(n,r.long)}if(!Number.isFinite(t)){const i=this.spec.disks?.[0]?.span??1;return{thin:i,long:i}}return{thin:t,long:n}}frame(){const t={x0:1/0,x1:-1/0,y0:1/0,y1:-1/0},n=(i,r,s)=>{t.x0=Math.min(t.x0,i-s),t.x1=Math.max(t.x1,i+s),t.y0=Math.min(t.y0,r-s),t.y1=Math.max(t.y1,r+s)};for(const i of U(this.spec))n(i.x,i.y,i.d);for(const i of this.spec.disks??[])n(i.x,i.y,.5*(i.span+i.thickness));return t}scattered(){return U(this.spec).length>1||(this.spec.disks?.length??0)>0}wholeScale(){const t=this.spec.domain;return Math.min(this.canvas.width/t.lx,this.canvas.height/t.ly)}computeFit(){const t=this.spec.domain,{thin:n}=this.bodySpan(),i=this.spec.body?.d??this.spec.disks?.[0]?.span??1,r=jn*this.dpr(),s=this.frame(),o=Math.min(En,this.canvas.width/this.dpr()/Nn),a=Math.min(t.lx,Math.max(o*i,s.x1-s.x0+2*fe));let l=this.canvas.width/a;this.scattered()&&(l=Math.min(l,this.canvas.height/(s.y1-s.y0+2*fe))),!this.scattered()&&n*l<r&&(l=r/n),this.fitScale=l}reset(){if(!this.spec)return;const t=this.frame();this.computeFit();const n=this.fitScale,i=this.canvas.width/n,r=this.spec.body??{x:t.x0+fe,y:.5*(t.y0+t.y1)};let s=r.x-i*Ln,o=r.y-this.canvas.height/n/2;this.scattered()&&(s=Math.min(s,t.x0-fe),o=.5*(t.y0+t.y1)-this.canvas.height/n/2),s=Math.max(0,Math.min(s,this.spec.domain.lx-i)),this.cam={scale:n,x:s,y:o}}at(t,n){const i=this.canvas.getBoundingClientRect(),r=(t-i.left)*this.dpr(),s=(n-i.top)*this.dpr();return{px:r,py:s,wx:this.cam.x+r/this.cam.scale,wy:this.cam.y+(this.canvas.height-s)/this.cam.scale}}bindInput(){this.canvas.addEventListener("wheel",n=>{if(!this.spec)return;n.preventDefault();const{px:i,py:r,wx:s,wy:o}=this.at(n.clientX,n.clientY),a=Math.exp(-n.deltaY*.0015),l=Math.min(this.fitScale*.25,this.wholeScale()),d=Math.min(this.fitScale*400,Math.max(l,this.cam.scale*a));this.cam={scale:d,x:s-i/d,y:o-(this.canvas.height-r)/d},this.draw(this.field)},{passive:!1}),this.canvas.addEventListener("touchstart",n=>{const{wx:i,wy:r}=this.at(n.touches[0].clientX,n.touches[0].clientY);this.pick(i,r)&&n.preventDefault()},{passive:!1}),this.canvas.addEventListener("pointerdown",n=>{if(!this.spec)return;this.canvas.setPointerCapture(n.pointerId);const{wx:i,wy:r}=this.at(n.clientX,n.clientY),s=this.pick(i,r);if(s){const o=this.positionOf(s);this.moving={target:s,grabX:o.x-i,grabY:o.y-r,...o,fromX:o.x,fromY:o.y},this.canvas.style.cursor="grabbing",this.paintGhost(),this.paintLegend(this.field,this.bar().label);return}this.dragging={px:n.clientX,py:n.clientY},this.canvas.style.cursor="grabbing"}),this.canvas.addEventListener("pointermove",n=>{if(this.moving){const o=this.spec.domain,{wx:a,wy:l}=this.at(n.clientX,n.clientY),d=(h,c)=>Math.min(c,Math.max(0,Math.round(h/st)*st));this.moving.x=d(a+this.moving.grabX,o.lx),this.moving.y=d(l+this.moving.grabY,o.ly),this.paintGhost(),this.paintLegend(this.field,this.bar().label);return}if(this.dragging){const o=this.dpr();this.cam.x-=(n.clientX-this.dragging.px)*o/this.cam.scale,this.cam.y+=(n.clientY-this.dragging.py)*o/this.cam.scale,this.dragging={px:n.clientX,py:n.clientY},this.draw(this.field);return}if(!this.spec)return;const{wx:i,wy:r}=this.at(n.clientX,n.clientY),s=this.pick(i,r);this.canvas.style.cursor=s?"grab":"",(s?.kind!==this.hover?.kind||s?.index!==this.hover?.index)&&(this.hover=s,this.paintGhost())}),this.canvas.addEventListener("pointerleave",()=>{this.moving||!this.hover||(this.hover=null,this.paintGhost())});const t=n=>{this.canvas.hasPointerCapture(n.pointerId)&&this.canvas.releasePointerCapture(n.pointerId),this.canvas.style.cursor="";const i=this.moving;if(i){this.moving=null,this.paintGhost(),this.paintLegend(this.field,this.bar().label),(i.x!==i.fromX||i.y!==i.fromY)&&this.onMove(i.target,i.x,i.y);return}this.dragging&&(this.dragging=null)};this.canvas.addEventListener("pointerup",t),this.canvas.addEventListener("pointercancel",t),this.canvas.addEventListener("dblclick",()=>{this.reset(),this.draw(this.field)})}pick(t,n){if(!this.spec)return null;let i=null,r=Dn*this.dpr()/this.cam.scale;return U(this.spec).forEach((s,o)=>{const a=Ie(s,t,n,this.polys[o]);a<r&&(r=a,i={kind:"body",index:o})}),(this.spec.disks??[]).forEach((s,o)=>{const a=Tn(s,t,n);a<r&&(r=a,i={kind:"disk",index:o})}),i}positionOf(t){const n=t.kind==="body"?U(this.spec)[t.index]:this.spec.disks[t.index];return{x:n.x,y:n.y}}toScreen(t,n){return[(t-this.cam.x)*this.cam.scale,this.canvas.height-(n-this.cam.y)*this.cam.scale]}paintGhost(){const t=this.ghost.getContext("2d");if(t.clearRect(0,0,this.ghost.width,this.ghost.height),!this.spec)return;const n=this.dpr();if(this.hover&&!this.moving){const i=this.positionOf(this.hover);this.strokeItem(t,this.hover,i.x,i.y,"#aaa",n)}this.moving&&this.strokeItem(t,this.moving.target,this.moving.x,this.moving.y,"#06c",1.5*n)}strokeItem(t,n,i,r,s,o){if(t.save(),t.strokeStyle=s,t.lineWidth=o,t.beginPath(),n.kind==="body"){const a=U(this.spec)[n.index],l=-a.angle_deg*Math.PI/180,d=Math.cos(l),h=Math.sin(l);Fn(a).forEach(([c,u],g)=>{const[p,m]=this.toScreen(i+a.d*(d*c-h*u),r+a.d*(h*c+d*u));g===0?t.moveTo(p,m):t.lineTo(p,m)})}else{const a=this.spec.disks[n.index],l=a.angle_deg*Math.PI/180,d=Math.cos(l),h=Math.sin(l),c=.5*a.thickness,u=.5*a.span;[[-c,-u],[c,-u],[c,u],[-c,u]].forEach(([g,p],m)=>{const[w,x]=this.toScreen(i+d*g-h*p,r+h*g+d*p);m===0?t.moveTo(w,x):t.lineTo(w,x)})}t.closePath(),t.stroke(),t.restore()}setSpec(t,n,i){this.renderer?.destroy(),this.spec=t,this.range=0,this.polys=U(t).map(q),this.moving=null,this.hover=null,this.renderer=new _n(this.canvas,n,t,i),this.reset(),this.paintGhost()}clear(){this.renderer?.destroy(),this.renderer=null,this.spec=null,this.polys=[],this.paintGhost()}bar(){for(const t of Rn){const n=t*this.cam.scale;if(n>=Bn&&n<=Un)return{px:n,label:`${t} d`}}return{px:0,label:""}}draw(t){if(this.field=t,!this.renderer||!this.spec)return;const n=this.bar();this.renderer.draw(t,this.cam,n.px),this.paintLegend(t,n.label)}async readStats(){const t=await this.renderer?.readStats()??null;return t&&this.spec&&(this.range=t.range,this.paintLegend(this.field,this.bar().label)),t}paintLegend(t,n){const i=this.moving;if(i){const d=i.target.index+1;this.legend.textContent=f.moving(i.target.kind==="body"?f.body(d):f.disc(d),i.x,i.y);return}const r=this.range*(t==="vorticity"?kn:1),s=r>=.05,o=t==="speed"?"0":(-r).toFixed(1),a=document.createElement("span");a.className=t==="speed"?"ramp one":"ramp";const l=[`${s?r.toFixed(1):""} ${Cn[t]}`,n?f.bar(n):"",this.bodySpan().thin*this.cam.scale/this.dpr()<In?f.tooThin:""].filter(Boolean).join(f.comma);this.legend.replaceChildren(`${f.field[t]} ${s?o:""}`,a,l)}}const Vn=400;function re(e,t,n){const i=document.createElement(e);return t&&(i.className=t),n!==void 0&&(i.textContent=n),i}function Gn(e){const t=/^\s*(?:naca[\s\-_]*)?(\d{4,5})\s*$/i.exec(e);if(!t)return f.notNaca;const n=t[1];return n.endsWith("00")?f.nacaZero(n):f.nacaLine(n,Object.keys(we).sort().join(", "))}function On(e,t,n){return[f.points(e,t),...n.map(i=>f.fixes[i]??i)].join(", ")}function ot(e){if(!e.trim())return null;if(Jt(e))try{const n=Xt(e);return{ok:!0,pick:{kind:"points",name:n.name,points:n.points,fixes:n.fixes},summary:On(n.name,n.points.length,n.fixes)}}catch(n){return{ok:!1,why:n instanceof Error?n.message:String(n)}}const t=De(e);return t===null?{ok:!1,why:Gn(e)}:{ok:!0,pick:{kind:"naca",code:t.code},summary:f.nacaOk(t.code)}}let qn=0;function Wn(e,t=!0){const n=re("div","airfoil"),i=re("textarea");i.id=`airfoil-${qn+=1}`,i.rows=1,i.spellcheck=!1,i.placeholder=f.sectionPlaceholder;const r=re("label",void 0,f.section);r.htmlFor=i.id;const s=re("p","hint");n.append(r,i,s),t&&n.append(re("p","hint",f.sectionHint));let o="",a=0;const l=d=>{i.rows=Math.min(8,Math.max(1,i.value.trim().split(`
`).length));const h=ot(i.value);if(i.classList.toggle("bad",h!==null&&!h.ok),s.textContent=h===null?"":h.ok?h.summary:h.why,s.classList.toggle("bad",h!==null&&!h.ok),s.hidden=h===null,clearTimeout(a),h===null||!h.ok)return;const c=()=>{const u=JSON.stringify(h.pick);u!==o&&(o=u,e(h.pick))};d?c():a=setTimeout(c,Vn)};return i.oninput=()=>l(!1),i.onblur=()=>l(!0),n.ondragover=d=>{d.preventDefault(),n.classList.add("over")},n.ondragleave=()=>n.classList.remove("over"),n.ondrop=d=>{d.preventDefault(),n.classList.remove("over");const h=d.dataTransfer?.files?.[0];h&&h.text().then(c=>{i.value=c,l(!0)},()=>{s.hidden=!1,s.classList.add("bad"),s.textContent=f.unreadable(h.name)})},s.hidden=!0,{root:n,show(d){i.value=d;const h=ot(d);h?.ok&&(o=JSON.stringify(h.pick)),l(!1)},dispose(){clearTimeout(a)}}}function xt(e){return f.advance(String(Number(e.toPrecision(3))))}function Yn(e,t,n){return!(n>0)||e>=t?null:(t-e)/n}function kt(e){return e<90?f.seconds(Math.max(1,Math.round(e))):e<5400?f.minutes(Math.round(e/60)):e<48*3600?f.hours((e/3600).toFixed(1)):f.days}const pe=e=>e==="naca"||e==="polygon",zn=["circle","square","naca","polygon","ellipse","rect"],A={d:[.1,4,.05],angle:[-45,45,1],aspect:[.05,2,.05],span:[.2,3,.1],discAngle:[-90,90,5]},Ce=30,Ee=20,Hn=.1,Ge=.95,Mt=8,_t=.3,Pt=4;function C(e,t,n){return Math.min(n,Math.max(t,e))}function Kn(e){return e<100?Math.round(e/5)*5:e<500?Math.round(e/10)*10:Math.round(e/50)*50}const Oe=10,qe=3e3,me=e=>Math.round(Math.log10(e)*200),St=e=>C(Kn(10**(e/200)),Oe,qe);function ee(e,t){return{kind:"circle",naca:"0012",points:null,sectionName:"",lostPoints:!1,d:1,x:Math.round(e*_t),y:t/2,angleDeg:0,aspect:1}}function Xn(e){const n=e.bodies[e.bodies.length-1]??ee(e.lx,e.ly);return{...ee(e.lx,e.ly),kind:"naca",d:.5,x:C(n.x+Pt,0,e.lx),y:n.y,angleDeg:0,sectionName:"NACA 0012"}}function Jn(e){const t=e.disks[e.disks.length-1],n=e.bodies[0]??ee(e.lx,e.ly);return{ctM:.6,span:1,x:C((t?t.x:n.x+3)+(t?Pt:0),0,e.lx),y:t?C(t.y-1.5,0,e.ly):n.y,angleDeg:0}}function Qn(e){return e.kind==="polygon"?e.sectionName||"section":e.kind==="naca"?`naca${e.naca}`:e.kind}function Zn(e){return{kind:e.kind,x:e.x,y:e.y,d:e.d,angle_deg:e.kind==="circle"?0:e.angleDeg,naca:e.kind==="naca"?e.naca:null,points:e.kind==="polygon"?e.points:null,ref:e.kind==="polygon"?"chord":null,aspect:e.aspect}}function ei(e){return{x:e.x,y:e.y,span:e.span,angle_deg:e.angleDeg,ct:ut(e.ctM),thickness:Hn}}function $t(e){const t=Math.round(e.lx*e.cellsPerD),n=Math.round(e.ly*e.cellsPerD),i=e.bodies.map(Zn);return{name:[e.bodies.map(Qn).join("+"),e.disks.length===1?"disc":e.disks.length>1?`${e.disks.length}disc`:"",e.view==="top"?"top":"",`re${e.re}`].filter(Boolean).join("-"),kind:"external",view:e.view,domain:{lx:e.lx,ly:e.ly,nx:t,ny:n},flow:{re:e.re,u_inf:1,inlet:"uniform",walls:"slip"},time:{t_end:1e6,t_stats_start:e.tStats,dt:null,cfl_target:.5},body:i[0]??null,extra:i.length>1?i.slice(1):null,disks:e.disks.length>0?e.disks.map(ei):null,numerics:It,version:Lt}}function ti(e,t,n){const i=e.split("_");if(i.length!==7)return null;const r=(l,d,h,c)=>{const u=Number(i[l]);return Number.isFinite(u)?C(u,d,h):c},s=ee(t,n),o=i[0];s.lostPoints=o==="polygon",s.kind=!zn.includes(o)||o==="polygon"?"circle":o;const a=De(i[1])?i[1]:s.naca;return s.naca=a,s.kind==="naca"&&(s.sectionName=`NACA ${a}`),s.d=r(2,A.d[0],A.d[1],s.d),s.x=r(3,0,t,s.x),s.y=r(4,0,n,s.y),s.angleDeg=r(5,A.angle[0],A.angle[1],s.angleDeg),s.aspect=r(6,A.aspect[0],A.aspect[1],s.aspect),s}function ni(e,t,n){const i=e.split("_");if(i.length!==5)return null;const r=(s,o,a,l)=>{const d=Number(i[s]);return Number.isFinite(d)?C(d,o,a):l};return{ctM:r(0,0,Ge,.6),span:r(1,A.span[0],A.span[1],1),x:r(2,0,t,Math.round(t*_t)+3),y:r(3,0,n,n/2),angleDeg:r(4,A.discAngle[0],A.discAngle[1],0)}}function ii(e){return[e.kind,e.kind==="naca"?e.naca:"-",e.d,e.x,e.y,e.angleDeg,e.aspect].join("_")}function ri(e){return[e.ctM,e.span,e.x,e.y,e.angleDeg].join("_")}function si(){const e=new URLSearchParams(location.search),t=(c,u,g,p)=>{const m=Number(e.get(c));return e.has(c)&&Number.isFinite(m)?C(m,g,p):u},n=Math.round(t("lx",Ce,8,60)/2)*2,i=Math.round(t("ly",Ee,4,40)/2)*2,r=e.get("view"),s=e.get("field"),o={re:St(me(t("re",100,Oe,qe))),cellsPerD:Math.round(t("cells",12,4,32)/2)*2,lx:n,ly:i,sorSweeps:Math.round(t("sor",32,4,128)/4)*4,tStats:t("tstats",40,0,200),field:s==="speed"||s==="pressure"?s:"vorticity",view:r==="top"?"top":"side",bodies:[],disks:[]};for(let c=1;e.has(`b${c}`);c++){const u=ti(e.get(`b${c}`),n,i);u&&o.bodies.push(u)}for(let c=1;e.has(`k${c}`);c++){const u=ni(e.get(`k${c}`),n,i);u&&o.disks.push(u)}if(e.has("b1")||e.has("k1"))return o;const a=e.get("shape"),l=e.get("naca"),d=l&&De(l)?l:"0012",h=ee(n,i);return h.kind=a==="square"||a==="naca"?a:"circle",h.naca=d,h.sectionName=h.kind==="naca"?`NACA ${d}`:"",h.angleDeg=t("angle",0,A.angle[0],A.angle[1]),o.bodies.push(h),e.get("tail")==="1"&&o.bodies.push({...ee(n,i),kind:"naca",sectionName:"NACA 0012",d:t("tchord",.4,A.d[0],1),x:C(h.x+t("tgap",4,1,12),0,n),y:C(h.y+t("trise",0,-4,4),0,i),angleDeg:t("tangle",-2,-20,20)}),e.get("disc")==="1"&&o.disks.push({ctM:t("dct",.6,0,Ge),span:t("dspan",1,A.span[0],A.span[1]),x:C(h.x+t("dgap",3,-6,12),0,n),y:C(h.y+t("drise",0,-4,4),0,i),angleDeg:t("dangle",0,A.discAngle[0],A.discAngle[1])}),o}function oi(){const e=new URLSearchParams(location.search).get("run");return e!==null?e==="1":!matchMedia("(prefers-reduced-motion: reduce)").matches}function $(e,t,n){const i=document.createElement(e);return t&&(i.className=t),n!==void 0&&(i.textContent=n),i}let ai=0;function ye(e,t,n){const i=$("div","ctl"),r=$("p","hint");r.hidden=!0,n.id||(n.id=`ctl-${ai+=1}`);const s=$("label",void 0,t);return s.htmlFor=n.id,i.append($("span","val"),s,n,r),e.append(i),{root:i,readout:i.querySelector(".val"),note:r}}function Me(e,t){const n=$("div");return n.append($("h3",void 0,t)),e.append(n),n}function ci(e,t){const n=$("details");return n.append($("summary",void 0,t)),e.append(n),n}function At(e,t,n,i){const r=$("input");return r.type="range",r.min=String(e),r.max=String(t),r.step=String(n),r.value=String(i),r}function at(e,t){const n=$("select");for(const[i,r]of e){const s=$("option",void 0,r);s.value=i,n.append(s)}return n.value=t,n}function T(e){const[t,n,i]=e.range,r=At(t,n,i,e.get()),s=ye(e.host,e.label,r);return r.oninput=()=>{e.set(Number(r.value)),e.onLive()},r.onchange=()=>e.onSettled(),{row:s,refresh(){if(e.bounds){const[a,l]=e.bounds();r.min=String(a),r.max=String(l)}s.readout.textContent=e.text();const o=e.get();Number(r.value)!==o&&(r.value=String(o))}}}const J=(e,t=2)=>Number(e.toFixed(t));class li{settings;onChange=()=>{};bodyHost;diskHost;bodyUis=[];diskUis=[];painters=[];sweepRow;costNote;rate=0;constructor(t,n){this.settings=si();const i=this.settings;for(const p of["vorticity","speed","pressure"]){const m=$("option",void 0,f.field[p]);m.value=p,n.append(m)}n.value=i.field,n.onchange=()=>{i.field=n.value,this.commit("redraw")};const r=Me(t,f.flow),s=At(me(Oe),me(qe),1,me(i.re)),o=ye(r,f.re,s);this.painters.push(()=>{o.readout.textContent=String(i.re)}),s.oninput=()=>{i.re=St(Number(s.value)),this.paint()},s.onchange=()=>this.commit("rebuild");const a=Me(t,f.bodies);this.bodyHost=$("div");const l=$("button","add",f.addBody);l.onclick=()=>{i.bodies.push(Xn(i)),this.rebuildLists(),this.commit("rebuild")},a.append(this.bodyHost,l);const d=Me(t,f.propellers);this.diskHost=$("div");const h=$("button","add",f.addDisc);h.onclick=()=>{i.disks.push(Jn(i)),this.rebuildLists(),this.commit("rebuild")},d.append(this.diskHost,h);const c=ci(t,f.grid),u=at([["side",f.side],["top",f.top]],i.view);ye(c,f.slice,u),u.onchange=()=>{i.view=u.value,this.rebuildLists(),this.commit("rebuild")},this.simple(c,f.cells,[4,32,2],()=>i.cellsPerD,p=>{i.cellsPerD=p},()=>String(i.cellsPerD),"rebuild"),this.simple(c,f.length,[8,60,2],()=>i.lx,p=>{i.lx=p},()=>`${i.lx} d`,"rebuild"),this.simple(c,f.height,[4,40,2],()=>i.ly,p=>{i.ly=p},()=>`${i.ly} d`,"rebuild");const g=this.simple(c,f.sweeps,[4,128,4],()=>i.sorSweeps,p=>{i.sorSweeps=p},()=>String(i.sorSweeps),"restat");this.sweepRow=g.row,this.simple(c,f.tstats,[0,200,2],()=>i.tStats,p=>{i.tStats=p},()=>`t = ${i.tStats}`,"redraw"),this.costNote=$("p","hint"),c.append(this.costNote),this.rebuildLists(),this.paint()}simple(t,n,i,r,s,o,a){const l=T({host:t,label:n,range:i,get:r,set:s,text:o,onLive:()=>this.paint(),onSettled:()=>this.commit(a)});return this.painters.push(l.refresh),l}moveItem(t,n,i,r){const s=t==="body"?this.settings.bodies[n]:this.settings.disks[n];s&&(s.x=i,s.y=r,this.commit("rebuild"))}setRate(t){this.rate=t,this.paintCost()}paintCost(){const t=this.settings;if(this.costNote.hidden=t.bodies.length===0&&t.disks.length===0,this.costNote.hidden)return;const n=$t(t),i=n.domain.nx*n.domain.ny,r=t.tStats<=0?null:Math.ceil(t.tStats/bt(n,O(n),ft(n)));this.costNote.textContent=f.cost(i.toLocaleString("en-US"),r===null?null:r.toLocaleString("en-US"),t.tStats,r===null||this.rate<=0?null:kt(r/this.rate))}commit(t){this.paint(),this.writeQuery(),this.onChange(t)}rebuildLists(){const t=this.settings;for(const n of[...this.bodyUis,...this.diskUis])n.dispose();this.bodyUis=t.bodies.map((n,i)=>this.bodyUi(i)),this.bodyHost.replaceChildren(...this.bodyUis.map(n=>n.root)),this.diskUis=t.disks.map((n,i)=>this.diskUi(i)),this.diskHost.replaceChildren(...this.diskUis.map(n=>n.root))}head(t,n){const i=$("h4",void 0,t);if(n){const r=$("button",void 0,f.remove);r.setAttribute("aria-label",`${f.remove} ${t}`),r.onclick=n,i.append(r)}return i}bodyUi(t){const n=this.settings,i=()=>n.bodies[t],r=$("div","item"),s=t===0,o=n.bodies.length>1||n.disks.length>0;r.append(this.head(f.body(t+1),o?()=>{n.bodies.splice(t,1),this.rebuildLists(),this.commit("rebuild")}:null));const a=[["circle",f.shapes.circle],["square",f.shapes.square],["section",f.shapes.section],["ellipse",f.shapes.ellipse],["rect",f.shapes.rect]],l=at(a,pe(i().kind)?"section":i().kind);ye(r,f.shape,l),l.onchange=()=>{const p=i();l.value==="section"?(pe(p.kind)||(p.kind=p.points?"polygon":"naca"),p.kind==="naca"&&d.show(p.naca)):p.kind=l.value,this.commit("rebuild")};const d=Wn(p=>{const m=i();m.lostPoints=!1,p.kind==="naca"?(m.kind="naca",m.naca=p.code,m.points=null,m.sectionName=`NACA ${p.code}`):(m.kind="polygon",m.points=p.points,m.sectionName=p.name),this.commit("rebuild")},s);r.append(d.root),i().kind==="naca"&&d.show(i().naca);const h=$("p","hint bad",f.lost);r.append(h);const c=[T({host:r,label:f.chord,range:A.d,get:()=>i().d,set:p=>{i().d=p},text:()=>`${J(i().d)} d`,onLive:()=>this.paint(),onSettled:()=>this.commit("rebuild")}),T({host:r,label:f.x,range:[0,Ce,.25],bounds:()=>[0,n.lx],get:()=>i().x,set:p=>{i().x=p},text:()=>`${J(i().x)} d`,onLive:()=>this.paint(),onSettled:()=>this.commit("rebuild")}),T({host:r,label:f.y,range:[0,Ee,.25],bounds:()=>[0,n.ly],get:()=>i().y,set:p=>{i().y=p},text:()=>`${J(i().y)} d`,onLive:()=>this.paint(),onSettled:()=>this.commit("rebuild")})],u=T({host:r,label:f.aoa,range:A.angle,get:()=>i().angleDeg,set:p=>{i().angleDeg=p},text:()=>`${i().angleDeg}°`,onLive:()=>this.paint(),onSettled:()=>this.commit("rebuild")}),g=T({host:r,label:f.aspect,range:A.aspect,get:()=>i().aspect,set:p=>{i().aspect=p},text:()=>String(J(i().aspect)),onLive:()=>this.paint(),onSettled:()=>this.commit("rebuild")});return{root:r,dispose:()=>d.dispose(),refresh:()=>{const p=i();for(const m of[...c,u,g])m.refresh();l.value=pe(p.kind)?"section":p.kind,u.row.root.classList.toggle("off",p.kind==="circle"),u.row.root.querySelector("input").disabled=p.kind==="circle",u.row.root.querySelector("label").textContent=n.view==="top"?f.yaw:f.aoa,g.row.root.hidden=p.kind!=="ellipse"&&p.kind!=="rect",d.root.hidden=!pe(p.kind),h.hidden=!p.lostPoints}}}diskUi(t){const n=this.settings,i=()=>n.disks[t],r=$("div","item"),s=n.disks.length>1||n.bodies.length>0;r.append(this.head(f.disc(t+1),s?()=>{n.disks.splice(t,1),this.rebuildLists(),this.commit("rebuild")}:null));const o=()=>this.paint(),a=()=>this.commit("rebuild"),l=T({host:r,label:f.thrust,range:[0,Ge,.05],get:()=>i().ctM,set:c=>{i().ctM=c},text:()=>f.thrustText(i().ctM.toFixed(2),ut(i().ctM).toFixed(2)),onLive:o,onSettled:a}),d=T({host:r,label:f.span,range:A.span,get:()=>i().span,set:c=>{i().span=c},text:()=>`${J(i().span)} d`,onLive:o,onSettled:a}),h=[T({host:r,label:f.x,range:[0,Ce,.25],bounds:()=>[0,n.lx],get:()=>i().x,set:c=>{i().x=c},text:()=>`${J(i().x)} d`,onLive:o,onSettled:a}),T({host:r,label:f.y,range:[0,Ee,.25],bounds:()=>[0,n.ly],get:()=>i().y,set:c=>{i().y=c},text:()=>`${J(i().y)} d`,onLive:o,onSettled:a}),T({host:r,label:f.direction,range:A.discAngle,get:()=>i().angleDeg,set:c=>{i().angleDeg=c},text:()=>`${i().angleDeg}°`,onLive:o,onSettled:a})];return{root:r,dispose:()=>{},refresh:()=>{for(const c of[l,d,...h])c.refresh()}}}paint(){const t=this.settings;for(const i of t.bodies)i.x=C(i.x,0,t.lx),i.y=C(i.y,0,t.ly);for(const i of t.disks)i.x=C(i.x,0,t.lx),i.y=C(i.y,0,t.ly);for(const i of this.painters)i();for(const i of[...this.bodyUis,...this.diskUis])i.refresh();const n=t.sorSweeps<Mt;this.sweepRow.note.hidden=!n,this.sweepRow.note.className="hint bad",this.sweepRow.note.textContent=n?f.starved:"",this.paintCost()}writeQuery(){const t=this.settings,n=new URLSearchParams({re:String(t.re),cells:String(t.cellsPerD),lx:String(t.lx),ly:String(t.ly),sor:String(t.sorSweeps),tstats:String(t.tStats),field:t.field,view:t.view});t.bodies.forEach((i,r)=>n.set(`b${r+1}`,ii(i))),t.disks.forEach((i,r)=>n.set(`k${r+1}`,ri(i))),history.replaceState(null,"",`${location.pathname}?${n}`)}}const di=[/swiftshader/,/lavapipe/,/llvmpipe/,/\bwarp\b/,/basic render/],hi=[/\bgen-\d/,/\bxe-lp/,/\bxe2-lp/];function ui(e){const t=e.toLowerCase();return di.some(n=>n.test(t))?"software":hi.some(n=>n.test(t))?"integrated":"unclassified"}function ct(e,t){const n=ui(t);e.hidden=n==="unclassified",n!=="unclassified"&&(e.textContent=[n==="software"?f.software:f.integrated,navigator.userAgent.includes("Windows")?f.windowsFix:""].filter(Boolean).join(" "))}const fi={cd:["shedding_peak"],cl:[],st:["force_consistency"]},pi=2,gi=["blockage","geometry","body_leakage","shedding_peak","force_consistency"];function F(e){if(e==null||!Number.isFinite(e))return"";if(e===0)return"0";const t=Math.abs(e);return t<.001||t>=1e5?e.toExponential(3):e.toPrecision(4).replace(/\.?0+$/,"")}function mi(e){return e.id==="plan_view"?f.top:e.measured===null||!Number.isFinite(e.measured)?"–":gi.includes(e.id)?`${Number((100*e.measured).toPrecision(2))}%`:String(Number(e.measured.toPrecision(3)))}function B(e,t=4){if(e==null||!Number.isFinite(e))return"";const n=e.toFixed(t);return Number(n)===0?n.replace("-",""):n}function N(e,t,n){const i=document.createElement(e);return t&&(i.className=t),n!==void 0&&(i.textContent=n),i}function _e(e,t=[]){const n=N("table");if(e.length>0){const i=N("tr");e.forEach((s,o)=>i.append(N("th",t.includes(o)?"num":void 0,s)));const r=N("thead");r.append(i),n.append(r)}return n.append(N("tbody")),n}function ge(e,t=[]){const n=N("tr");return e.forEach((i,r)=>{const s=N("td",t[r]);s.append(i),n.append(s)}),n}class Pe{root=N("div");value=N("b");note=N("p");constructor(t){this.root.append(N("h3",void 0,t),this.value,this.note)}set(t,n,i){this.value.textContent=t||"–",this.value.classList.toggle("off",!t),this.note.textContent=n,this.note.className=i??""}}class yi{constructor(t,n){this.trace=n,this.verdict=t.verdict,t.readouts.append(this.cd.root,this.cl.root,this.st.root),this.perBodyHost=t.perBody,this.perBodyHost.append(N("h2",void 0,f.perBody),this.perBodyTable),t.checks.append(this.checkTable),t.all.append(this.allTable),new ResizeObserver(()=>{this.last&&this.renderTrace(this.last)}).observe(n)}cd=new Pe(`${f.cd} Cd`);cl=new Pe(`${f.cl} Cl`);st=new Pe(`${f.st} St`);allTable=_e([],[1]);perBodyHost;perBodyTable=_e(f.perBodyHead,[2,3,4,5]);checkTable=_e([f.head.check,f.head.measured,f.head.need,f.head.result],[1]);verdict;last=null;render(t){this.last=t,this.renderReadouts(t),this.renderPerBody(t),this.renderChecks(t.validity.checks),this.renderAll(t),this.renderTrace(t)}gate(t,n){const i=n.filter(r=>!fi[t].includes(r.id));return i.length===0?"UNVALIDATED":Ue(i)}renderReadouts(t){const n=t.stats,i=t.validity.checks;if(t.refKind===null){this.cd.set("",f.noBodyHere),this.cl.set("",f.noBodyHere),this.st.set("",f.noBodyHere);return}if(!n){const a=Yn(t.t,t.tStatsStart,t.running?t.advance:0),l=a===null?f.opensAt(F(t.tStatsStart)):f.opensIn(kt(a));for(const d of[this.cd,this.cl,this.st])d.set("",l);return}const r=t.perBody?`${f.allBodies}${f.comma}`:"",s=this.gate("cd",i),o=this.gate("cl",i);if(this.cd.set(B(n.cdMean,3),r+f.quote[s],s),this.cl.set(B(n.clMean,3),r+f.quote[o],o),n.steady)this.st.set("",f.steady);else if(n.st===null)this.st.set("",f.noPeak);else{const a=this.gate("st",i);this.st.set(B(n.st,3),f.quote[a],a)}}renderPerBody(t){this.perBodyHost.hidden=t.perBody===null,this.perBodyTable.tBodies[0].replaceChildren(...(t.perBody??[]).map(n=>ge([n.label,`${f.refs[n.refKind]} ${F(n.refLength)} d`,B(n.stats?.cdMean),B(n.stats?.cdRms),B(n.stats?.clMean),B(n.stats?.clRms)],[void 0,void 0,"num","num","num","num"])))}renderChecks(t){const n=t.filter(r=>r.status!=="OK").length;this.verdict.textContent=n===0?f.allPass(t.length):f.notAll(n,t.length);const i=[...t].sort((r,s)=>be.indexOf(s.status)-be.indexOf(r.status));this.checkTable.tBodies[0].replaceChildren(...i.map(r=>{const s=f.checks[r.id];return ge([s?.name??r.id,mi(r),s?.need??r.threshold,N("span",r.status,f.status[r.status])],[void 0,"num","need","res"])}))}renderAll(t){const n=t.stats,i=f.rows,r=[];if(n)r.push([i.cdMean,B(n.cdMean)],[i.cdRms,B(n.cdRms)],[i.cdMax,B(n.cdMax)],[i.clMean,B(n.clMean)],[i.clRms,B(n.clRms)],[i.clMax,B(n.clMax)],[i.st,n.st===null?f.steady:`${n.st.toFixed(4)}, ${f.period(F(1/n.st))}`],[i.ld,n.cdMean===0?"":F(n.clMean/n.cdMean)]);else if(t.series.last){const{cd:a,cl:l}=t.series.last;r.push([i.latest,`Cd ${B(a)}, Cl ${B(l)}`])}r.push([i.ref,`${f.refs[t.refKind??"disc"]}, ${F(t.refLength)} d`],[i.window,n?f.windowSpan(F(n.tFrom),F(n.tTo)):f.windowOpens(F(t.tStatsStart))],[i.samples,(n?.n??0).toLocaleString("en-US")],[i.rate,t.advance>0?`${f.steps(t.stepsPerSecond.toFixed(0))}, ${xt(t.advance)}`:f.notSampled],[i.cfl,F(t.maxCfl)||f.notSampled],[i.div,F(t.maxDiv)||f.notSampled]);const s=r.map(a=>ge(a,[void 0,"num"])),o=[t.keepsImpulsiveStart?f.startupInWindow:"",t.keepsTrigger?f.triggerInWindow(F(t.triggerT)):""].filter(Boolean);for(const a of o)s.unshift(ge([N("span","INVALID",a),""]));this.allTable.tBodies[0].replaceChildren(...s)}renderTrace(t){const n=Math.min(2,devicePixelRatio||1),i=Math.max(1,Math.round(this.trace.clientWidth*n)),r=Math.max(1,Math.round(this.trace.clientHeight*n));(this.trace.width!==i||this.trace.height!==r)&&(this.trace.width=i,this.trace.height=r);const s=this.trace.getContext("2d");s.clearRect(0,0,i,r);const o=t.series.length;if(o<2)return;const a=t.series.t[0],l=t.series.t[o-1],d=g=>(g-a)/Math.max(1e-9,l-a)*i,h=t.series.from(pi),c=o-h>=8?h:0;l>t.tStatsStart&&(s.fillStyle="#eef0f4",s.fillRect(d(Math.max(a,t.tStatsStart)),0,i,r)),s.save(),s.beginPath(),s.rect(0,0,i,r),s.clip();const u=Math.max(1,Math.floor(o/(4*i)));for(const[g,p]of[[t.series.cd,"#23272e"],[t.series.cl,"#2f68b2"]]){let m=1/0,w=-1/0;for(let y=c;y<o;y++)Number.isFinite(g[y])&&(m=Math.min(m,g[y]),w=Math.max(w,g[y]));if(!Number.isFinite(m))continue;const x=Math.max(.01,(w-m)*.12),k=m-x,v=w+x;s.beginPath();for(let y=0;y<o;y+=u){const _=r-(g[y]-k)/(v-k)*r;y===0?s.moveTo(d(t.series.t[y]),_):s.lineTo(d(t.series.t[y]),_)}s.strokeStyle=p,s.lineWidth=1.25*n,s.stroke()}s.restore()}}function Ne(e,t){const n=e.length;for(let i=1,r=0;i<n;i++){let s=n>>1;for(;r&s;s>>=1)r^=s;if(r^=s,i<r){let o=e[i];e[i]=e[r],e[r]=o,o=t[i],t[i]=t[r],t[r]=o}}for(let i=2;i<=n;i<<=1){const r=i>>1;for(let s=0;s<r;s++){const o=-2*Math.PI*s/i,a=Math.cos(o),l=Math.sin(o);for(let d=0;d<n;d+=i){const h=e[d+s],c=t[d+s],u=e[d+s+r]*a-t[d+s+r]*l,g=e[d+s+r]*l+t[d+s+r]*a;e[d+s]=h+u,t[d+s]=c+g,e[d+s+r]=h-u,t[d+s+r]=c-g}}}}function vi(e,t){const n=e.length;for(let i=0;i<n;i++)t[i]=-t[i];Ne(e,t);for(let i=0;i<n;i++)e[i]/=n,t[i]=-t[i]/n}function bi(e){const t=e.length,n=2*t,i=new Float64Array(t),r=new Float64Array(t);for(let c=0;c<t;c++){const u=Math.PI*(c*c%n)/t;i[c]=Math.cos(u),r[c]=Math.sin(u)}let s=1;for(;s<n;)s<<=1;const o=new Float64Array(s),a=new Float64Array(s),l=new Float64Array(s),d=new Float64Array(s);for(let c=0;c<t;c++)o[c]=e[c]*i[c],a[c]=-e[c]*r[c],l[c]=i[c],d[c]=r[c],c>0&&(l[s-c]=i[c],d[s-c]=r[c]);Ne(o,a),Ne(l,d);for(let c=0;c<s;c++){const u=o[c]*l[c]-a[c]*d[c];a[c]=o[c]*d[c]+a[c]*l[c],o[c]=u}vi(o,a);const h=new Float64Array((t>>1)+1);for(let c=0;c<h.length;c++){const u=o[c]*i[c]+a[c]*r[c],g=a[c]*i[c]-o[c]*r[c];h[c]=u*u+g*g}return h}const Se=3;function wi(e,t,n=1,i=1){const r=t.length;if(r<64)return[null,0];let s=0;for(let b=1;b<e.length;b++)s+=e[b]-e[b-1];const o=s/(e.length-1);let a=0;for(let b=0;b<r;b++)a+=t[b];a/=r;const l=(r-1)/2;let d=0,h=0;for(let b=0;b<r;b++)d+=(b-l)*(t[b]-a),h+=(b-l)**2;const c=d/h,u=new Float64Array(r);let g=0,p=0;for(let b=0;b<r;b++)g+=(t[b]-a)**2,u[b]=t[b]-a-c*(b-l),p+=u[b]**2;if(g<=0||p<=1e-24*g)return[null,0];for(let b=0;b<r;b++)u[b]*=.5-.5*Math.cos(2*Math.PI*b/(r-1));const m=bi(u);m[0]=0;let w=0;for(let b=0;b<m.length;b++)w+=m[b];const x=m.length-1;if(w<=0||Se+2>x)return[null,0];let k=Se;for(let b=Se+1;b<x-1;b++)m[b]>m[k]&&(k=b);const v=m[k-1],y=m[k],_=m[k+1];let I=0;if(v>0&&y>0&&_>0){const b=Math.log(v),le=Math.log(y),ie=Math.log(_),de=b-2*le+ie;de!==0&&(I=.5*(b-ie)/de)}const E=1/(r*o);return[(k*E+I*E)*i/n,(v+y+_)/w]}function xi(e,t,n=1,i=1){return!t||t<=0||e.length<2?0:(e[e.length-1]-e[0])*t*n/i}function lt(e){let t=0;for(let r=0;r<e.length;r++)t+=e[r];t/=e.length;let n=0,i=-1/0;for(let r=0;r<e.length;r++)n+=(e[r]-t)**2,e[r]>i&&(i=e[r]);return[t,Math.sqrt(n/e.length),i]}function $e(e,t){let n=0;for(let r=0;r<t.length;r++)t[r]&&n++;const i=new Float64Array(n);for(let r=0,s=0;r<t.length;r++)t[r]&&(i[s++]=e[r]);return i}function Bt(e,t,n,i){const r=$e(e,i);if(r.length===0)return null;const s=$e(t,i),o=$e(n,i),[a,l,d]=lt(s),[h,c,u]=lt(o),[g,p]=wi(r,o);return{cd_mean:a,cd_rms:l,cd_max:d,cl_mean:h,cl_rms:c,cl_max:u,st:g,_peak_fraction:p,_cycles:xi(r,g)}}const ki=64,Mi=.005,dt=1<<17;class _i{t=[];cd=[];cl=[];cdBody=[];clBody=[];push(t,n,i,r,s){if(this.t.push(t),this.cd.push(n),this.cl.push(i),this.t.length>dt)for(const o of[this.t,this.cd,this.cl,...this.cdBody,...this.clBody])o.splice(0,dt/4);if(!(!r||!s)){for(;this.cdBody.length<r.length;)this.cdBody.push([]),this.clBody.push([]);for(let o=0;o<this.cdBody.length;o++)this.cdBody[o].push(r[o]),this.clBody[o].push(s[o])}}clear(){this.t.length=0,this.cd.length=0,this.cl.length=0,this.cdBody.length=0,this.clBody.length=0}get length(){return this.t.length}get last(){const t=this.t.length;return t===0?null:{t:this.t[t-1],cd:this.cd[t-1],cl:this.cl[t-1]}}from(t){let n=0;for(;n<this.t.length&&this.t[n]<t;)n++;return n}}function Ut(e,t,n){const i=e.cdBody[n],r=e.clBody[n];if(!i||!r||i.length!==e.length)return null;const s=e.from(t);if(e.length-s<2)return null;const o=new Array(e.length);for(let l=0;l<e.length;l++)o[l]=l>=s;const a=Bt(e.t,i,r,o);return a?{cdMean:a.cd_mean,cdRms:a.cd_rms,clMean:a.cl_mean,clRms:a.cl_rms,clMax:a.cl_max}:null}function Pi(e,t){const n=e.from(t),i=e.length-n;if(i<2)return null;const r=new Array(e.length);for(let a=0;a<e.length;a++)r[a]=a>=n;const s=Bt(e.t,e.cd,e.cl,r);if(!s)return null;const o=s.cl_rms<Mi;return{n:i,enough:i>=ki,tFrom:e.t[n],tTo:e.t[e.length-1],cdMean:s.cd_mean,cdRms:s.cd_rms,cdMax:s.cd_max,clMean:s.cl_mean,clRms:s.cl_rms,clMax:s.cl_max,st:o?null:s.st,peakFraction:o?0:s._peak_fraction,cycles:o?0:s._cycles,steady:o}}window.wakelabAlive=!0;const Si=15,Rt=32,$i=4,Ae=32,Ai=200,Bi=[[f.cases.cylinder,"?"],[f.cases.wing,"?re=1000&cells=14&lx=26&ly=12&b1=naca_2412_4_6.5_6_18_1"],[f.cases.tail,"?re=800&cells=14&lx=28&ly=12&b1=naca_2412_4_6_6.5_10_1&b2=naca_0012_2_14_5.5_-4_1"],[f.cases.disc,"?re=400&lx=26&ly=12&b1=ellipse_-_4_13_6_0_0.3&k1=0.7_2.4_7_6_0"]];function Ui(e,t){const n=e.kind==="naca"?`NACA ${e.naca}`:e.kind==="polygon"?f.shapes.section:f.shapes[e.kind];return`${f.body(t+1)}, ${n}`}const S=e=>document.getElementById(e),Ri=S("field"),Ci=S("legend"),Q=S("status"),ht=S("device"),Ct=S("raw"),Ei=S("dl-txt"),Ni=S("dl-csv"),je=S("toggle");document.documentElement.lang=Fe==="zh"?"zh-CN":"en";for(const e of document.querySelectorAll("[data-t]"))e.textContent=String(f[e.dataset.t]);matchMedia("(pointer: coarse)").matches&&(S("hint").textContent=f.hintTouch);S("lang").textContent=f.other;S("lang").onclick=Sn;S("cases").append(...Bi.map(([e,t])=>{const n=document.createElement("a");return n.href=t,n.textContent=e,n}));const te=new Ve(Ri,S("ghost"),Ci),Z=new li(S("controls"),S("field-pick")),ji=new yi({readouts:S("readouts"),perBody:S("per-body"),verdict:S("verdict"),checks:S("checks"),all:S("all")},S("trace")),R=new _i;let M=null,W=0,ae=oi(),L=!1,Be=4,K=null,X=null,ne=null,We=null,D=0,z="";async function Li(e){const{nx:t,ny:n}=e.domain,i=O(e),r=U(e),s=oe(r,G(t,i,!1),G(n,i,!1),i);let o=0;for(const l of s)o+=l;const a=await Te.create(e,Rt);if(a.hRefBody.length!==r.length)throw a.destroy(),new Error(`the solver divides ${a.hRefBody.length} bodies and the spec asks for ${r.length}; the per-body forces would be attributed to the wrong body`);return{solver:a,chi:{centre:s,u:oe(r,G(t+1,i,!0),G(n,i,!1),i),v:oe(r,G(t,i,!1),G(n+1,i,!0),i)},areaRaster:o*i*i,areaNominal:r.reduce((l,d)=>l+qt(d),0),refs:r.map((l,d)=>({label:Ui(l,d),refKind:ke(l),refLength:a.hRefBody[d]}))}}function ve(e){z=e,L=!1,window.wakelabReady=!0,ce(),M||window.wakelabFail?.(e)}function ce(){const e=M?.solver;if(Q.dataset.error=z?"1":"0",Q.dataset.t=e?e.t.toFixed(4):"",Q.dataset.steps=e?String(e.steps):"",Q.dataset.running=L?"1":"0",je.textContent=ae&&!z?f.pause:f.start,je.disabled=z!=="",z){Q.textContent=z;return}if(!e){Q.textContent=f.building;return}Q.textContent=[L?f.running:f.paused,`t = ${e.t.toFixed(1)}`,D>0?f.steps(D.toFixed(0)):"",f.gpu(e.adapterName)].filter(Boolean).join(f.comma)}function Ii(e){if(!M)return"";const{solver:t}=M,n=t.spec,i=n.body,r=o=>o.padEnd(16," "),s=[`case            ${n.name}`,"solver          preflight webgpu, red-black SOR to a fixed budget",`adapter         ${t.adapterName}`,"",`${r("grid")}${n.domain.nx} x ${n.domain.ny} = ${n.domain.nx*n.domain.ny} cells`,`${r("h")}${O(n).toExponential(4)} d`,`${r("domain")}${n.domain.lx} x ${n.domain.ly} d`,...U(n).map((o,a)=>`${r(a===0?"body":`body ${a+1}`)}${o.kind}${o.naca?` ${o.naca}`:""} chord ${o.d} d at x = ${o.x} d, y = ${o.y} d, angle_deg ${o.angle_deg}`),...(n.disks??[]).flatMap((o,a)=>[`${r(n.disks.length>1?`disc ${a+1}`:"disc")}x = ${o.x} d, y = ${o.y} d, span ${o.span} d, thickness ${o.thickness} d, angle_deg ${o.angle_deg}`,`${r("")}ct ${o.ct.toFixed(6)} in the 2D convention, thrust ${(.5*n.flow.u_inf**2*o.ct*o.span).toFixed(6)}, ${(o.span/O(n)).toFixed(1)} x ${(o.thickness/O(n)).toFixed(1)} cells`]),`${r("view")}${n.view==="top"?"top, a horizontal slice: no wing lift in plane":"side, a vertical slice"}`,`${r("angles")}${n.view==="top"?"positive is nose left (yaw)":"positive is nose up"}`,`${r("reference")}${i?`${ke(i)} = ${t.hRef.toFixed(6)} d${n.extra?.length?", the primary body only":""}`:`disc span = ${t.hRef.toFixed(6)} d, there being no body`}`,...M.refs.length>1?M.refs.map((o,a)=>`${r(a===0?"  per body":"")}${o.label}: ${o.refKind} = ${o.refLength.toFixed(6)} d`):[],"",`${r("re")}${n.flow.re}`,`${r("nu")}${t.nu.toExponential(4)}`,`${r("u_inf")}${n.flow.u_inf}`,`${r("walls")}${n.flow.walls}`,`${r("dt")}${t.dt.toExponential(4)} d/u`,`${r("diffusion")}${(t.nu*t.dt/t.h**2).toExponential(4)}`,`${r("sor sweeps")}${t.sorSweeps}`,`${r("penalty iters")}${n.numerics.penalty_iters}`,`${r("eta")}${n.numerics.eta}`,"",`${r("step")}${t.steps}`,`${r("t")}${t.t.toFixed(4)} d/u`,`${r("rate")}${D>0?`${D.toFixed(0)} steps/s, ${xt(D*t.dt)}`:"not measured yet"}`,`${r("max cfl")}${K===null?"not sampled yet":K.toFixed(4)}`,`${r("max |div u|")}${X===null?"not sampled yet":X.toExponential(4)}`,`${r("body leak")}${ne===null?"not sampled yet":`${(100*ne).toFixed(3)} % of u_inf`}`];if(e){if(s.push("",`${r("window")}t ${e.tFrom.toFixed(3)} .. ${e.tTo.toFixed(3)}, n = ${e.n}`,`${r("cd_mean")}${e.cdMean.toFixed(6)}`,`${r("cd_rms")}${e.cdRms.toFixed(6)}`,`${r("cd_max")}${e.cdMax.toFixed(6)}`,`${r("cl_mean")}${e.clMean.toFixed(6)}`,`${r("cl_rms")}${e.clRms.toFixed(6)}`,`${r("cl_max")}${e.clMax.toFixed(6)}`,`${r("st")}${e.st===null?"none":e.st.toFixed(6)}`,`${r("cycles")}${e.cycles.toFixed(2)}`),M.refs.length>1){s.push("");for(const[o,a]of M.refs.entries()){const l=Ut(R,n.time.t_stats_start,o);s.push(`${r(o===0?"per body":"")}${a.label}: `+(l?`cd_mean ${l.cdMean.toFixed(6)}, cd_rms ${l.cdRms.toFixed(6)}, cl_mean ${l.clMean.toFixed(6)}, cl_rms ${l.clRms.toFixed(6)}`:"not reported by this solver"))}}}else s.push("","no averaging window yet");return s.join(`
`)}function Di(){const e=["t,cd,cl"];for(let t=0;t<R.length;t++)e.push(`${R.t[t]},${R.cd[t]},${R.cl[t]}`);return e.join(`
`)}function Et(e,t,n){e.onclick=()=>{e.dataset.url&&URL.revokeObjectURL(e.dataset.url);const i=URL.createObjectURL(new Blob([n()],{type:t}));e.dataset.url=i,e.href=i}}Et(Ei,"text/plain",()=>Ct.textContent??"");Et(Ni,"text/csv",Di);function Ti(e){return!M||M.refs.length<2?null:M.refs.map((t,n)=>({...t,stats:Ut(R,e,n)}))}function xe(){if(!M)return;const{solver:e}=M,t=e.spec.time.t_stats_start,n=Pi(R,t);ji.render({validity:bn({spec:e.spec,maxCfl:K,maxDiv:X,diffusionNumber:e.nu*e.dt/e.h**2,areaRaster:M.areaRaster,areaNominal:M.areaNominal,cycles:n?.cycles??0,peakFraction:n?.peakFraction??0,steady:n?.steady??!1,cdPen:n?.cdMean??R.last?.cd??null,leakMax:e.steps>0?ne:null,leakMean:e.steps>0?We:null}),stats:n,series:R,tStatsStart:t,t:e.t,maxDiv:X,maxCfl:K,advance:D*e.dt,stepsPerSecond:D,running:L,triggerT:e.spec.numerics.trigger_t,refKind:e.spec.body?ke(e.spec.body):null,refLength:e.hRef,keepsImpulsiveStart:R.length>0&&R.from(t)===0&&R.t[0]<=1.5*e.dt,keepsTrigger:t<e.spec.numerics.trigger_t,perBody:Ti(t)}),Z.setRate(D),Ct.textContent=Ii(n),ce()}function Ye(){M&&te.draw(Z.settings.field)}async function ze(){if(!M)return;const{solver:e}=M,t=await te.readStats();t&&(K=Math.max(K??0,t.maxVel*e.dt/e.h),e.steps>0&&(ne=Math.max(ne??0,t.leak/e.spec.flow.u_inf),We=t.leakMean/e.spec.flow.u_inf))}let se=null;function Nt(){return se||(se=Fi().finally(()=>{se=null})),se}async function Fi(){let e=0,t=0,n=0,i=0,r=0;for(;L&&M;){const s=W,o=M,a=performance.now(),l=Be;if(e>0&&a-e<1e3){const c=t/(a-e)*1e3;D=D===0?c:.9*D+.1*c}e=a,t=l;const d=o.solver.steps;try{const c=await o.solver.run(l);if(s!==W)continue;const u=o.solver.steps>=Ae;if(u&&d<Ae&&await te.readStats(),s!==W)continue;for(const g of c){const[p,m]=o.solver.coefficients(g.fx,g.fy);if(!Number.isFinite(p)||!Number.isFinite(m)){ve(f.diverged(g.t.toFixed(2),o.solver.sorSweeps<Mt?o.solver.sorSweeps:null));return}const w=o.solver.bodyCoefficients(g.fxBody,g.fyBody);R.push(g.t,p,m,w.map(x=>x[0]),w.map(x=>x[1]))}if((o.solver.steps>=r+Ae||o.solver.steps<r)&&(r=o.solver.steps,X=Math.max(X??0,await o.solver.maxDivergence())),s!==W)continue;Ye(),u&&(i+=1)%$i===1&&await ze()}catch(c){ve(String(c instanceof Error?c.message:c));return}if(s!==W)continue;const h=performance.now();if(Be=Math.min(Rt,Math.max(1,Math.round(.5*Be*(1+Si/Math.max(1,h-a))))),(h-n>Ai||!L)&&(xe(),n=h),o.solver.errors.length>0){ve(`WebGPU: ${o.solver.errors.join(" | ")}`);return}if(!L||!M)return;await new Promise(c=>requestAnimationFrame(c))}}async function He(){const e=++W;L=!1,z="",R.clear(),K=null,X=null,ne=null,We=null,D=0;const t=M;if(M=null,ct(ht,""),ce(),await se,e===W)try{const n=$t(Z.settings),i=await Li(n);if(e!==W){i.solver.destroy();return}if(M=i,i.solver.sorSweeps=Z.settings.sorSweeps,ct(ht,i.solver.adapterName),te.setSpec(n,i.solver.handles(),i.chi),t?.solver.destroy(),Ye(),await ze(),e!==W)return;xe(),window.wakelabReady=!0,L=ae,ce(),L&&Nt()}catch(n){te.clear(),t?.solver.destroy(),ve(String(n instanceof Error?n.message:n))}}function Vi(){z||(ae=!ae,L=ae&&M!==null,ce(),L&&Nt())}Z.onChange=e=>{if(e==="rebuild"){He();return}e==="restat"&&M&&(M.solver.sorSweeps=Z.settings.sorSweeps,R.clear(),K=null,X=null),Ye(),xe(),L||ze().then(xe)};je.onclick=Vi;S("reset").onclick=()=>void He();te.onMove=(e,t,n)=>Z.moveItem(e.kind,e.index,t,n);function Gi(){const e=document.createElement("p");e.textContent=f.noGpu;const t=document.createElement("video");t.src="./wake.mp4",t.poster="./wake.jpg",t.muted=!0,t.loop=!0,t.autoplay=!matchMedia("(prefers-reduced-motion: reduce)").matches,t.playsInline=!0,t.controls=!0,S("stage").replaceChildren(t),S("stage").before(e),document.body.classList.add("still"),window.wakelabReady=!0}navigator.gpu&&await navigator.gpu.requestAdapter()?He():Gi();
