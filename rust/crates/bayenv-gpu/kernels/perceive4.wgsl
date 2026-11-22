// Input version 4 (bayenv-sim obs_v4.rs, rust/docs/obs-v4.md): inputs 358..1885 after the v3 row, for every policy
// car due a decision, after perceive (the state after the step with obs_after_step). The CPU encoder is the
// definition; tests/obs_v4_parity.rs compares the rows.
//   358..385  junction summary of the next junction on my route (4 header + 4 approaches x 6)
//   386..445  traffic ahead: [left, own, right] lane x 5 distance bins x [density, mean speed, slowest, coverage]
//   446..1885 bird's-eye grid, 6 channels x 16 rows x 15 columns (channel-major), accumulated in `inputs` (the row is this thread's)
// Injected: INS (= OBS4), V4_TB_OFF
// #include common.wgsl

@group(1) @binding(0) var<storage, read> veh: array<Veh>;
@group(1) @binding(1) var<storage, read> par: array<VPar>;
@group(1) @binding(2) var<storage, read> pose: array<vec4f>;
@group(1) @binding(3) var<storage, read> hstarts: array<u32>;
@group(1) @binding(4) var<storage, read> hitems: array<u32>;
@group(1) @binding(5) var<storage, read_write> inputs: array<f32>;
@group(1) @binding(6) var<storage, read> v4tab: array<u32>;
@group(1) @binding(7) var<storage, read> tbk: array<u32>;
@group(1) @binding(8) var<storage, read> starts: array<u32>;
@group(1) @binding(9) var<storage, read> order: array<u32>;

const JN_OFF: u32 = 358u;
const TA_OFF: u32 = 386u;
const GRID_OFF: u32 = 446u;
const GC: u32 = 240u;          // cells per channel (16 rows x 15 columns)
const FOV_COS: f32 = -0.17364818;

fn policyDue4(i: u32) -> bool {
  let v = veh[i];
  if (v.state != DRIVING || (v.flags & F_POLICY) == 0u) { return false; }
  return P.decideEvery <= 1u || (simStep() + i) % P.decideEvery == 0u;
}
/** perceive.js movementAhead */
fn movAhead4(j: u32, within: f32) -> i32 {
  if (P.hasJ == 0u) { return -1; }
  let v = veh[j]; let m = vConn(v); if (m >= 0) { return m; }
  let pj = par[j];
  if (pj.routeLen == 0u || v.routePos + 1u >= pj.routeLen) { return -1; }
  if (eLength(v.edge) - v.s - 0.5 * pj.length > within) { return -1; }
  return jMovement(v.edge, vLane(v), routeEdge(pj, v.routePos + 1u));
}
fn wrapA(a: f32) -> f32 { return atan2(sin(a), cos(a)); }

/** obs_v4.rs V4Tables::graph_dist: graph distance of edge f from edge e (m), or -1 */
fn graphDist(e: u32, f: u32) -> i32 {
  var lo = v4tab[e]; var hi = v4tab[e + 1u];
  let base = P.E + 1u;
  loop {
    if (lo >= hi) { break; }
    let mid = (lo + hi) / 2u;
    if ((v4tab[base + mid] & 0xfffffu) < f) { lo = mid + 1u; } else { hi = mid; }
  }
  if (lo < v4tab[e + 1u] && (v4tab[base + lo] & 0xfffffu) == f) { return i32(v4tab[base + lo] >> 20u); }
  return -1;
}
/** obs_v4.rs V4Tables::same_surface */
fn sameSurface(e: u32, s: f32, seg: u32, fj: u32, d: f32, yj: f32, fwd: f32) -> bool {
  if (fj == e) { return true; }
  let gd = graphDist(e, fj);
  if (gd >= 0 && f32(gd) <= 1.5 * d + 10.0) { return true; }
  let sr = clamp(s + fwd, 0.0, eLength(e));
  let p = edgePoint(e, sr, 0.0, seg);
  return abs(yj - p.y) < 3.0;
}

fn junctionBlock(i: u32, b: u32) {
  let o = b + JN_OFF;
  inputs[o + 1u] = 1.0;
  for (var k = 0u; k < 4u; k = k + 1u) { inputs[o + 4u + k * 6u + 4u] = 1.0; }
  if (P.hasJ == 0u) { return; }
  let mi = movAhead4(i, 150.0); if (mi < 0) { return; }
  let m = u32(mi);
  let eIn = movInEdge(m);
  let v = veh[i]; let pi = par[i];
  let hlI = 0.5 * pi.length; let hwI = 0.5 * pi.width; let hI = pose[i].w;
  let tMe = v.s - movSIn(m);
  inputs[o + 1u] = min(max(-tMe - hlI, 0.0) / 150.0, 1.0);
  inputs[o + 3u] = select(0.0, 1.0, vConn(v) >= 0);
  var apE: array<u32, 16>; var apA: array<f32, 16>; var n = 0u;
  let c0 = jConfBegin(m); let c1 = jConfBegin(m + 1u);
  for (var r = c0; r < c1; r = r + 1u) {
    let e2 = movInEdge(jConfAt(r).x);
    if (e2 == eIn || n >= 16u) { continue; }
    var dup = false; for (var q = 0u; q < n; q = q + 1u) { if (apE[q] == e2) { dup = true; } }
    if (dup) { continue; }
    apE[n] = e2; apA[n] = wrapA(bitcast<f32>(world[e2 * 16u + 13u]) - hI); n = n + 1u;
  }
  if (n == 0u) { return; }
  // sort by (angle, edge)
  for (var a = 1u; a < n; a = a + 1u) {
    var q = a;
    loop {
      if (q == 0u) { break; }
      let p = q - 1u;
      if (apA[p] < apA[q] || (apA[p] == apA[q] && apE[p] < apE[q])) { break; }
      let te = apE[p]; apE[p] = apE[q]; apE[q] = te; let ta = apA[p]; apA[p] = apA[q]; apA[q] = ta;
      q = p;
    }
  }
  inputs[o] = 1.0;
  inputs[o + 2u] = f32(min(n, 4u)) / 4.0;
  for (var k = 0u; k < min(n, 4u); k = k + 1u) {
    let e2 = apE[k]; let len2 = eLength(e2);
    var cnt = 0u; var tmin = 3.0e38; var inbox = false;
    for (var l = 0u; l < max(eLanes(e2), 1u); l = l + 1u) {
      let key = eLaneBase(e2) + l;
      let lo = starts[key]; var q = starts[key + 1u];
      loop {
        if (q <= lo) { break; }
        q = q - 1u;
        let j = order[q]; let vj = veh[j];
        if (vj.edge != e2) { continue; }
        if (vj.s < len2 - 70.0) { break; }   // the list is s-ascending (pre-step); 10 m margin for the step's travel
        if ((vj.state != DRIVING && vj.state != CRASHED) || vLane(vj) != l || vj.s < len2 - 60.0) { continue; }
        cnt = cnt + 1u;
        let mj = movAhead4(j, 60.0); if (mj < 0) { continue; }
        let hlJ = 0.5 * par[j].length;
        var spd = 0.0; if (vj.state == DRIVING) { spd = vj.speed; }
        for (var r = c0; r < c1; r = r + 1u) {
          let cf = jConfAt(r);
          if (cf.x != u32(mj)) { continue; }
          let dj = bitcast<f32>(cf.w) - (vj.s - movSIn(u32(mj)));
          if (dj < -hlJ - hwI - 0.5) { continue; }
          var t = dj / max(spd, 0.1);
          if (abs(dj) < hlJ + hwI + 0.5) { t = 0.0; }
          tmin = min(tmin, t);
          if (vConn(vj) >= 0) { inbox = true; }
        }
      }
    }
    let at = o + 4u + k * 6u;
    inputs[at] = 1.0; inputs[at + 1u] = cos(apA[k]); inputs[at + 2u] = sin(apA[k]);
    inputs[at + 3u] = min(f32(cnt) / 10.0, 1.0);
    inputs[at + 4u] = select(1.0, min(tmin / 10.0, 1.0), tmin < 1.0e38);
    inputs[at + 5u] = select(0.0, 1.0, inbox);
  }
}

fn taBin(c: f32) -> u32 { if (c < 50.0) { return 0u; } if (c < 100.0) { return 1u; } if (c < 200.0) { return 2u; } if (c < 350.0) { return 3u; } return 4u; }

fn trafficBlock(i: u32, b: u32) {
  var cnt: array<u32, 15>; var sum: array<u32, 15>; var mn: array<u32, 15>; var cov: array<f32, 15>;
  for (var k = 0u; k < 15u; k = k + 1u) { cnt[k] = 0u; sum[k] = 0u; mn[k] = 0xffffffffu; cov[k] = 0.0; }
  let v = veh[i]; let pi = par[i];
  let e0 = v.edge; let n0 = i32(max(eLanes(e0), 1u));
  let fromLeft = n0 - 1 - clamp(i32(vLane(v)), 0, n0 - 1);
  let onRoute = pi.routeLen > 0u && v.routePos < pi.routeLen && routeEdge(pi, v.routePos) == e0;
  var acc = -v.s;
  var k = v.routePos; if (!onRoute) { k = 0u; }
  var done = false;
  for (var hop = 0u; hop < 64u; hop = hop + 1u) {
    var e = e0; if (onRoute) { e = routeEdge(pi, k); }
    let n = i32(max(eLanes(e), 1u));
    let lk = clamp(n - 1 - fromLeft, 0, n - 1);
    let nb = v4tab[V4_TB_OFF + 2u * e + 1u]; let tb0 = v4tab[V4_TB_OFF + 2u * e]; let len = eLength(e);
    for (var bk = 0u; bk < nb; bk = bk + 1u) {
      let start = acc + 25.0 * f32(bk);
      if (start < 0.0) { continue; }
      let blen = min(25.0, len - 25.0 * f32(bk));
      let c = start + 0.5 * blen;
      if (c >= 500.0) { done = true; break; }
      let bin = taBin(c);
      for (var q = 0; q < 3; q = q + 1) {
        let l = lk + 1 - q;
        if (l < 0 || l >= n) { continue; }
        let x = 3u * (tb0 + u32(l) * nb + bk);
        let s = u32(q) * 5u + bin;
        cnt[s] = cnt[s] + tbk[x]; sum[s] = sum[s] + tbk[x + 1u]; mn[s] = min(mn[s], tbk[x + 2u]); cov[s] = cov[s] + blen;
      }
    }
    if (done) { break; }
    acc = acc + len;
    if (acc >= 500.0 || !onRoute || k + 1u >= pi.routeLen) { break; }
    k = k + 1u;
  }
  let w = array<f32, 5>(50.0, 50.0, 100.0, 150.0, 150.0);
  for (var s = 0u; s < 15u; s = s + 1u) {
    let at = b + TA_OFF + s * 4u;
    let c = f32(cnt[s]);
    inputs[at] = select(0.0, min(c / (cov[s] / 1000.0) / 150.0, 1.0), cov[s] > 0.0);
    inputs[at + 1u] = select(1.0, min(f32(sum[s]) / c / 100.0 / 30.0, 1.0), cnt[s] > 0u);
    inputs[at + 2u] = select(1.0, min(f32(mn[s]) / 100.0 / 30.0, 1.0), cnt[s] > 0u);
    inputs[at + 3u] = min(cov[s] / w[s % 5u], 1.0);
  }
}

fn gridBlock(i: u32, b: u32) {
  let g0 = b + GRID_OFF;
  for (var k = 0u; k < 6u * GC; k = k + 1u) { inputs[g0 + k] = 0.0; }
  let v = veh[i]; let pp = pose[i];
  let x = pp.x; let z = pp.z; let h = pp.w; let c = cos(h); let s = sin(h); let sp = v.speed;
  let e = v.edge; let si = v.s; let seg = v.seg;
  let R = 94.5; let ox = x + 40.0 * c; let oz = z + 40.0 * s;
  let inv = 1.0 / P.cellSize;
  let cx0 = i32(floor((ox - R) * inv)); let cx1 = i32(floor((ox + R) * inv));
  let cz0 = i32(floor((oz - R) * inv)); let cz1 = i32(floor((oz + R) * inv));
  for (var cz = cz0; cz <= cz1; cz = cz + 1) {
    for (var cx = cx0; cx <= cx1; cx = cx + 1) {
      let cell = (bitcast<u32>(cx) & P.wMask) | ((bitcast<u32>(cz) & P.hMask) << P.wBits);
      for (var t = hstarts[cell]; t < hstarts[cell + 1u]; t = t + 1u) {
        let j = hitems[t]; if (j == i) { continue; }
        let st = veh[j].state; if (st != DRIVING && st != CRASHED) { continue; }
        let q = pose[j];
        let dx = q.x - x; let dz = q.z - z;
        let fwd = dx * c + dz * s; let left = dx * s - dz * c;
        if (fwd < -40.0 || fwd >= 120.0 || left < -37.5 || left >= 37.5) { continue; }
        let d = sqrt(dx * dx + dz * dz);
        if (!(d <= 30.0 || fwd >= FOV_COS * d)) { continue; }
        let vj = veh[j];
        if (!sameSurface(e, si, seg, vj.edge, d, q.y, fwd)) { continue; }
        let r = min(u32((fwd + 40.0) / 10.0), 15u); let col = min(u32((left + 37.5) / 5.0), 14u);
        let k = g0 + r * 15u + col;
        let crashed = st != DRIVING;
        var vo = vj.speed; if (crashed) { vo = 0.0; }
        let co = cos(q.w); let so = sin(q.w);
        let rvx = vo * co - sp * c; let rvz = vo * so - sp * s;
        let dh = q.w - h;
        inputs[k] = inputs[k] + 1.0;
        inputs[k + GC] = inputs[k + GC] + (rvx * c + rvz * s);
        inputs[k + 2u * GC] = inputs[k + 2u * GC] + (rvx * s - rvz * c);
        inputs[k + 3u * GC] = inputs[k + 3u * GC] + cos(dh);
        inputs[k + 4u * GC] = inputs[k + 4u * GC] + sin(dh);
        if (crashed || vj.speed < 0.5) { inputs[k + 5u * GC] = inputs[k + 5u * GC] + 1.0; }
      }
    }
  }
  for (var k = 0u; k < GC; k = k + 1u) {
    let n = inputs[g0 + k];
    if (n == 0.0) { continue; }
    inputs[g0 + k] = min(n / 3.0, 1.0);
    inputs[g0 + GC + k] = clamp(inputs[g0 + GC + k] / n / 20.0, -1.0, 1.0);
    inputs[g0 + 2u * GC + k] = clamp(inputs[g0 + 2u * GC + k] / n / 20.0, -1.0, 1.0);
    inputs[g0 + 3u * GC + k] = inputs[g0 + 3u * GC + k] / n;
    inputs[g0 + 4u * GC + k] = inputs[g0 + 4u * GC + k] / n;
    inputs[g0 + 5u * GC + k] = inputs[g0 + 5u * GC + k] / n;
  }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= P.cap || !hasFeat(FEAT_POLICY) || !policyDue4(i)) { return; }
  let b = i * INS;
  for (var k = JN_OFF; k < GRID_OFF; k = k + 1u) { inputs[b + k] = 0.0; }
  junctionBlock(i, b);
  trafficBlock(i, b);
  gridBlock(i, b);
}
