//! Input-version-4 brain observation on the CPU: the v3 row (358 floats, obs_v3.rs V3Encoder, unchanged) followed by
//! a field-of-view block, so every v3 net's weights carry over to the first 358 inputs. The GPU's `ObsMode::V4`
//! (bayenv-gpu `kernels/perceive4.wgsl`, `kernels/traffic4.wgsl`) writes the same rows; `tests/obs_v4_parity.rs`
//! checks them against each other. Design and the alternatives considered: rust/docs/obs-v4.md (DECISIONS.md 52).
//!
//! # Layout (OBS4 = 1886 f32)
//! ```text
//!    0..357   the v3 row (obs_v3.rs)
//!  358..385   junction summary, the next junction on the route (JN_*): 4 header floats, then 4 conflicting approaches x 6
//!  386..445   traffic ahead along the route (TA_*): lanes [left, own, right] x bins [0-50, 50-100, 100-200, 200-350,
//!             350-500 m] x [density, mean speed, slowest speed, coverage]
//!  446..1885  bird's-eye grid (GRID_*): 6 channels x 16 rows x 15 columns, channel-major; row 0 = 40..30 m behind,
//!             row 15 = 110..120 m ahead (10 m), column 0 = 37.5..32.5 m to the right, column 7 = my lane (2.5 m either
//!             side of my centre: a car straight ahead is never on a column boundary), column 14 = 32.5..37.5 m left
//!             channels: count (min(n / 3, 1)), mean relative forward / lateral velocity (/ 20 m/s, clamped), mean
//!             cos / sin of the heading difference, share of the cell's cars that are stopped (< 0.5 m/s) or crashed
//! ```
//! A car enters the grid when its centre is in the rectangle, in the field of view (within 100 degrees of my heading,
//! or within 30 m: the mirrors), and on my road surface ([`V4Tables::same_surface`]: same edge; or an edge in my
//! edge's road-graph neighbourhood whose graph distance fits the straight-line distance; or, as a fallback, within
//! 3 m of my road's height at its distance ahead). No occlusion.
//!
//! # Call protocol
//! As V3Encoder (act -> `record_actions` -> `Sim::step` -> encode the driving slots). The traffic-ahead aggregates
//! (per lane, 25 m buckets) are built once per sim step from the state after it, when the first car is encoded.
use crate::obs::{movement_ahead, OBS3};
use crate::obs_v2::{Near, TeacherObs};
use crate::obs_v3::V3Encoder;
use crate::sim::{f, Sim};
use crate::vehicle::{STATE_CRASHED, STATE_DRIVING};
use crate::world::World;
use std::sync::Arc;

// ---------------------------------------------------------------- layout
pub const JN_OFF: usize = OBS3;
pub const JN_HEAD: usize = 4;
pub const JN_APPROACHES: usize = 4;
pub const JN_D: usize = 6;
pub const JN_W: usize = JN_HEAD + JN_APPROACHES * JN_D; // 28
pub const TA_OFF: usize = JN_OFF + JN_W; // 386
pub const TA_LANES: usize = 3;
pub const TA_BINS: usize = 5;
pub const TA_D: usize = 4;
pub const TA_W: usize = TA_LANES * TA_BINS * TA_D; // 60
pub const GRID_OFF: usize = TA_OFF + TA_W; // 446
pub const GRID_C: usize = 6;
pub const GRID_H: usize = 16;
pub const GRID_W: usize = 15;
pub const GRID_CELLS: usize = GRID_H * GRID_W;
pub const GRID_N: usize = GRID_C * GRID_CELLS; // 1440
/// Width of a v4 row.
pub const OBS4: usize = GRID_OFF + GRID_N; // 1886

// ---------------------------------------------------------------- parameters (the GPU kernels use the same numbers)
pub const GRID_BACK: f64 = 40.0;
pub const GRID_AHEAD: f64 = 120.0;
pub const GRID_SIDE: f64 = 37.5;
pub const CELL_FWD: f64 = 10.0;
pub const CELL_LAT: f64 = 5.0;
/// cos(100 degrees): the forward cone's edge
pub const FOV_COS: f64 = -0.173_648_18;
/// mirrors: everything within this distance is seen, also behind
pub const MIRROR_R: f64 = 30.0;
/// hash scan: a circle around (me + SCAN_FWD ahead) that covers the grid rectangle, plus a margin (the hash is the
/// pre-step one; a car moves < 2 m in a step)
pub const SCAN_FWD: f64 = 40.0;
pub const SCAN_R: f64 = 94.5;
pub const COUNT_NORM: f64 = 3.0;
pub const VEL_NORM: f64 = 20.0;
pub const HALT_SPEED: f64 = 0.5;
/// road-graph neighbourhood radius (m of road)
pub const NB_RADIUS: f64 = 150.0;
/// a car on a neighbourhood edge counts when graph distance <= NB_SLOPE x straight-line distance + NB_SLACK
pub const NB_SLOPE: f64 = 1.5;
pub const NB_SLACK: f64 = 10.0;
/// fallback height band around my road's height at the other car's distance ahead
pub const DY_FALLBACK: f64 = 3.0;
/// junction summary
pub const JN_SIGHT: f64 = 150.0;
pub const JN_RANGE: f64 = 60.0;
pub const JN_COUNT_NORM: f64 = 10.0;
pub const JN_TTC_NORM: f64 = 10.0;
pub const JN_MAX_APPROACHES: usize = 16;
/// traffic ahead
pub const TB_LEN: f32 = 25.0;
pub const TA_EDGES: [f32; TA_BINS + 1] = [0.0, 50.0, 100.0, 200.0, 350.0, 500.0];
pub const TA_JAM: f32 = 150.0;
pub const TA_VNORM: f32 = 30.0;
pub const TA_MAX_HOPS: usize = 64;

// ---------------------------------------------------------------- per-world tables
/// Per-world tables of the v4 observation, shared by the CPU encoder and (uploaded as is) the GPU kernels.
pub struct V4Tables {
    /// road-graph neighbourhood per edge: `nb_words[nb_start[e]..nb_start[e + 1]]`, each `f | d << 20` (edge f whose
    /// nearer end is d m of road (rounded, <= 4095) from either end of e, d <= NB_RADIUS), ascending f
    pub nb_start: Vec<u32>,
    pub nb_words: Vec<u32>,
    /// traffic buckets: edge e has `tb_per_lane[e]` buckets of TB_LEN m per lane, lane l's first at `tb_start[e] + l *
    /// tb_per_lane[e]`
    pub tb_start: Vec<u32>,
    pub tb_per_lane: Vec<u32>,
    pub tb_n: usize,
}

impl V4Tables {
    /// Build from the road graph: node count, then per edge (from node, to node, length m, lanes).
    pub fn build(n_nodes: usize, n_edges: usize, edge: impl Fn(usize) -> (usize, usize, f64, usize) + Sync) -> V4Tables {
        use rayon::prelude::*;
        // undirected adjacency (node -> (other node, length, edge))
        let mut deg = vec![0u32; n_nodes + 1];
        for e in 0..n_edges { let (a, b, _, _) = edge(e); deg[a + 1] += 1; deg[b + 1] += 1; }
        for k in 0..n_nodes { deg[k + 1] += deg[k]; }
        let mut fill = deg.clone();
        let mut adj = vec![(0u32, 0f64, 0u32); deg[n_nodes] as usize];
        for e in 0..n_edges {
            let (a, b, l, _) = edge(e);
            adj[fill[a] as usize] = (b as u32, l, e as u32); fill[a] += 1;
            adj[fill[b] as usize] = (a as u32, l, e as u32); fill[b] += 1;
        }
        let lists: Vec<Vec<u32>> = (0..n_edges).into_par_iter().map_init(
            || (vec![f64::INFINITY; n_nodes], Vec::<u32>::new(), Vec::<(u32, u32)>::new()),
            |(dist, seen, out), e| {
                let (a, b, _, _) = edge(e);
                // Dijkstra from both ends of e (small radius: a binary heap on (distance, node))
                let mut heap = std::collections::BinaryHeap::new();
                for n in [a, b] { if dist[n] > 0.0 { if dist[n].is_infinite() { seen.push(n as u32); } dist[n] = 0.0; heap.push(std::cmp::Reverse((Ord64(0.0), n as u32))); } }
                out.clear();
                while let Some(std::cmp::Reverse((Ord64(d), u))) = heap.pop() {
                    if d > dist[u as usize] { continue; }
                    for k in deg[u as usize]..deg[u as usize + 1] {
                        let (v, l, f) = adj[k as usize];
                        out.push((f, ((d + 0.5) as u32).min(4095)));
                        let nd = d + l;
                        if nd <= NB_RADIUS && nd < dist[v as usize] {
                            if dist[v as usize].is_infinite() { seen.push(v); }
                            dist[v as usize] = nd; heap.push(std::cmp::Reverse((Ord64(nd), v)));
                        }
                    }
                }
                for &n in seen.iter() { dist[n as usize] = f64::INFINITY; }
                seen.clear();
                out.sort_unstable();
                let mut w: Vec<u32> = Vec::with_capacity(out.len());
                let mut last = u32::MAX;
                for &(f, d) in out.iter() { if f != last { w.push(f | d << 20); last = f; } }
                w
            }).collect();
        let mut nb_start = Vec::with_capacity(n_edges + 1); let mut nb_words = Vec::new();
        for l in &lists { nb_start.push(nb_words.len() as u32); nb_words.extend_from_slice(l); }
        nb_start.push(nb_words.len() as u32);
        let mut tb_start = vec![0u32; n_edges]; let mut tb_per_lane = vec![0u32; n_edges]; let mut acc = 0usize;
        for e in 0..n_edges {
            let (_, _, l, lanes) = edge(e);
            let nb = ((l / TB_LEN as f64).ceil() as usize).max(1);
            tb_start[e] = acc as u32; tb_per_lane[e] = nb as u32; acc += nb * lanes.max(1);
        }
        V4Tables { nb_start, nb_words, tb_start, tb_per_lane, tb_n: acc }
    }
    pub fn for_sim_world(g: &World) -> V4Tables {
        V4Tables::build(g.node_count, g.edge_count, |e| (g.e_from[e] as usize, g.e_to[e] as usize, g.e_length[e], g.e_lanes[e].max(1) as usize))
    }
    /// Graph distance (m, rounded) of edge f from edge e, if f is in e's neighbourhood.
    #[inline]
    pub fn graph_dist(&self, e: usize, f: usize) -> Option<u32> {
        let w = &self.nb_words[self.nb_start[e] as usize..self.nb_start[e + 1] as usize];
        let (mut lo, mut hi) = (0usize, w.len());
        while lo < hi { let mid = (lo + hi) / 2; if (w[mid] & 0xFFFFF) < f as u32 { lo = mid + 1; } else { hi = mid; } }
        if lo < w.len() && (w[lo] & 0xFFFFF) == f as u32 { Some(w[lo] >> 20) } else { None }
    }
    /// Is a body on edge `fj` at straight-line distance `d` (m), height `yj`, `fwd` m ahead of me on my road surface?
    /// I am on edge `e` at `s`. Same edge: yes (any grade). Neighbourhood edge with graph distance <= 1.5 d + 10: yes
    /// (a ramp merging in, a cross street at my junction, the next edge over a crest). Otherwise (an edge not reached,
    /// or graph distance too long for how near it is: an overpass whose ramps are 150 m of road away) the fallback:
    /// within 3 m of my edge's height at s + fwd.
    #[inline]
    pub fn same_surface(&self, g: &World, e: usize, s: f64, fj: usize, d: f64, yj: f64, fwd: f64) -> bool {
        if fj == e { return true; }
        if let Some(gd) = self.graph_dist(e, fj) { if gd as f64 <= NB_SLOPE * d + NB_SLACK { return true; } }
        let len = g.e_length[e];
        let sr = (s + fwd).max(0.0).min(len);
        (yj - road_y(g, e, sr)).abs() < DY_FALLBACK
    }
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct Ord64(f64);
impl Eq for Ord64 {}
impl Ord for Ord64 { fn cmp(&self, o: &Self) -> std::cmp::Ordering { self.partial_cmp(o).unwrap_or(std::cmp::Ordering::Equal) } }

/// Height of edge e's centre line at s (the GPU's edgePoint: the polyline heights, linear per segment).
pub fn road_y(g: &World, e: usize, s: f64) -> f64 {
    let v0 = g.v_start[e] as usize; let n = g.v_start[e + 1] as usize - v0;
    if n < 2 { return g.ys.get(v0).copied().unwrap_or(g.e_y[e]); }
    let cum = &g.cum[v0..v0 + n]; let ys = &g.ys[v0..v0 + n];
    let mut i = 0usize; while i < n - 2 && cum[i + 1] < s { i += 1; }
    let sl = cum[i + 1] - cum[i];
    let t = if sl > 0.0 { ((s - cum[i]) / sl).max(0.0).min(1.0) } else { 0.0 };
    ys[i] + (ys[i + 1] - ys[i]) * t
}

/// The world's v4 tables (built on first use, kept with the world).
pub fn tables(g: &World) -> Arc<V4Tables> { g.v4_tables.get_or_init(|| Arc::new(V4Tables::for_sim_world(g))).clone() }

// ---------------------------------------------------------------- traffic-ahead aggregates
/// Per (edge, lane, 25 m bucket): cars (driving or crashed, by centre lane and s), speed sum and slowest speed in
/// cm/s (crashed = 0). Integers: the GPU builds the same with atomics (kernels/traffic4.wgsl), order-free.
#[derive(Default)]
pub struct TrafficAgg { pub cnt: Vec<u32>, pub sum: Vec<u32>, pub min: Vec<u32>, pub step: i64 }

/// Speed in cm/s as the GPU rounds it (f32).
#[inline]
pub fn speed_cm(v: f32) -> u32 { (v.max(0.0) * 100.0 + 0.5) as u32 }
/// Bucket of position s on an edge with nb buckets per lane.
#[inline]
pub fn bucket_of(s: f32, nb: u32) -> u32 { ((s.max(0.0) / TB_LEN) as u32).min(nb - 1) }

impl TrafficAgg {
    pub fn build(&mut self, sim: &Sim, tab: &V4Tables) {
        let n = tab.tb_n;
        self.cnt.clear(); self.cnt.resize(n, 0); self.sum.clear(); self.sum.resize(n, 0); self.min.clear(); self.min.resize(n, u32::MAX);
        let (vs, g) = (&sim.vs, sim.gw());
        for j in 0..vs.high {
            let st = vs.state[j]; if st != STATE_DRIVING && st != STATE_CRASHED { continue; }
            let e = vs.edge[j] as usize; let nl = g.e_lanes[e].max(1);
            let l = (vs.lane[j] as i32).max(0).min(nl - 1) as u32;
            let nb = tab.tb_per_lane[e];
            let k = (tab.tb_start[e] + l * nb + bucket_of(vs.s[j], nb)) as usize;
            let v = if st == STATE_DRIVING { speed_cm(vs.speed[j]) } else { 0 };
            self.cnt[k] += 1; self.sum[k] += v; self.min[k] = self.min[k].min(v);
        }
        self.step = sim.step_count;
    }
    /// build unless already built for the sim's current step
    pub fn ensure(&mut self, sim: &Sim, tab: &V4Tables) { if self.step != sim.step_count || self.cnt.len() != tab.tb_n { self.build(sim, tab); } }
}

// ---------------------------------------------------------------- the v4 block
/// Inputs 358..1885 of slot i into row (an OBS4 row whose first 358 are already written).
pub fn v4_tail(sim: &Sim, tab: &V4Tables, agg: &TrafficAgg, i: usize, row: &mut [f32]) {
    let row = &mut row[..OBS4];
    row[OBS3..].fill(0.0);
    junction_block(sim, i, row);
    traffic_block(sim, tab, agg, i, row);
    grid_block(sim, tab, i, row);
}

#[inline]
fn wrap(a: f64) -> f64 { a.sin().atan2(a.cos()) }

/// Junction summary (JN_OFF..): [valid, distance to my movement's start / 150, approaches / 4, I am in the box], then per
/// conflicting approach (in-edge of a movement conflicting with mine, other than my own in-edge; up to 4, ordered by
/// the approach's end heading relative to mine, ascending from -pi, ties by edge id): [valid, cos, sin of
/// that relative heading, cars on it within 60 m of its end (incl. its box) / 10, nearest conflicting car's time to
/// the conflict point / 10 s (1 = none), a car on a conflicting connector short of the conflict point].
pub fn junction_block(sim: &Sim, i: usize, row: &mut [f32]) {
    let o = JN_OFF;
    row[o + 1] = 1.0;
    for k in 0..JN_APPROACHES { row[o + JN_HEAD + k * JN_D + 4] = 1.0; }
    let (vs, g) = (&sim.vs, sim.gw());
    let Some(jj) = g.j.as_ref() else { return };
    let m = movement_ahead(sim, i, JN_SIGHT); if m < 0 { return; }
    let m = m as usize;
    let e_in = jj.info(m, 0) as usize;
    let confs = sim.conflicts_ro(m);
    let hl_i = f(vs.hl[i]); let hw_i = f(vs.hw[i]); let h_i = f(vs.heading[i]);
    let t_me = f(vs.s[i]) - (jj.s_in(m) as f32) as f64;
    row[o + 1] = ((-t_me - hl_i).max(0.0) / JN_SIGHT).min(1.0) as f32;
    row[o + 3] = if vs.conn[i] >= 0 { 1.0 } else { 0.0 };
    let mut ap: Vec<(f64, usize)> = Vec::with_capacity(8);
    for c in confs.iter() {
        let e2 = jj.info(c.other as usize, 0) as usize;
        if e2 == e_in || ap.iter().any(|a| a.1 == e2) || ap.len() >= JN_MAX_APPROACHES { continue; }
        ap.push((wrap(((g.e_head_end[e2] as f32) as f64) - h_i), e2));
    }
    if ap.is_empty() { return; }
    ap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    row[o] = 1.0;
    row[o + 2] = (ap.len().min(JN_APPROACHES) as f32) / JN_APPROACHES as f32;
    for (k, &(a, e2)) in ap.iter().take(JN_APPROACHES).enumerate() {
        let len2 = (g.e_length[e2] as f32) as f64;
        let (mut cnt, mut tmin, mut inbox) = (0usize, f64::INFINITY, false);
        for l in 0..g.e_lanes[e2].max(1) {
            let (lo, hi) = sim.lanes.range(e2 as i32, l);
            for q in lo..hi {
                let j = sim.lanes.order[q] as usize;
                let st = vs.state[j];
                if (st != STATE_DRIVING && st != STATE_CRASHED) || vs.edge[j] as usize != e2 || vs.lane[j] as i32 != l { continue; }
                let sj = f(vs.s[j]);
                if sj < len2 - JN_RANGE { continue; }
                cnt += 1;
                let mj = movement_ahead(sim, j, JN_RANGE);
                if mj < 0 { continue; }
                let hl_j = f(vs.hl[j]);
                let vj = if st == STATE_DRIVING { f(vs.speed[j]) } else { 0.0 };
                for c in confs.iter().filter(|c| c.other as i32 == mj) {
                    let dj = (c.s_other as f32) as f64 - (sj - (jj.s_in(mj as usize) as f32) as f64);
                    if dj < -hl_j - hw_i - 0.5 { continue; }
                    let on_it = dj.abs() < hl_j + hw_i + 0.5;
                    let t = if on_it { 0.0 } else { dj / vj.max(0.1) };
                    if t < tmin { tmin = t; }
                    if vs.conn[j] >= 0 { inbox = true; }
                }
            }
        }
        let b = o + JN_HEAD + k * JN_D;
        row[b] = 1.0; row[b + 1] = a.cos() as f32; row[b + 2] = a.sin() as f32;
        row[b + 3] = (cnt as f64 / JN_COUNT_NORM).min(1.0) as f32;
        row[b + 4] = if tmin.is_finite() { (tmin / JN_TTC_NORM).min(1.0) as f32 } else { 1.0 };
        row[b + 5] = if inbox { 1.0 } else { 0.0 };
    }
}

#[inline]
fn ta_bin(c: f32) -> usize { if c < 50.0 { 0 } else if c < 100.0 { 1 } else if c < 200.0 { 2 } else if c < 350.0 { 3 } else { 4 } }

/// Traffic ahead (TA_OFF..): along my route, for the lane left of mine, mine, the one right of it (lanes counted from
/// the left edge of the road across edges, so a lane added or dropped on the right keeps me in my lane), every 25 m
/// bucket that starts ahead of me and whose centre is < 500 m ahead goes into its distance bin; per (lane, bin):
/// [density / 150 cars/km, mean speed / 30 m/s, slowest / 30 m/s (both 1 when empty), share of the bin with that lane].
/// f32 arithmetic, as the GPU.
pub fn traffic_block(sim: &Sim, tab: &V4Tables, agg: &TrafficAgg, i: usize, row: &mut [f32]) {
    let (vs, g) = (&sim.vs, sim.gw());
    let mut cnt = [[0u32; TA_BINS]; TA_LANES]; let mut sum = [[0u32; TA_BINS]; TA_LANES];
    let mut mn = [[u32::MAX; TA_BINS]; TA_LANES]; let mut cov = [[0f32; TA_BINS]; TA_LANES];
    let e0 = vs.edge[i] as usize; let n0 = g.e_lanes[e0].max(1);
    let from_left = n0 - 1 - (vs.lane[i] as i32).max(0).min(n0 - 1);
    let route = &vs.routes[i]; let rp = vs.route_pos[i];
    let on_route = rp >= 0 && (rp as usize) < route.len() && route[rp as usize] == vs.edge[i];
    let mut acc: f32 = -vs.s[i];
    let mut k = if on_route { rp as usize } else { 0 };
    'hops: for _ in 0..TA_MAX_HOPS {
        let e = if on_route { route[k] as usize } else { e0 };
        let n = g.e_lanes[e].max(1);
        let lk = (n - 1 - from_left).max(0).min(n - 1);
        let nb = tab.tb_per_lane[e]; let len = g.e_length[e] as f32;
        for b in 0..nb {
            let start = acc + TB_LEN * b as f32;
            if start < 0.0 { continue; }
            let blen = TB_LEN.min(len - TB_LEN * b as f32);
            let c = start + 0.5 * blen;
            if c >= TA_EDGES[TA_BINS] { break 'hops; }
            let bin = ta_bin(c);
            for q in 0..TA_LANES {
                let l = lk + 1 - q as i32;
                if l < 0 || l >= n { continue; }
                let x = (tab.tb_start[e] + l as u32 * nb + b) as usize;
                cnt[q][bin] += agg.cnt[x]; sum[q][bin] += agg.sum[x]; mn[q][bin] = mn[q][bin].min(agg.min[x]); cov[q][bin] += blen;
            }
        }
        acc += len;
        if acc >= TA_EDGES[TA_BINS] || !on_route || k + 1 >= route.len() { break; }
        k += 1;
    }
    for q in 0..TA_LANES {
        for b in 0..TA_BINS {
            let at = TA_OFF + (q * TA_BINS + b) * TA_D;
            let (c, s) = (cnt[q][b] as f32, sum[q][b] as f32);
            row[at] = if cov[q][b] > 0.0 { (c / (cov[q][b] / 1000.0) / TA_JAM).min(1.0) } else { 0.0 };
            row[at + 1] = if c > 0.0 { (s / c / 100.0 / TA_VNORM).min(1.0) } else { 1.0 };
            row[at + 2] = if c > 0.0 { (mn[q][b] as f32 / 100.0 / TA_VNORM).min(1.0) } else { 1.0 };
            row[at + 3] = (cov[q][b] / (TA_EDGES[b + 1] - TA_EDGES[b])).min(1.0);
        }
    }
}

/// Bird's-eye grid (GRID_OFF..), see the module docs.
pub fn grid_block(sim: &Sim, tab: &V4Tables, i: usize, row: &mut [f32]) {
    let (vs, g) = (&sim.vs, sim.gw());
    let x = f(vs.x[i]); let z = f(vs.z[i]); let h = f(vs.heading[i]);
    let c = h.cos(); let s = h.sin(); let v = f(vs.speed[i]);
    let e = vs.edge[i] as usize; let si = f(vs.s[i]);
    let mut acc = [0f64; GRID_N];
    sim.hash.for_each_near(&vs.x, &vs.z, x + SCAN_FWD * c, z + SCAN_FWD * s, SCAN_R, |j| {
        if j == i { return true; }
        let st = vs.state[j]; if st != STATE_DRIVING && st != STATE_CRASHED { return true; }
        let dx = f(vs.x[j]) - x; let dz = f(vs.z[j]) - z;
        let fwd = dx * c + dz * s; let left = dx * s - dz * c;
        if fwd < -GRID_BACK || fwd >= GRID_AHEAD || left < -GRID_SIDE || left >= GRID_SIDE { return true; }
        let d = (dx * dx + dz * dz).sqrt();
        if !(d <= MIRROR_R || fwd >= FOV_COS * d) { return true; }
        if !tab.same_surface(g, e, si, vs.edge[j] as usize, d, f(vs.y[j]), fwd) { return true; }
        let r = (((fwd + GRID_BACK) / CELL_FWD) as usize).min(GRID_H - 1);
        let col = (((left + GRID_SIDE) / CELL_LAT) as usize).min(GRID_W - 1);
        let cell = r * GRID_W + col;
        let crashed = st != STATE_DRIVING;
        let vo = if crashed { 0.0 } else { f(vs.speed[j]) };
        let hj = f(vs.heading[j]); let co = hj.cos(); let so = hj.sin();
        let rvx = vo * co - v * c; let rvz = vo * so - v * s;
        let dh = hj - h;
        acc[cell] += 1.0;
        acc[GRID_CELLS + cell] += rvx * c + rvz * s;
        acc[2 * GRID_CELLS + cell] += rvx * s - rvz * c;
        acc[3 * GRID_CELLS + cell] += dh.cos();
        acc[4 * GRID_CELLS + cell] += dh.sin();
        if crashed || f(vs.speed[j]) < HALT_SPEED { acc[5 * GRID_CELLS + cell] += 1.0; }
        true
    });
    let out = &mut row[GRID_OFF..GRID_OFF + GRID_N];
    for cell in 0..GRID_CELLS {
        let n = acc[cell];
        if n == 0.0 { continue; }
        out[cell] = (n / COUNT_NORM).min(1.0) as f32;
        out[GRID_CELLS + cell] = (acc[GRID_CELLS + cell] / n / VEL_NORM).max(-1.0).min(1.0) as f32;
        out[2 * GRID_CELLS + cell] = (acc[2 * GRID_CELLS + cell] / n / VEL_NORM).max(-1.0).min(1.0) as f32;
        out[3 * GRID_CELLS + cell] = (acc[3 * GRID_CELLS + cell] / n) as f32;
        out[4 * GRID_CELLS + cell] = (acc[4 * GRID_CELLS + cell] / n) as f32;
        out[5 * GRID_CELLS + cell] = (acc[5 * GRID_CELLS + cell] / n) as f32;
    }
}

// ---------------------------------------------------------------- encoder
/// v4 encoder: V3Encoder (0..357 and the per-trip state) plus the v4 block.
/// `width`: OBS4, or OBS5 (lane_guide.rs, input version 5: the v4 row + the lane-guidance block).
pub struct V4Encoder { pub v3: V3Encoder, pub tab: Arc<V4Tables>, pub agg: TrafficAgg, pub width: usize }

impl V4Encoder {
    pub fn new(g: &World) -> V4Encoder { V4Encoder { v3: V3Encoder::new(g), tab: tables(g), agg: TrafficAgg { step: -1, ..Default::default() }, width: OBS4 } }
    /// Input version 5 (rows of OBS5 = the v4 row + lane_guide.rs's block).
    pub fn new_v5(g: &World) -> V4Encoder { V4Encoder { width: crate::lane_guide::OBS5, ..V4Encoder::new(g) } }
    pub fn with_names(self, ref_id: Vec<i32>, name_id: Vec<i32>) -> V4Encoder { V4Encoder { v3: self.v3.with_names(ref_id, name_id), ..self } }
    /// Forget every trip (call after env.reset()).
    pub fn reset(&mut self) { self.v3.reset(); self.agg.step = -1; }
    pub fn push_command(&mut self, sim: &Sim, i: usize, cmd: f64) { self.v3.push_command(sim, i, cmd); }
    /// V3Encoder::record_actions: call after the actions are set, before Sim::step.
    pub fn record_actions(&mut self, sim: &Sim) { self.v3.record_actions(sim); }
    /// One driving slot into out[..OBS4].
    pub fn encode(&mut self, sim: &mut Sim, slot: usize, out: &mut [f32]) {
        assert!(out.len() >= self.width);
        self.v3.encode(sim, slot, out);
        self.agg.ensure(sim, &self.tab);
        v4_tail(sim, &self.tab, &self.agg, slot, out);
        if self.width >= crate::lane_guide::OBS5 { crate::lane_guide::lane_guide_block(sim, slot, out); }
    }
    /// One driving slot with the v2 `eyes.near` and the teacher's view.
    pub fn encode_teacher(&mut self, sim: &mut Sim, slot: usize, out: &mut [f32], near: &mut Near, teacher: &mut TeacherObs) {
        assert!(out.len() >= self.width);
        self.v3.encode_teacher(sim, slot, out, near, teacher);
        self.agg.ensure(sim, &self.tab);
        v4_tail(sim, &self.tab, &self.agg, slot, out);
        if self.width >= crate::lane_guide::OBS5 { crate::lane_guide::lane_guide_block(sim, slot, out); }
    }
    /// Driving slots (ascending, distinct) into rows of `width` floats (parallel as V3Encoder::encode_batch).
    pub fn encode_batch(&mut self, sim: &mut Sim, slots: &[usize], out: &mut [f32]) { self.encode_batch_teacher(sim, slots, out, None, None) }
    pub fn encode_batch_teacher(&mut self, sim: &mut Sim, slots: &[usize], out: &mut [f32], near: Option<&mut [Near]>, teacher: Option<&mut [TeacherObs]>) {
        self.agg.ensure(sim, &self.tab);
        let (tab, agg) = (&*self.tab, &self.agg);
        let width = self.width;
        let tail = move |sim: &Sim, i: usize, row: &mut [f32]| { v4_tail(sim, tab, agg, i, row); if width >= crate::lane_guide::OBS5 { crate::lane_guide::lane_guide_block(sim, i, row); } };
        self.v3.v2.encode_rows_x(sim, slots, out, width, near, teacher, Some(&tail));
    }
}
