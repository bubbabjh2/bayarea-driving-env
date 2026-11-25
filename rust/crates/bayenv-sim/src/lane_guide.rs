//! Input version 5: GPS-style lane guidance, a 16-float block after the v4 row (`ObsMode::V5` on the GPU, the same
//! numbers from `kernels/perceive4.wgsl` laneGuideBlock; `tests/obs_v5_parity.rs` compares them). DECISIONS.md 64.
//!
//! The block tells the driver which lanes of its road lead on along its route at the next point where some do not
//! (a turn, an exit, a lane drop), the way a navigation app shows lane arrows. It is information only: the sim never
//! picks, assigns or forces a lane, and before the reveal distances below the block is all zero, so the driver picks
//! its lanes freely.
//!
//! # The decision point
//! From the car's lane position (on a junction connector: the connector's out lane on the next route edge) the route
//! is walked edge by edge (at most [`LG_HOPS`] hops, [`LG_LOOK`] m): every lane of the current edge is followed by
//! lane keeping through each hop (a strict hop: lane - shift; a scaled hop: the scaled lane; a junction: the lane's
//! movement onto the next route edge, which must be a preferred movement unless the in-edge has one lane or is under
//! 80 m long, the sim's missed-turn rule). The first hop where a lane stops leading on is the decision point; the
//! valid set is the current edge's lanes that still lead on. When none does (the right lane is only reachable by a
//! lane change on a later edge), the valid set is the decision in-edge's lanes that lead on, relative to my lane
//! followed there.
//!
//! # Reveal (graded, only near the maneuver)
//! need = signed lane changes to the nearest valid lane (+ = left, lanes count from the right; 0 = my lane is valid).
//! Freeway regime when the decision in-edge's speed limit is >= [`LG_FW_SPEED`]:
//! - coarse ("keep left / keep right", distance) within [`LG_FW_COARSE`] m (freeway) / [`LG_SURF_COARSE`] m;
//! - fine (the lane set) within base + per_lane x |need| m: freeway 500 + 400 / lane, surface 100 + 75 / lane
//!   (capped at the coarse distance).
//!
//! # Layout (LG_W = 16, at LG_OFF = OBS4 = 1886)
//! ```text
//!  0  coarse revealed (1)            1  keep left (need > 0)       2  keep right (need < 0)
//!  3  distance to the decision / 2000 (clamped to [0, 1])
//!  4  fine revealed (1)              5  my lane leads on (fine)
//!  6  need / 4, clamped [-1, 1] (fine)
//!  7  metres per lane change: min(1, d / (max(1, |need|) x 1000)) (fine)
//!  8..14  lanes my lane -3 .. +3 lead on (fine; 11 = my lane; 0 for lanes that do not exist)
//! 15  freeway regime (1) (coarse)
//! ```
use crate::obs_v4::OBS4;
use crate::sim::Sim;

pub const LG_OFF: usize = OBS4;
pub const LG_W: usize = 16;
/// Width of a v5 row.
pub const OBS5: usize = LG_OFF + LG_W; // 1902
pub const LG_HOPS: usize = 48;
pub const LG_LOOK: f32 = 2000.0;
pub const LG_FW_SPEED: f32 = 22.0;
pub const LG_FW_COARSE: f32 = 2000.0;
pub const LG_FW_BASE: f32 = 500.0;
pub const LG_FW_PER_LANE: f32 = 400.0;
pub const LG_SURF_COARSE: f32 = 300.0;
pub const LG_SURF_BASE: f32 = 100.0;
pub const LG_SURF_PER_LANE: f32 = 75.0;
/// the sim's missed-turn rule (vehicle.rs): a non-preferred movement is diverted on multi-lane in-edges this long
pub const LG_MISSED_LEN: f32 = 80.0;
const ML: usize = 16;

/// The decision point found by the walk (None: no lane-restricting hop within reach).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneDecision { pub dist: f32, pub n_ref: usize, pub valid: [bool; ML], pub my_ref: i32, pub freeway: bool }

/// Lane `l` of edge `e` through the hop onto route edge `en`: its lane on `en`, or -1 when it does not lead on.
fn through(sim: &Sim, e: usize, en: usize, l: i32, junction: bool, pref_needed: bool) -> i32 {
    let g = sim.gw();
    if junction {
        let jj = g.j.as_ref().unwrap();
        let m = jj.movement(e, l, en as i32);
        if m < 0 { return -1; }
        if pref_needed && jj.info(m as usize, 6) == 0 { return -1; }
        return jj.info(m as usize, 3) as i32;
    }
    let l2 = g.map_lane(e, en, l);
    if l2 < 0 || l2 >= g.e_lanes[en] { -1 } else { l2 }
}

/// The walk (see the module doc) for slot i.
pub fn lane_decision(sim: &Sim, i: usize) -> Option<LaneDecision> {
    let (vs, g) = (&sim.vs, sim.gw());
    let route = &vs.routes[i];
    let n = route.len();
    if vs.route_pos[i] < 0 || vs.route_pos[i] as usize >= n { return None; }
    let rp = vs.route_pos[i] as usize;
    let (mut e, mut k, mut d, my): (usize, usize, f32, i32);
    if vs.conn[i] >= 0 {
        let jj = g.j.as_ref()?;
        let m = vs.conn[i] as usize;
        let en = jj.info(m, 2) as usize;
        if rp + 1 >= n || route[rp + 1] as usize != en { return None; }
        e = en; k = rp + 1; my = jj.info(m, 3) as i32;
        d = g.e_length[en] as f32 - jj.s_out(m) as f32;
    } else {
        e = vs.edge[i] as usize;
        if route[rp] as usize != e { return None; }
        k = rp; my = vs.lane[i] as i32;
        d = g.e_length[e] as f32 - vs.s[i];
    }
    let n0 = (g.e_lanes[e].max(1) as usize).min(ML);
    if my < 0 || my as usize >= n0 { return None; }
    let mut alive = [false; ML];
    let mut cur = [0i32; ML];
    for l in 0..n0 { alive[l] = true; cur[l] = l as i32; }
    for _ in 0..LG_HOPS {
        if k + 1 >= n || d > LG_LOOK { return None; }
        let en = route[k + 1] as usize;
        let ne = (g.e_lanes[e].max(1) as usize).min(ML);
        let junction = g.j.as_ref().map_or(false, |jj| (0..ne).any(|l| jj.movement(e, l as i32, en as i32) >= 0));
        let pref_needed = junction && ne > 1 && g.e_length[e] as f32 >= LG_MISSED_LEN;
        let mut ok_e = [false; ML];
        let mut out_e = [-1i32; ML];
        for l in 0..ne { out_e[l] = through(sim, e, en, l as i32, junction, pref_needed); ok_e[l] = out_e[l] >= 0; }
        let mut na = [false; ML];
        let (mut before, mut after) = (0, 0);
        for l in 0..n0 {
            if !alive[l] { continue; }
            before += 1;
            let c = cur[l];
            if c >= 0 && (c as usize) < ne && ok_e[c as usize] { na[l] = true; after += 1; }
        }
        if after < before {
            let freeway = g.e_speed[e] as f32 >= LG_FW_SPEED;
            if after > 0 { return Some(LaneDecision { dist: d, n_ref: n0, valid: na, my_ref: my, freeway }); }
            let r = cur[my as usize];
            if !(0..ne as i32).contains(&r) || !ok_e.iter().take(ne).any(|&x| x) { return None; }
            return Some(LaneDecision { dist: d, n_ref: ne, valid: ok_e, my_ref: r, freeway });
        }
        for l in 0..n0 { if na[l] { let c = cur[l] as usize; cur[l] = out_e[c]; } }
        k += 1; e = en;
        d += g.e_length[en] as f32;
    }
    None
}

/// Writes the block (out[LG_OFF..OBS5]) for slot i.
pub fn lane_guide_block(sim: &Sim, i: usize, row: &mut [f32]) {
    let b = &mut row[LG_OFF..OBS5];
    b.fill(0.0);
    let Some(dc) = lane_decision(sim, i) else { return };
    let r = dc.my_ref;
    let mut need = 0i32;
    if !dc.valid[r as usize] {
        for dd in 1..ML as i32 {
            let (l, rr) = (r + dd, r - dd);
            if l < dc.n_ref as i32 && dc.valid[l as usize] { need = dd; break; }
            if rr >= 0 && dc.valid[rr as usize] { need = -dd; break; }
        }
    }
    let an = need.abs() as f32;
    let (coarse, fine) = if dc.freeway { (LG_FW_COARSE, (LG_FW_BASE + LG_FW_PER_LANE * an).min(LG_FW_COARSE)) }
        else { (LG_SURF_COARSE, (LG_SURF_BASE + LG_SURF_PER_LANE * an).min(LG_SURF_COARSE)) };
    let d = dc.dist.max(0.0);
    if d > coarse { return; }
    b[0] = 1.0;
    if need > 0 { b[1] = 1.0; }
    if need < 0 { b[2] = 1.0; }
    b[3] = (d / 2000.0).min(1.0);
    b[15] = if dc.freeway { 1.0 } else { 0.0 };
    if d > fine { return; }
    b[4] = 1.0;
    b[5] = if dc.valid[r as usize] { 1.0 } else { 0.0 };
    b[6] = (need as f32 / 4.0).max(-1.0).min(1.0);
    b[7] = (d / (an.max(1.0) * 1000.0)).min(1.0);
    for rel in -3i32..=3 {
        let l = r + rel;
        if l >= 0 && (l as usize) < dc.n_ref && dc.valid[l as usize] { b[(11 + rel) as usize] = 1.0; }
    }
}
