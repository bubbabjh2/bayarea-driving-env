//! Crash-forensics fixes (DECISIONS.md 53; default on, SimOpts::js() off): side-lane neighbours past the own edge
//! (SimOpts::side_lookahead), ramp cars visible before their gore when they go first (SimOpts::ramp_merge_visible),
//! physics::brake_decel. Worlds: data/scenarios/merge-s1 (a motorway on-ramp with a gore) and grid-s1 (city blocks); cars placed by hand on
//! an empty population, observed with obs::fill_neighbors (the obs v1 / v2 `neighbors` the heuristic teacher's
//! lane-change gap check reads: [own ahead, rel, own behind, rel, left ahead, rel, left behind, rel, right ahead, rel,
//! right behind, rel]).
mod common;
use bayenv_sim::population::Population;
use bayenv_sim::sim::*;
use bayenv_sim::vehicle::*;
use bayenv_sim::world::World;
use std::sync::Arc;

fn scenario(name: &str) -> Option<Arc<World>> {
    let d = bayenv_sim::population_gen::default_data_dir().join("scenarios").join(name);
    if !d.join("roads.meta.json").exists() { bayenv_world::oracle::skip("side_lookahead", &format!("scenario {name} missing")); return None; }
    Some(bayenv_sim::env::Env::load_world_with(&d, false, false).expect("scenario world"))
}
fn sim_with(g: &Arc<World>, opts: SimOpts) -> Sim {
    let opts = SimOpts { dt: 0.05, start_time: 7.0 * 3600.0, fuel: false, ..opts };
    Sim::new(g.clone(), Arc::new(Population::default()), opts, bayenv_sim::harness::router_for(g))
}
fn place(sim: &mut Sim, route: &[i32], s: f64, lane: i32, speed: f64) -> usize {
    let g = sim.g.clone();
    let (time, dt, step) = (sim.time, sim.dt, sim.step_count);
    let i = sim.vs.alloc(&g, AllocArgs { type_idx: 0, traits: DEFAULT_TRAITS, route, commuter: -1, leg: 0, time, learner: false, dt, step, lane });
    sim.vs.s[i] = s as f32; sim.vs.speed[i] = speed as f32;
    let e = route[0] as usize;
    sim.vs.lat[i] = ((lane as f64 + 0.5) * g.lane_w(e, s)) as f32;
    sim.vs.update_lanes(i, &g, e); sim.vs.update_pose(i, &g); sim.vs.save_pose(i);
    if sim.drivers.len() <= i { sim.drivers.resize(i + 1, Driver::None); }
    if sim.actions.len() <= i { sim.actions.resize(i + 1, None); }
    sim.drivers[i] = Driver::External;
    i
}
fn neighbors(sim: &mut Sim, i: usize) -> [f32; 12] {
    sim.lanes.rebuild(&sim.vs);
    let mut out = [0f32; 12];
    let e = sim.vs.edge[i] as usize;
    bayenv_sim::obs::fill_neighbors(sim, i, e, &mut out);
    out
}

/// A motorway on-ramp merge: a node with exactly two in-edges, one a ramp (gore >= 0) and one a mainline with >= 2
/// lanes, and one out-edge both continue onto. (mainline, ramp, out)
fn ramp_merge(g: &World) -> Option<(usize, usize, usize)> {
    for n in 0..g.in_start.len() - 1 {
        let ins: Vec<usize> = (g.in_start[n]..g.in_start[n + 1]).map(|q| g.in_edges[q as usize] as usize).collect();
        let outs: Vec<usize> = (g.out_start[n]..g.out_start[n + 1]).map(|q| g.out_edges[q as usize] as usize).collect();
        if ins.len() != 2 || outs.len() != 1 { continue; }
        let (a, b) = (ins[0], ins[1]);
        let (main, ramp) = if g.e_gore[a] >= 0.0 && g.e_gore[b] < 0.0 { (b, a) } else if g.e_gore[b] >= 0.0 && g.e_gore[a] < 0.0 { (a, b) } else { continue };
        if g.e_lanes[main] >= 2 && g.e_length[main] > 120.0 && g.e_length[ramp] > 60.0 && g.e_gore[ramp] > 30.0 { return Some((main, ramp, outs[0])); }
    }
    None
}

#[test]
fn side_lookahead_sees_ramp_car_merging_into_the_side_lane() {
    let Some(g) = scenario("merge-s1") else { return };
    let Some((main, ramp, out)) = ramp_merge(&g) else { panic!("merge-s1: no ramp merge found") };
    eprintln!("mainline {main} ({} lanes, {:.0} m), ramp {ramp} (gore {:.0} of {:.0} m), out {out}", g.e_lanes[main], g.e_length[main], g.e_gore[ramp], g.e_length[ramp]);
    for (opts, on) in [(SimOpts::default(), true), (SimOpts { side_lookahead: false, ..SimOpts::default() }, false)] {
        let mut sim = sim_with(&g, opts);
        // mainline car in lane 1, 60 m before the node at 29 m/s; ramp car 40 m before the node (before its gore)
        let m = place(&mut sim, &[main as i32, out as i32], g.e_length[main] - 60.0, 1, 29.0);
        let r = place(&mut sim, &[ramp as i32, out as i32], g.e_length[ramp] - 40.0, 0, 22.0);
        let nb = neighbors(&mut sim, m);
        eprintln!("side_lookahead {on}: right ahead {:.1} m (rel {:.1})", nb[8], nb[9]);
        if on {
            // the ramp car enters lane 0's continuation 20 m before me: gap 20 - 2 half lengths
            let want = 60.0 - 40.0 - sim.vs.length[m] as f64;
            assert!((nb[8] as f64 - want).abs() < 0.5, "ramp car gap {} (want {want:.1})", nb[8]);
            assert!((nb[9] as f64 - (22.0 - 29.0)).abs() < 1e-3);
        } else {
            assert!(nb[8].is_infinite(), "js: own edge only, got {}", nb[8]);
        }
        let _ = r;
    }
}

/// Two consecutive route edges (strict hop, same lane count >= 2, first one 40..200 m) on a city grid.
fn two_edges(g: &World) -> Option<(usize, usize)> {
    for e in 0..g.e_lanes.len() {
        if g.e_lanes[e] < 2 || g.e_length[e] < 40.0 || g.e_length[e] > 200.0 { continue; }
        let to = g.e_to[e] as usize;
        for q in g.out_start[to]..g.out_start[to + 1] {
            let en = g.out_edges[q as usize] as usize;
            if en as i32 == g.e_rev[e] || g.e_lanes[en] != g.e_lanes[e] || g.e_length[en] < 40.0 { continue; }
            if (0..g.e_lanes[e]).all(|l| g.map_lane(e, en, l) == l) && g.j.as_ref().map_or(true, |j| (0..g.e_lanes[e]).all(|l| g.e_s_stop[e] >= g.e_length[e] || j.movement(e, l, en as i32) >= 0)) { return Some((e, en)); }
        }
    }
    None
}

#[test]
fn side_lookahead_sees_past_the_edge_end_and_start() {
    let Some(g) = scenario("grid-s1") else { return };
    let Some((e, en)) = two_edges(&g) else { panic!("grid-s1: no two-edge stretch") };
    eprintln!("edges {e} -> {en}: {} lanes, {:.0} m / {:.0} m", g.e_lanes[e], g.e_length[e], g.e_length[en]);
    for (opts, on) in [(SimOpts::default(), true), (SimOpts { side_lookahead: false, ..SimOpts::default() }, false)] {
        let mut sim = sim_with(&g, opts.clone());
        // me: lane 1 of the second edge's predecessor, 15 m before its end; a stopped car in lane 0, 12 m into the
        // next edge; a car in lane 0 of ... behind check: me on the next edge 5 m in, a car in lane 0 of e 10 m before its end
        let me = place(&mut sim, &[e as i32, en as i32], g.e_length[e] - 15.0, 1, 12.0);
        let ahead = place(&mut sim, &[en as i32], 12.0, 0, 0.0);
        let nb = neighbors(&mut sim, me);
        eprintln!("side_lookahead {on}: right ahead {:.1} m (rel {:.1})", nb[8], nb[9]);
        if on {
            // (15 m to the end, plus the in-box length when the node is a junction) + 12 m - two half lengths
            assert!(nb[8] > 15.0 + 12.0 - sim.vs.length[me] as f32 - 0.5 && nb[8] < 60.0, "car past the edge end at {}", nb[8]);
            assert!((nb[9] as f64 + 12.0).abs() < 1e-3);
        } else { assert!(nb[8].is_infinite()); }
        let _ = ahead;
        let mut sim = sim_with(&g, opts);
        let me = place(&mut sim, &[e as i32, en as i32], 0.0, 1, 12.0);
        // drive `me` onto the next edge by hand (route position 1)
        sim.vs.edge[me] = en as i32; sim.vs.route_pos[me] = 1; sim.vs.s[me] = 6.0;
        sim.vs.lat[me] = (1.5 * g.lane_w(en, 6.0)) as f32;
        sim.vs.update_lanes(me, &g, en); sim.vs.update_pose(me, &g); sim.vs.save_pose(me);
        let behind = place(&mut sim, &[e as i32, en as i32], g.e_length[e] - 10.0, 0, 15.0);
        let nb = neighbors(&mut sim, me);
        eprintln!("side_lookahead {on}: right behind {:.1} m (rel {:.1})", nb[10], nb[11]);
        if on { assert!(nb[10] < 20.0 && (nb[11] - 3.0).abs() < 1e-3, "car behind across the start {} / {}", nb[10], nb[11]); }
        else { assert!(nb[10].is_infinite()); }
        let _ = behind;
    }
}

#[test]
fn ramp_merge_visible_before_the_gore() {
    let Some(g) = scenario("merge-s1") else { return };
    let Some((main, ramp, out)) = ramp_merge(&g) else { panic!("merge-s1: no ramp merge found") };
    let gore = g.e_gore[ramp];
    for on in [true, false] {
        let mut sim = sim_with(&g, SimOpts { ramp_merge_visible: on, ..SimOpts::default() });
        // mainline car in lane 0, 80 m before the node; the ramp car 10 m before its gore but closer to the node
        let m = place(&mut sim, &[main as i32, out as i32], g.e_length[main] - 80.0, 0, 29.0);
        let r = place(&mut sim, &[ramp as i32, out as i32], gore - 10.0, 0, 22.0);
        assert!(g.e_length[ramp] - (gore - 10.0) < 80.0, "ramp car must be closer to the node");
        sim.step();
        eprintln!("ramp_merge_visible {on}: mainline leader {} gap {:.1}", sim.vs.leader[m], sim.vs.gap[m]);
        if on { assert_eq!(sim.vs.leader[m], r as i32, "the ramp car goes first: it is the mainline car's leader"); }
        else { assert_ne!(sim.vs.leader[m], r as i32, "the JS hides it until its gore"); }
    }
}

#[test]
fn brake_decel_matches_the_dynamics() {
    use bayenv_sim::physics::{brake_decel, HEAVY_BRAKE_DECEL, VEHICLE_PARAMS};
    for p in VEHICLE_PARAMS.iter() {
        let heavy = p.m > 5000.0;
        assert_eq!(brake_decel(p, true), if heavy { HEAVY_BRAKE_DECEL } else { p.brake_decel });
        assert_eq!(brake_decel(p, false), p.brake_decel);
    }
    assert!(VEHICLE_PARAMS.iter().any(|p| p.m > 5000.0 && p.brake_decel > HEAVY_BRAKE_DECEL + 1.0), "the table keeps the JS 6.5 for trucks / buses");
}
