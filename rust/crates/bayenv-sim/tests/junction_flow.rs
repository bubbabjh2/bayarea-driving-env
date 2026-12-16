//! Junction flow (DECISIONS.md 55 / 56): SimOpts::junction_priority's rule (obs.rs junction_yields_to_me: a stopped
//! conflicting car that waits for me is not my junction obstacle) and SimOpts::skip_stale_departures (a 07:00 start
//! does not release every earlier trip in its first step).
use bayenv_sim::obs::junction_yields_to_me;
use bayenv_sim::vehicle::*;

fn store() -> VehicleStore {
    let mut vs = VehicleStore::new(4);
    for k in 0..3 { vs.state[k] = STATE_DRIVING; vs.hl[k] = 2.25; vs.hw[k] = 0.9; vs.speed[k] = 0.0; }
    vs.high = 3;
    vs
}

#[test]
fn junction_priority_rule() {
    let mut vs = store();
    // (i, j, my front's distance to the point, the point's distance from j's centre, j on the point) -> j waits for me
    // j's front = dj - 2.25
    assert!(junction_yields_to_me(&vs, 0, 1, 1.0, 6.0, false), "I am 1 m from the point, j's front 3.75 m: j waits");
    assert!(!junction_yields_to_me(&vs, 0, 1, 5.0, 6.0, false), "j's front is nearer: j goes first");
    assert!(junction_yields_to_me(&vs, 0, 1, 3.75, 6.0, false) && !junction_yields_to_me(&vs, 1, 0, 3.75, 6.0, false), "a tie: the lower slot goes");
    assert!(!junction_yields_to_me(&vs, 0, 1, 1.0, 1.0, true), "j is on the point and I am not: j goes");
    assert!(junction_yields_to_me(&vs, 0, 1, 0.0, 1.0, true) && !junction_yields_to_me(&vs, 1, 0, 0.0, 1.0, true), "both on the point: the lower slot goes");
    vs.speed[1] = 2.0;
    assert!(!junction_yields_to_me(&vs, 0, 1, 1.0, 6.0, false), "a moving car is always an obstacle");
    vs.speed[1] = 0.0; vs.state[1] = STATE_CRASHED;
    assert!(!junction_yields_to_me(&vs, 0, 1, 1.0, 6.0, false), "a wreck is always an obstacle");
    // exactly one of a stopped pair goes, for any geometry
    vs.state[1] = STATE_DRIVING;
    for a in 0..20 { for b in 0..20 { for on in [false, true] {
        let (da, db) = (a as f64 * 0.4 - 1.0, b as f64 * 0.4 + 1.0);
        // car 0's front at da; car 1's centre db from the point (front db - 2.25); seen from car 1 the roles swap
        let one = junction_yields_to_me(&vs, 0, 1, da, db, on);
        let other = junction_yields_to_me(&vs, 1, 0, db - 2.25, da + 2.25, on && da <= 0.0 || on);
        assert!(!(one && other), "both go: da {da} db {db} on {on}");
    } } }
}

#[test]
fn skip_stale_departures_at_a_0700_start() {
    use bayenv_sim::sim::SimOpts;
    use std::{path::Path, sync::Arc};
    let data = bayenv_sim::population_gen::default_data_dir();
    let w = match bayenv_world::World::load(&data) { Ok(w) => Arc::new(w), Err(e) => { bayenv_world::oracle::skip("junction_flow", &format!("world: {e}")); return } };
    let sw = Arc::new(bayenv_sim::world::World::from_bayenv(&w));
    let pop = Arc::new(bayenv_sim::population::Population::generate_like_env(&sw, "real", 20000, 777.0, Some(Path::new(&data))).unwrap());
    let run = |o: SimOpts| {
        let cfg = bayenv_sim::env::EnvConfig { opts: SimOpts { dt: 0.05, seed: 777.0, ..o }, start_time: Some(7.0 * 3600.0), static_obstacles: Vec::new(), scenario_obstacles: Vec::new(), obstacles: None };
        let mut env = bayenv_sim::env::Env::new(sw.clone(), pop.clone(), cfg, Box::new(|w| bayenv_sim::harness::router_for(&w)));
        env.sim.step();
        (env.sim.counters.stale_departures, env.sim.trip_ptr)
    };
    let (js_skip, js_ptr) = run(SimOpts::js());
    let (skip, ptr) = run(SimOpts::default());
    eprintln!("07:00 start, 20k commuters: the JS releases {js_ptr} trips in the first step; skip_stale_departures skips {skip}, releases {}", ptr as u64 - skip);
    assert_eq!(js_skip, 0);
    assert!(skip > 1000 && (ptr as u64 - skip) < 200, "skipped {skip}, released {}", ptr as u64 - skip);
}

/// Two stopped cars on crossing connectors of a real junction: A's front 1 m before the conflict point, B's front 4 m.
/// Returns (sim, A, B).
fn crossing_pair(opts: bayenv_sim::sim::SimOpts) -> Option<(bayenv_sim::sim::Sim, usize, usize)> {
    use bayenv_sim::sim::*;
    use std::sync::Arc;
    let data = bayenv_sim::population_gen::default_data_dir();
    let w = match bayenv_world::World::load(&data) { Ok(w) => Arc::new(w), Err(e) => { bayenv_world::oracle::skip("junction_flow", &format!("world: {e}")); return None } };
    let g = Arc::new(bayenv_sim::world::World::from_bayenv(&w));
    let mut sim = Sim::new(g.clone(), Arc::new(bayenv_sim::population::Population::default()), SimOpts { dt: 0.05, start_time: 7.0 * 3600.0, fuel: false, ..opts }, bayenv_sim::harness::router_for(&g));
    let j = g.j.as_ref().unwrap();
    let hl = 0.5 * bayenv_sim::physics::VEHICLE_PARAMS[0].l.max(4.5);
    // the first movement with a conflict 10+ m into both connectors
    let (m, c) = (0..j.move_count).find_map(|m| sim.conflicts_ro(m).iter().find(|c| c.s > 10.0 && c.s_other > 10.0 && (c.other as usize) != m).map(|c| (m, *c)))?;
    let mut put = |m: usize, t: f64| -> usize {
        let (e, l, en) = (j.info(m, 0) as i32, j.info(m, 1) as i32, j.info(m, 2) as i32);
        let (time, dt, step) = (sim.time, sim.dt, sim.step_count);
        let i = sim.vs.alloc(&g, AllocArgs { type_idx: 0, traits: DEFAULT_TRAITS, route: &[e, en], commuter: -1, leg: 0, time, learner: false, dt, step, lane: l });
        sim.vs.conn[i] = m as i32; sim.vs.s[i] = (j.s_in(m) + t) as f32; sim.vs.speed[i] = 0.0;
        sim.vs.update_lanes(i, &g, e as usize); sim.vs.update_pose(i, &g); sim.vs.save_pose(i);
        if sim.drivers.len() <= i { sim.drivers.resize(i + 1, Driver::None); }
        if sim.actions.len() <= i { sim.actions.resize(i + 1, None); }
        sim.drivers[i] = Driver::External; sim.vs.flags[i] |= FLAG_BRAIN; sim.vs.stopped_since[i] = (sim.time - 60.0) as f32;
        i
    };
    let a = put(m, c.s - hl - 1.0);
    let b = put(c.other as usize, c.s_other - hl - 4.0);
    sim.index_connectors();
    Some((sim, a, b))
}

#[test]
fn junction_priority_inputs_hide_the_car_that_waits() {
    use bayenv_sim::obs::{junction_obs, JunctionObs};
    use bayenv_sim::sim::SimOpts;
    let view = |o: SimOpts| { let (sim, a, b) = crossing_pair(o)?; let (mut ja, mut jb) = (JunctionObs::default(), JunctionObs::default()); junction_obs(&sim, a, &mut ja); junction_obs(&sim, b, &mut jb); Some((ja, jb, a, b)) };
    let Some((js_a, js_b, a, b)) = view(SimOpts::js()) else { return };
    let (pa, pb, _, _) = view(SimOpts { junction_priority_inputs: false, ..SimOpts::default() }).unwrap();
    let (fa, fb, _, _) = view(SimOpts::default()).unwrap();
    eprintln!("A (1 m from the point) sees B: JS input-65 distance {:.1} / obstacle {:?}; priority {:.1} / {:?}; + inputs {:.1} / {:?}", js_a.distance, js_a.ob_partner, pa.distance, pa.ob_partner, fa.distance, fa.ob_partner);
    assert!(js_a.distance < 5.0 && js_a.ob_partner == b as i32, "the JS: B is A's conflict and obstacle");
    assert!(pa.distance < 5.0 && pa.ob_partner < 0, "junction_priority: B (waiting) is no obstacle, inputs 65..67 still show it");
    assert!(fa.distance > 1e8 && fa.ob_partner < 0, "junction_priority_inputs: inputs 65..67 leave B out too");
    for jb in [js_b, pb, fb] { assert_eq!(jb.ob_partner, a as i32, "B keeps A as its obstacle (A goes first)"); assert!(jb.distance < 1e8); }
}

#[test]
fn control_past_stop_keeps_inside_while_held_in_the_box() {
    use bayenv_sim::sim::{Action, SimOpts};
    let run = |o: SimOpts| -> Option<i32> {
        let (mut sim, a, b) = crossing_pair(o)?;
        // A crossed a signal's stop line 20 s ago (cluster 7) and is held in the box
        sim.vs.ctl_inside[a] = 7; sim.vs.ctl_inside_t[a] = (sim.time - 20.0) as f32;
        for &i in &[a, b] { sim.actions[i] = Some(Action { steer: Some(0.0), steer_rate: None, gas: 0.0, brake: 1.0 }); }
        sim.step();
        Some(sim.vs.ctl_inside[a])
    };
    let Some(js) = run(SimOpts::js()) else { return };
    let on = run(SimOpts::default()).unwrap();
    eprintln!("inside cluster after 20 s held in the box: JS {js}, control_past_stop {on}");
    assert_eq!(js, -1, "the JS forgets the intersection after 15 s");
    assert_eq!(on, 7, "control_past_stop: still inside while held in the box");
}

#[test]
fn deadlock_inputs_hide_the_partner_a_creeping_car_passes() {
    // DECISIONS.md 63: B (4 m from the point) sees A as its junction conflict and obstacle; once the deadlock breaker has B
    // creep on past A (creep_until / creep_ignore, as leaders.rs break_deadlocks sets them), inputs 65..67 and the junction
    // obstacle leave A out (deadlock_inputs), as yieldRequired (input 62) already did; the JS / flag off keep A.
    use bayenv_sim::obs::{junction_obs, JunctionObs};
    use bayenv_sim::sim::SimOpts;
    let view = |o: SimOpts, creep: bool| {
        let (mut sim, a, b) = crossing_pair(o)?;
        if creep { let cap = sim.vs.capacity; sim.creep_until.resize(cap, 0.0); sim.creep_ignore.resize(cap, -1); sim.creep_until[b] = sim.time + 10.0; sim.creep_ignore[b] = a as i32; }
        let mut jb = JunctionObs::default(); junction_obs(&sim, b, &mut jb); Some((jb, a))
    };
    let Some((plain, a)) = view(SimOpts::default(), false) else { return };
    let (off, _) = view(SimOpts { deadlock_inputs: false, ..SimOpts::default() }, true).unwrap();
    let (on, _) = view(SimOpts::default(), true).unwrap();
    eprintln!("B creeping past A: off distance {:.1} / obstacle {}; on {:.1} / {}", off.distance, off.ob_partner, on.distance, on.ob_partner);
    assert!(plain.distance < 1e8 && plain.ob_partner == a as i32, "not creeping: A is B's conflict and obstacle");
    assert!(off.distance < 1e8 && off.ob_partner == a as i32, "flag off: creeping B still sees A");
    assert!(on.distance > 1e8 && on.ob_partner < 0, "deadlock_inputs: creeping B leaves its partner A out");
}
