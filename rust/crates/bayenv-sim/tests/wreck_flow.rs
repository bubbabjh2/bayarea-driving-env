//! Traffic flow past wrecks (DECISIONS.md 51; SimOpts wreck_lane_core, wreck_side_pass, scene_lane_end,
//! single_lane_squeeze, default on; SimOpts::js() turns them off). Worlds: tests/common/gen_worlds.mjs "road4" (a 2 km
//! 4-lane one-way motorway) and "road3" (a 3 km 3-lane motorway, then a two-way 1-lane residential road b -> c); cars
//! placed by hand on an empty population and driven by a small lane keeper that changes lanes out of an ending lane
//! (the sim's lane-end distance / side, as obs v2 44 / 45 show it).
mod common;
use bayenv_sim::contacts::wreck_lanes;
use bayenv_sim::population::Population;
use bayenv_sim::sim::*;
use bayenv_sim::vehicle::*;
use bayenv_sim::world::World;
use std::sync::Arc;

fn sim_with(g: &Arc<World>, opts: SimOpts) -> Sim {
    let opts = SimOpts { dt: 0.05, start_time: 7.0 * 3600.0, fuel: false, ..opts };
    Sim::new(g.clone(), Arc::new(Population::default()), opts, bayenv_sim::harness::router_for(g))
}
fn place(sim: &mut Sim, route: &[i32], s: f64, lane: i32, speed: f64) -> usize {
    let g = sim.g.clone();
    let (time, dt, step) = (sim.time, sim.dt, sim.step_count);
    let i = sim.vs.alloc(&g, AllocArgs { type_idx: 0, traits: DEFAULT_TRAITS, route, commuter: -1, leg: 0, time, learner: false, dt, step, lane });
    sim.vs.s[i] = s as f32; sim.vs.speed[i] = speed as f32; sim.vs.set_reaction_time(i, 0.05, dt);
    let e = route[0] as usize;
    sim.vs.update_lanes(i, &g, e); sim.vs.update_pose(i, &g); sim.vs.save_pose(i);
    if sim.drivers.len() <= i { sim.drivers.resize(i + 1, Driver::None); }
    if sim.actions.len() <= i { sim.actions.resize(i + 1, None); }
    sim.drivers[i] = Driver::External;
    sim.vs.flags[i] |= FLAG_BRAIN;
    i
}
/// A wreck (a parked-obstacle scene) at (edge, s, lat).
fn wreck_at(sim: &mut Sim, e: i32, s: f64, lat: f64) -> usize { sim.place_static_obstacles(&[(e, s, None, Some(lat), 0)], true)[0] }

/// Lane keeper + following + a lane change out of an ending lane (lane end < 150 m with a side); 18 m/s cruise.
fn drive(sim: &mut Sim, i: usize) {
    let vs = &sim.vs;
    if vs.state[i] != STATE_DRIVING { return; }
    let e = vs.edge[i] as usize;
    let w = sim.g.lane_w(e, vs.s[i] as f64);
    let mut tgt = vs.lane[i] as i32;
    if (vs.lane_end_dist[i] as f64) < 150.0 && vs.lane_end_side[i] != 0 { tgt += vs.lane_end_side[i] as i32; }
    let err = (tgt as f64 + 0.5) * w - vs.lat[i] as f64;
    let steer = (0.05 * err - 0.8 * vs.heading_rel[i] as f64).clamp(-0.15, 0.15);
    let v = vs.speed[i] as f64;
    let l = vs.leader[i];
    let vl = if l >= 0 && vs.state[l as usize] == STATE_DRIVING { vs.speed[l as usize] as f64 } else { 0.0 };
    let gap = vs.gap[i] as f64;
    let mut a = 0.8 * (18.0 - v);
    let safe = 2.0 + 1.5 * v;
    if gap < safe + 20.0 { a = a.min(0.6 * (gap - safe) + 0.8 * (vl - v)); }
    let (gas, brake) = if v < 0.3 && gap < 3.0 && tgt == vs.lane[i] as i32 { (0.0, 0.3) } else { ((a / 3.0).clamp(0.0, 1.0), (-a / 6.5).clamp(0.0, 1.0)) };
    sim.actions[i] = Some(Action { steer: Some(steer), steer_rate: None, gas, brake });
}

#[test]
fn wreck_lane_mask_width() {
    let g = need!(common::shared_world("road4"));
    let w = g.lane_w(0, 800.0);
    let mut sim = sim_with(&g, SimOpts::default());
    let q = place(&mut sim, &[0], 800.0, 1, 0.0);
    // (lat, heading_rel) -> (JS lanes, core lanes)
    let cases: &[(f64, f64, i64, i64, &str)] = &[
        (1.5 * w, 0.0, 0b0010, 0b0010, "centred in lane 1"),
        (2.0 * w - 0.75, 0.0, 0b0110, 0b0010, "lane 1, 0.15 m over the line into lane 2"),
        (2.0 * w - 0.2, 0.0, 0b0110, 0b0110, "lane 1, 0.7 m into lane 2"),
        (2.0 * w, 0.0, 0b0110, 0b0110, "astride the line 1 / 2"),
        (1.5 * w, std::f64::consts::FRAC_PI_2, 0b0111, 0b0010, "spun across lane 1 (its ends 0.5 m into lanes 0 / 2)"),
        (2.0 * w, std::f64::consts::FRAC_PI_2, 0b0110, 0b0110, "spun on the line 1 / 2"),
        (-1.2, 0.0, 0, 0, "on the shoulder"),
    ];
    for &(lat, hr, js, core, what) in cases {
        sim.vs.lat[q] = lat as f32; sim.vs.heading_rel[q] = hr as f32;
        sim.vs.update_lanes(q, &g, 0);
        let (a, b) = (wreck_lanes(&g, &sim.vs, q, false), wreck_lanes(&g, &sim.vs, q, true));
        eprintln!("{what}: JS {a:04b}, core {b:04b}");
        assert_eq!((a, b), (js, core), "{what}");
    }
    // a scene's mask: the JS blocks lanes 1 and 2 for the slight overlap, the core rule lane 1
    for (opts, want) in [(SimOpts::js(), 0b0110), (SimOpts::default(), 0b0010)] {
        let mut sim = sim_with(&g, opts);
        let k = wreck_at(&mut sim, 0, 800.0, 2.0 * w - 0.75);
        let r = sim.crashes.iter().find(|r| r.scene && r.vehicles.contains(&k)).unwrap();
        assert_eq!(r.lane_mask, want);
    }
}

/// Five cars in the wreck's lane (1) and three in the open lanes 0 / 2 of the 4-lane road; 70 s. (passed the wreck in
/// lane 1's queue, passed in the other lanes, longest standstill of a lane-1 car in s, crash events)
fn partial_block(opts: SimOpts, wreck_lat: Option<f64>) -> (usize, usize, f64, u64) {
    let g = common::shared_world("road4").unwrap();
    let w = g.lane_w(0, 800.0);
    let mut sim = sim_with(&g, opts);
    let x = wreck_at(&mut sim, 0, 800.0, wreck_lat.unwrap_or(1.5 * w));
    let mine: Vec<usize> = (0..5).map(|k| place(&mut sim, &[0], 420.0 + 40.0 * k as f64, 1, 15.0)).collect();
    let other: Vec<usize> = [(600.0, 0), (620.0, 2), (660.0, 2)].iter().map(|&(s, l)| place(&mut sim, &[0], s, l, 15.0)).collect();
    let mut still = vec![0.0f64; mine.len()]; let mut worst: f64 = 0.0;
    for _ in 0..1400 {
        for &i in mine.iter().chain(&other) { drive(&mut sim, i); }
        sim.step();
        for (k, &i) in mine.iter().enumerate() { if sim.vs.state[i] == STATE_DRIVING && sim.vs.speed[i] < 0.3 { still[k] += sim.dt; worst = worst.max(still[k]); } else { still[k] = 0.0; } }
    }
    let past = |i: usize| sim.vs.state[i] != STATE_DRIVING && sim.vs.state[i] != STATE_CRASHED || (sim.vs.edge[i] == 0 && sim.vs.s[i] > sim.vs.s[x] + 10.0);
    let crashed = mine.iter().chain(&other).filter(|&&i| sim.vs.state[i] == STATE_CRASHED).count();
    if std::env::var("WF_DEBUG").is_ok() { for &i in mine.iter().chain(&other) { eprintln!("slot {i} state {} s {:.1} lat {:.2} lane {} hr {:.3}", sim.vs.state[i], sim.vs.s[i], sim.vs.lat[i], sim.vs.lane[i], sim.vs.heading_rel[i]); } for r in &sim.crashes { eprintln!("crash t {:.1} {:?} {:?} {} {}", r.time - 25200.0, r.vehicles, r.delta_v_kmh, r.crash_type, r.maneuver); } }
    assert_eq!(crashed, 0, "no car crashes");
    (mine.iter().filter(|&&i| past(i)).count(), other.iter().filter(|&&i| past(i)).count(), worst, sim.counters.crashes)
}

#[test]
fn zipper_and_open_lanes_flow_past_a_partial_block() {
    need!(common::shared_world("road4"));
    let (js_mine, js_other, js_still, _) = partial_block(SimOpts::js(), None);
    let (on_mine, on_other, on_still, on_crashes) = partial_block(SimOpts::default(), None);
    eprintln!("JS: {js_mine}/5 of the blocked lane past, {js_other}/3 in the open lanes, longest standstill {js_still:.0} s");
    eprintln!("fix: {on_mine}/5 past, {on_other}/3, longest standstill {on_still:.0} s, crash events {on_crashes}");
    assert_eq!(js_other, 3, "the open lanes flow in the JS too");
    assert_eq!(js_mine, 0, "the JS: the blocked lane waits at the wreck");
    assert_eq!((on_mine, on_other), (5, 3), "scene_lane_end: the blocked lane merges out early and passes");
    assert!(on_still < 10.0, "no lane-1 car stands at the wreck ({on_still:.1} s)");
}

#[test]
fn wreck_side_pass_lane_next_to_a_wreck_flows() {
    let g = need!(common::shared_world("road4"));
    let w = g.lane_w(0, 800.0);
    // the wreck in lane 1 reaches 0.15 m into lane 2: lane-2 cars stop in the JS, pass with the fix
    let lat = 2.0 * w - 0.75;
    let run = |opts: SimOpts| {
        let mut sim = sim_with(&g, opts);
        let x = wreck_at(&mut sim, 0, 800.0, lat);
        let cars: Vec<usize> = (0..3).map(|k| place(&mut sim, &[0], 600.0 + 30.0 * k as f64, 2, 15.0)).collect();
        for _ in 0..800 { for &i in &cars { drive(&mut sim, i); } sim.step(); }
        cars.iter().filter(|&&i| sim.vs.state[i] != STATE_DRIVING || sim.vs.s[i] > sim.vs.s[x] + 10.0).count()
    };
    let (js, on) = (run(SimOpts::js()), run(SimOpts::default()));
    eprintln!("lane-2 cars past a wreck 0.15 m into their lane: JS {js}/3, fix {on}/3");
    assert_eq!((js, on), (0, 3));
}

/// A crash on the 1-lane residential road (road3 edge 1): car B at 12 m/s into car A standing; car C waits behind.
/// (squeeze delay of the scene in s, C got past the scene within 420 s)
fn one_lane_crash(opts: SimOpts) -> (f64, bool) {
    let g = common::shared_world("road3").unwrap();
    let mut sim = sim_with(&g, opts);
    let a = place(&mut sim, &[1], 250.0, 0, 0.0);
    let b = place(&mut sim, &[1], 200.0, 0, 12.0);
    let c = place(&mut sim, &[1], 120.0, 0, 0.0);
    let mut sq: Option<f64> = None;
    let mut passed = false;
    for _ in 0..(420.0 / 0.05) as usize {
        if sim.vs.state[a] == STATE_DRIVING { sim.actions[a] = Some(Action { steer: Some(0.0), steer_rate: None, gas: 0.0, brake: 1.0 }); }
        if sim.vs.state[b] == STATE_DRIVING { sim.actions[b] = Some(Action { steer: Some(0.0), steer_rate: None, gas: 0.2, brake: 0.0 }); }
        drive(&mut sim, c);
        sim.step();
        if sq.is_none() { if let Some(r) = sim.crashes.iter().find(|r| r.scene && r.is_crash) { sq = Some(r.squeeze_at - r.time); } }
        if sim.vs.state[c] != STATE_DRIVING || sim.vs.s[c] > 300.0 { passed = true; break; }
    }
    (sq.expect("a crash scene"), passed)
}

#[test]
fn single_lane_squeeze_after_minutes() {
    need!(common::shared_world("road3"));
    let (js, js_pass) = one_lane_crash(SimOpts::js());
    let (on, on_pass) = one_lane_crash(SimOpts::default());
    eprintln!("1-lane closure: squeeze after {js:.0} s (JS), {on:.0} s (single_lane_squeeze); C past within 7 min: {js_pass} / {on_pass}");
    assert!(js > 420.0, "the JS squeezes after min(block, squeeze_delay)");
    assert!((120.0..=300.0).contains(&on), "squeeze after 2-5 min ({on:.0} s)");
    assert!(!js_pass && on_pass);
    assert_eq!(bayenv_sim::contacts::full_squeeze_delay(120.0, 7, 25200.0), bayenv_sim::contacts::full_squeeze_delay(120.0, 7, 25200.0 + 1e-9));
    let d: Vec<f64> = (0..200).map(|k| bayenv_sim::contacts::full_squeeze_delay(120.0, k, 25200.0 + k as f64)).collect();
    assert!(d.iter().all(|x| (120.0..=300.0).contains(x)) && d.iter().cloned().fold(0.0, f64::max) > 280.0 && d.iter().cloned().fold(1e9, f64::min) < 140.0);
}

/// gradual_tow: car B at 12 m/s into car A standing on `route` at s 250 (lane `lane`); returns per step after the
/// squeeze the wrecks' (max lateral move in a step, s since the squeeze when no tow is left: every wreck on the shoulder or hauled away, final lats, hauled)
fn tow_run(opts: SimOpts, world: &str, route: &[i32], lane: i32) -> (f64, f64, Vec<f64>, u64) {
    let g = common::shared_world(world).unwrap();
    let mut sim = sim_with(&g, opts);
    let a = place(&mut sim, route, 250.0, lane, 0.0);
    let b = place(&mut sim, route, 200.0, lane, 12.0);
    let (mut sq_t, mut max_move, mut settled): (Option<f64>, f64, Option<f64>) = (None, 0.0, None);
    let mut prev: Vec<f32> = vec![sim.vs.lat[a], sim.vs.lat[b]];
    for _ in 0..(20.0 * 60.0 / 0.05) as usize {
        if sim.vs.state[a] == STATE_DRIVING { sim.actions[a] = Some(Action { steer: Some(0.0), steer_rate: None, gas: 0.0, brake: 1.0 }); }
        if sim.vs.state[b] == STATE_DRIVING { sim.actions[b] = Some(Action { steer: Some(0.0), steer_rate: None, gas: 0.2, brake: 0.0 }); }
        sim.step();
        let sq = sim.crashes.iter().any(|r| r.scene && r.is_crash && r.squeeze);
        if sq && sq_t.is_none() { sq_t = Some(sim.time); }
        let cur = vec![sim.vs.lat[a], sim.vs.lat[b]];
        if let Some(t0) = sq_t {
            let mut moving = false;
            for (k, &q) in [a, b].iter().enumerate() { if sim.vs.state[q] == STATE_CRASHED { let d = (cur[k] - prev[k]).abs() as f64; max_move = max_move.max(d); if d > 1e-6 { moving = true; } } }
            let _ = moving;
            if sim.tows.is_empty() && settled.is_none() && sim.time - t0 > 0.5 { settled = Some(sim.time - t0); }
            if settled.is_some() { break; }
        }
        prev = cur;
    }
    let lats = [a, b].iter().filter(|&&q| sim.vs.state[q] == STATE_CRASHED).map(|&q| sim.vs.lat[q] as f64).collect();
    (max_move, settled.unwrap_or(f64::NAN), lats, sim.counters.hauled_away)
}

#[test]
fn gradual_tow_slides_wrecks_off() {
    need!(common::shared_world("road4"));
    // a motorway (3 m shoulder): squeezed after 60 s; the JS jumps onto the shoulder, gradual_tow slides at 0.5 m/s
    let quick = |o: SimOpts| SimOpts { squeeze_delay: 60.0, ..o };
    let (js_move, _, js_lats, _) = tow_run(quick(SimOpts::js()), "road4", &[0], 2);
    let (on_move, on_t, on_lats, _) = tow_run(quick(SimOpts::default()), "road4", &[0], 2);
    eprintln!("motorway: JS max lateral jump {js_move:.2} m (final lats {js_lats:?}); gradual_tow max step {on_move:.3} m, done after {on_t:.1} s, final lats {on_lats:?}");
    assert!(js_move > 3.0, "the JS jumps");
    assert!(on_move <= 0.5 * 0.05 + 1e-3, "gradual_tow moves at most 0.5 m/s ({on_move:.4} m in a step)");
    assert!((10.0..=40.0).contains(&on_t), "the tow takes 10-40 s ({on_t:.1} s)");
    assert!(!on_lats.is_empty() && on_lats.iter().all(|&l| l < -0.9), "the wrecks end on the shoulder: {on_lats:?}");
    // a 1-lane residential road (1 m shoulder: no room): pushed to the kerb, hauled away 30 s after the squeeze started
    let (move1, t1, _, hauled1) = tow_run(SimOpts::default(), "road3", &[1], 0);
    let (_, _, _, hauled_js) = tow_run(SimOpts::js(), "road3", &[1], 0);
    eprintln!("1-lane: gradual_tow max step {move1:.3} m, gone after {t1:.1} s, hauled {hauled1} (JS hauled {hauled_js} at once)");
    assert!(move1 <= 0.5 * 0.05 + 1e-3 && hauled1 >= 1 && (29.0..=32.0).contains(&t1), "kerb tow then haul-away after 30 s ({t1:.1} s)");
}
