//! The junction-conflict obstacle in the own-ahead obs slot (GpuOptions::junction_obstacle, DECISIONS.md 45): a CPU
//! closed loop (3,000 commuters, seed 777, 07:00, a lane keeper + IDM-ish pedals on its own obs v2) runs 30 min; every
//! 2 min from 10 min its vehicle store is transplanted into the GPU (`import_snapshot`), both take one step with the same actions, and for
//! every driving car with a junction conflict ahead (CPU input 65 < 1) the own-ahead gap (input 8) is compared. The
//! CPU encoder puts max(0, conflict distance - 2) there when the conflicting body is stopped or reaches the conflict
//! point first; with the flag the GPU must too (no row where the CPU sees the obstacle and the GPU a freer lane), and
//! js_model's setting (the JS GPU, no obstacle) must show such rows. GpuOptions::waits_prev_step: no car in a box may
//! take as its leader a stopped car whose leader (at the step's start) is the car itself (the CPU's slot-order "waits
//! for me" skips it). GpuOptions::box_standstill: no row may have a smaller own-ahead gap than the CPU (mutual
//! standstill pairs in boxes, bodies behind on my edge); without the flag some box rows do. GpuOptions::lane_end_into:
//! every lane-end leader (-2) at the CPU's gap; GpuOptions::sense_list_behind: the own-behind gap (input 10) of every
//! compared row as the CPU's (DECISIONS.md 48); GpuOptions::guide_odometer: inputs 12 / 16 / 20 as the CPU's in all but
//! 0.5 % of the rows (refuel-stop guidance, DECISIONS.md 50), many more without it; without each flag some rows differ. Skips without data / a GPU.
use bayenv_gpu::{defines::ObsMode, sim::{GpuOptions, GpuPopulation, Snapshot}};
use std::{collections::HashMap, path::Path, sync::Arc};

const W: usize = 70;
const N: usize = 3000;

fn policy(o: &[f32]) -> [f32; 3] {
    let v = o[0] * 40.0; let vl = (o[1] * 40.0).max(5.0); let gap = o[8] * 120.0; let rel = o[9] * 20.0;
    let mut a = 0.8 * (0.9 * vl - v);
    let safe = 2.0 + 1.5 * v;
    if gap < safe + 15.0 { a = a.min(0.6 * (gap - safe) + 0.8 * rel); }
    let stopc = o[53] > 0.5 || o[52] > 0.5 || (o[47] > 0.5 && o[61] < 0.5);
    let d = o[56] * 250.0;
    let need = stopc && d < v * v / 3.0 + 8.0;
    if need { a = a.min(-(v * v) / (2.0 * (d - 1.5).max(0.5)) - 0.3); }
    let steer = (-0.6 * o[4] + 0.6 * o[5]).clamp(-1.0, 1.0);
    let (mut g, mut b) = ((a / 3.0).clamp(0.0, 1.0), (-a / 6.5).clamp(0.0, 1.0));
    if v < 0.5 && (need || gap < 4.0) { g = 0.0; b = 0.3; }
    [steer, g, b]
}

fn snapshot(sim: &bayenv_sim::sim::Sim) -> Snapshot {
    let vs = &sim.vs; let h = vs.high;
    let mut arrays: HashMap<String, Vec<f64>> = HashMap::new();
    let mut ring = Vec::new();
    for (name, dt, stride, bytes) in vs.fields() {
        let vals: Vec<f64> = match dt {
            "u8" => bytes.iter().map(|&b| b as f64).collect(), "i8" => bytes.iter().map(|&b| b as i8 as f64).collect(),
            "i32" => bytes.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
            "u32" => bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
            "f32" => bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
            _ => continue,
        };
        if name == "ctrl_ring" { ring = vals.iter().map(|&x| x as f32).collect(); continue; }
        if stride != 1 { continue; }
        arrays.insert(bayenv_sim::vehicle::js_name(name), vals);
    }
    // routes: the slot's route edges, concatenated; the junction connector in `taper` (GPU vConn = taper - 1)
    let mut flat = Vec::new(); let (mut off, mut len) = (vec![0.0; h], vec![0.0; h]);
    for i in 0..h { off[i] = flat.len() as f64; len[i] = vs.routes[i].len() as f64; flat.extend_from_slice(&vs.routes[i]); }
    arrays.insert("routeOff".into(), off); arrays.insert("routeLen".into(), len);
    let taper: Vec<f64> = (0..h).map(|i| if vs.conn[i] >= 0 { vs.conn[i] as f64 + 1.0 } else { 0.0 }).collect();
    arrays.insert("taper".into(), taper);
    Snapshot { version: 4, time: sim.time, step: sim.step_count as u64, dt: sim.dt, high: h, arrays, ctrl_ring: ring, route_flat: flat, work_start: Some(sim.pop.work_start.clone()) }
}

#[test]
fn junction_obstacle_in_own_ahead_slot_matches_cpu() {
    let data = "../../../data".to_string();
    let w = match bayenv_world::World::load(Path::new(&data)) { Ok(w) => Arc::new(w), Err(e) => { bayenv_world::oracle::skip("junction_obstacle", &format!("world: {e}")); return } };
    let start = 7.0 * 3600.0; let dt = 0.05;
    let sw = Arc::new(bayenv_sim::world::World::from_bayenv(&w));
    let pop = Arc::new(bayenv_sim::population_gen::generate_population(&sw, &bayenv_sim::population_gen::PopConfig::env(N, 777.0).js(), None).unwrap().pop);
    let mut opts = bayenv_sim::sim::SimOpts::default(); opts.dt = dt; opts.seed = 777.0; opts.fast_reaction = false; opts.depart_reroute = false;
    // the wreck-flow / junction-flow models (DECISIONS.md 51-56) off on both backends: this test is about junction perception
    // as entry 45 built it (tests/wreck_flow.rs compares junction_priority) (its driver
    // never leaves a closed lane, and the breaker's creep state, CPU creep_until / GPU ctl 33..35, is not transplanted);
    // tests/wreck_flow.rs compares the wreck flow
    opts.deadlock_break = 0.0; opts.wreck_lane_core = false; opts.wreck_side_pass = false; opts.scene_lane_end = false; opts.single_lane_squeeze = false; opts.deadlock_policy = false; opts.gradual_tow = false; opts.skip_stale_departures = false; opts.junction_priority = false; opts.junction_priority_inputs = false; opts.control_past_stop = false;
    let cfg = bayenv_sim::env::EnvConfig { opts, start_time: Some(start), static_obstacles: Vec::new(), scenario_obstacles: Vec::new(), obstacles: None };
    let mut cpu = bayenv_sim::env::Env::new(sw.clone(), pop, cfg, Box::new(|w| bayenv_sim::harness::router_for(&w)));
    let mut enc = bayenv_sim::obs_v2::V2Encoder::new(&sw);
    let mut cobs: Vec<f32> = Vec::new();
    let rows_for = |cpu: &bayenv_sim::env::Env, cobs: &[f32]| -> Vec<f32> { (0..cpu.sim.vs.high).flat_map(|i| if cpu.sim.vs.state[i] == 1 && cobs.len() >= (i + 1) * W { policy(&cobs[i * W..(i + 1) * W]) } else { [0.0, 0.0, 0.3] }).collect() };
    let encode = |cpu: &mut bayenv_sim::env::Env, enc: &mut bayenv_sim::obs_v2::V2Encoder, cobs: &mut Vec<f32>| {
        let n = cpu.sim.vs.high; cobs.clear(); cobs.resize(n * W, 0.0);
        for i in 0..n { if cpu.sim.vs.state[i] == 1 { enc.encode_v2(&mut cpu.sim, i, &mut cobs[i * W..(i + 1) * W]); } }
    };
    let cap = 4096;
    let mut gpus = Vec::new();
    for (on, wp, bs, le, lb) in [(true, true, true, true, true), (false, true, true, true, true), (true, false, true, true, true), (true, true, false, true, true), (true, true, true, false, true), (true, true, true, true, false), (true, true, true, true, true), (true, true, true, true, true)] {
        let mut o = GpuOptions { capacity: cap, start_time: start, seed: 777, obs: ObsMode::V2, refuel_budget_ms: f64::INFINITY, dt, fast_reaction: false, depart_reroute: false, ..Default::default() };
        o.features.accidents = false; o.deadlock_break = 0; o.wreck_lane_core = false; o.wreck_side_pass = false; o.scene_lane_end = false; o.single_lane_squeeze = false; o.deadlock_policy = false; o.gradual_tow = false; o.skip_stale_departures = false; o.junction_priority = false; o.junction_priority_inputs = false; o.control_past_stop = false; o.junction_obstacle = on; o.waits_prev_step = wp; o.box_standstill = bs; o.lane_end_into = le; o.sense_list_behind = lb; if gpus.len() == 6 { o.guide_odometer = false; } if gpus.len() == 7 { o.guide_stop_spawn = false; }
        let mut gpu = match bayenv_gpu::env::create(w.clone(), o) { Ok(s) => s, Err(e) => { eprintln!("junction_obstacle: no GPU ({e}): not run"); return } };
        gpu.set_population(Arc::new(GpuPopulation::generate_with(&w, &bayenv_sim::population_gen::PopConfig { n: N, seed: 777.0, return_trips: true, ..Default::default() }.js()).unwrap()), true);
        gpus.push(gpu);
    }
    let mut res = vec![(0usize, 0usize, 0usize); 8]; let mut extra = [0usize; 8]; let mut follows = [0usize; 8]; let mut box_below = [0usize; 8];
    let mut lane_end = [0usize; 8]; let mut lane_end_mis = [0usize; 8]; let mut behind_mis = [0usize; 8]; let mut guide_rows = [0usize; 8]; let mut guide_mis = [0usize; 8]; let mut man_mis = [0usize; 8]; let mut box_led = 0usize;
    let per = (2.0 * 60.0 / dt) as usize;
    for k in 0..(30.0 * 60.0 / dt) as usize {
        let rows = rows_for(&cpu, &cobs);
        let check = k >= 5 * per && k % per == 0;
        let snap = if check { let mut sn = snapshot(&cpu.sim);
            // guide_stop_spawn: GUIDE_STOP where the CPU v2 guidance has a pending refuel stop
            if let Some(fl) = sn.arrays.get_mut("flags") { for (i, t) in enc.slots.iter().enumerate() {
                let Some(t) = t.as_ref() else { continue }; if i >= fl.len() || cpu.sim.vs.state[i] != 1 || t.key.2 != cpu.sim.vs.spawn_time[i].to_bits() { continue; }
                if t.guide.maneuvers.iter().any(|m| m.stop && !m.done) { fl[i] = (fl[i] as u32 | bayenv_gpu::layout::flag::GUIDE_STOP) as f64; } } }
            Some(sn) } else { None };
        // the CPU's active scenes (scene_lane_end: a closed lane is a lane end; DECISIONS.md 51)
        let scenes: Vec<bayenv_gpu::sim::SceneImport> = if snap.is_some() { cpu.sim.active.iter().map(|&q| &cpu.sim.crashes[q]).filter(|r| r.edge >= 0).map(|r| bayenv_gpu::sim::SceneImport {
            time: r.time, vehicles: r.vehicles.iter().map(|&v| v as u32).collect(), lane_mask: r.lane_mask as u32, edge: r.edge as u32, s: r.s, x: r.x, y: r.y, z: r.z,
            block_end: r.block_end, clear_end: r.clear_end, squeeze_at: r.squeeze_at, squeeze: r.squeeze,
            response: match r.response { bayenv_sim::sim::Response::Active => 0, bayenv_sim::sim::Response::Shoulder => 1, _ => 2 }, is_crash: r.is_crash }).collect() } else { Vec::new() };
        cpu.act_rows(&rows, 0); enc.record_actions(&cpu.sim); cpu.sim.step(); let _ = cpu.take_records();
        for x in cpu.sim.actions.iter_mut() { *x = None; }
        encode(&mut cpu, &mut enc, &mut cobs);
        let Some(snap) = snap else { continue };
        assert!(cpu.sim.vs.high <= cap);
        for (gk, gpu) in gpus.iter_mut().enumerate() {
            gpu.import_snapshot(&snap).unwrap();
            gpu.import_scenes(&scenes);
            let mut ga = vec![0f32; cap * 3]; ga[..rows.len()].copy_from_slice(&rows); for i in rows.len() / 3..cap { ga[3 * i + 2] = 0.3; }
            gpu.set_actions(&ga, 0); gpu.run_steps(1);
            let mut gobs = vec![0f32; cap * W]; gpu.read_obs_into(&mut gobs);
            let st = gpu.read_state(); let vs = &cpu.sim.vs;
            let prev = &snap.arrays["leader"];
            // edges with a car spawned in the step on either backend (the spawn queue is not transplanted)
            let sst = &snap.arrays["state"]; let ssp = &snap.arrays["spawnTime"];
            let fresh = |i: usize, sp: f32| i >= sst.len() || sst[i] == 0.0 || ssp[i] as f32 != sp;
            let mut new_edges = std::collections::HashSet::new();
            for i in 0..cap { if st.u(i, 7) == 1 && fresh(i, st.f(i, 18)) { new_edges.insert(st.u(i, 0) as i32); } }
            for i in 0..vs.high { if vs.state[i] == 1 && fresh(i, vs.spawn_time[i]) { new_edges.insert(vs.edge[i]); } }
            for i in 0..vs.high {
                // waits_prev_step: a GPU leader that is stopped and was (at the step's start) following me
                if vs.state[i] == 1 && st.u(i, 7) == 1 && vs.conn[i] >= 0 {
                    let l = st.u(i, 20) as i32;
                    if gk == 0 && l >= 0 { box_led += 1; }
                    if gobs[i * W + 8] < cobs[i * W + 8] - 5e-3 { box_below[gk] += 1; }
                    if l >= 0 && (l as usize) < prev.len() && prev[l as usize] as i32 == i as i32 && vs.state[l as usize] == 1 && st.f(l as usize, 2) < 0.5 { follows[gk] += 1; }
                }
                if vs.state[i] != 1 || st.u(i, 7) != 1 { continue; }
                if !(st.u(i, 0) as i32 == vs.edge[i] && (st.f(i, 1) - vs.s[i]).abs() < 0.01 && (st.f(i, 2) - vs.speed[i]).abs() < 0.01) { continue; }
                let (c, g) = (&cobs[i * W..(i + 1) * W], &gobs[i * W..(i + 1) * W]);
                // the snapshot boundary, not compared: a GPU leader that is a car spawned in this step (the spawn queue is not
                // transplanted), or one the CPU released in it (a wreck cleared / hauled away at its squeeze: the GPU host has
                // no scene record of the transplanted wreck, so it stays)
                let gl = st.u(i, 20) as i32;
                let released = gl >= 0 && (gl as usize) < cap && (fresh(gl as usize, st.f(gl as usize, 18)) || gl as usize >= vs.high || vs.state[gl as usize] == 0);
                if g[8] < c[8] - 5e-3 && !released { extra[gk] += 1; }
                // lane_end_into: the lane-end obstacle (leader -2) at the CPU's distance
                if vs.leader[i] == -2 { lane_end[gk] += 1; if st.u(i, 20) as i32 != -2 || (st.f(i, 21) - vs.gap[i]).abs() > 0.05 { lane_end_mis[gk] += 1; } }
                // sense_list_behind: own-behind gap (input 10)
                // guide_odometer: maneuver distance (20) and the side lane ends (12 / 16) at the CPU's (odometer) position
                if !new_edges.contains(&vs.edge[i]) { guide_rows[gk] += 1; if [12usize, 16, 20].iter().any(|&k| (c[k] - g[k]).abs() > 1e-3) { guide_mis[gk] += 1; } if (21..33).any(|k| (c[k] - g[k]).abs() > 1e-3) { man_mis[gk] += 1; } }
                if !new_edges.contains(&vs.edge[i]) && (c[10] - g[10]).abs() > 1e-3 { behind_mis[gk] += 1; if gk == 0 && behind_mis[0] <= 12 { eprintln!("  behind: slot {i} edge {} conn {} s {:.2} lane {} lo/hi {}/{} (gpu {:08x}) cpu 10/11 {:.3}/{:.3} gpu {:.3}/{:.3}", vs.edge[i], vs.conn[i], vs.s[i], vs.lane[i], vs.lane_lo[i], vs.lane_hi[i], st.u(i, 14), c[10], c[11], g[10], g[11]); } }
                if c[65] >= 1.0 || (c[65] - g[65]).abs() > 1e-3 || (c[67] - g[67]).abs() > 1e-3 { continue; }
                res[gk].0 += 1;
                let jgap = (c[65] as f64 * 60.0 - 2.0).max(0.0) / 120.0;
                if (c[8] as f64 - jgap).abs() < 2e-3 && c[8] < 1.0 { res[gk].1 += 1; if g[8] > c[8] + 5e-3 { res[gk].2 += 1; } }
            }
        }
    }
    for gk in 0..8 { eprintln!("variant {gk}: lane-end rows {} (GPU leader / gap differs in {}), own-behind (input 10) differs in {} rows, inputs 12 / 16 / 20 differ in {} of {} rows, maneuver type / hint (21..32) in {}", lane_end[gk], lane_end_mis[gk], behind_mis[gk], guide_mis[gk], guide_rows[gk], man_mis[gk]); }
    for (gk, r) in res.iter().enumerate().take(4) { eprintln!("variant {gk} (junction_obstacle {}, waits_prev_step {}, box_standstill {}): {} cars with a junction conflict ahead, {} with it as the CPU's own-ahead obstacle, GPU missed {}; rows with a GPU own-ahead gap below the CPU's: {}; box cars following a stopped car that waits for them: {} (of {box_led} box cars with a car leader); box rows with a GPU own-ahead gap below the CPU's: {}", gk != 1, gk != 2, gk != 3, r.0, r.1, r.2, extra[gk], follows[gk], box_below[gk]); }
    let ((c1, o1, m1), (_, _, m0)) = (res[0], res[1]);
    assert!(follows[0] == 0, "waits_prev_step on: {} box cars follow a stopped car that waits for them", follows[0]);
    // (waits_prev_step off: no such pair at 3,000 commuters; examples/snap_obs.rs shows them at 10,000, e.g. 30 min)
    assert!(extra[0] == 0, "all on: {} rows where the GPU's own-ahead gap is below the CPU's", extra[0]);
    assert!(lane_end[0] >= 20 && lane_end_mis[0] == 0, "all on: lane-end leader rows {}, differing {}", lane_end[0], lane_end_mis[0]);
    assert!(lane_end_mis[4] > 0, "lane_end_into off shows no lane-end difference: the test does not exercise the flag");
    assert!(behind_mis[0] == 0, "all on: own-behind gap differs in {} rows", behind_mis[0]);
    assert!(behind_mis[5] > 0, "sense_list_behind off shows no own-behind difference: the test does not exercise the flag");
    assert!(guide_mis[0] * 200 <= guide_rows[0], "all on: inputs 12 / 16 / 20 differ in {} of {} rows (> 0.5 %)", guide_mis[0], guide_rows[0]);
    assert!(guide_mis[6] > 10 * guide_mis[0].max(1), "guide_odometer off: inputs 12 / 16 / 20 differ in only {} rows", guide_mis[6]);
    assert!(man_mis[0] <= man_mis[7], "guide_stop_spawn: maneuver rows differ more with the flag ({}) than without ({})", man_mis[0], man_mis[7]);
    assert!(box_below[3] > 0, "box_standstill off shows no box row below the CPU's gap: the test does not exercise the flag");
    assert!(c1 >= 20 && o1 >= 5, "too few cases: {c1} conflicts, {o1} obstacles");
    assert!(m1 == 0, "junction_obstacle on: {m1} of {o1} rows where the GPU misses the CPU's junction obstacle");
    assert!(m0 > 0, "junction_obstacle off (the JS GPU) shows no missed obstacle: the test does not exercise the flag");
}
