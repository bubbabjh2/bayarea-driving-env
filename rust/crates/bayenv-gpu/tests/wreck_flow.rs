//! Wreck flow, CPU vs GPU (DECISIONS.md 51: wreck_side_pass, scene_lane_end, deadlock_policy in the leaders /
//! junction kernels; wreck_lane_core / single_lane_squeeze host-side): a CPU closed loop (3,000 commuters, seed 777,
//! 07:00, a lane keeper + IDM-ish pedals on its obs v2; it crashes often, so wrecks stand on 1-, 2- and 4+-lane roads)
//! runs 24 min; every 30 s from 6 min its vehicle store and active scenes are transplanted into the GPU
//! (`import_snapshot`, `import_scenes`) and both take one step with the same actions. For every driving car on an edge
//! with an active, non-squeeze block the leader, gap and lane-end distance / side are compared, by the edge's lane
//! count: with the wreck-flow flags the GPU must agree with the CPU in all but 1 % of the rows (and the rows must
//! include scene lane ends on every lane count >= 2 and cars passing beside wrecks); with them off (js_model's
//! settings) many rows differ. junction_priority (DECISIONS.md 55): the own-ahead input of every car with a junction
//! conflict ahead as the CPU's (all but 1 %). Skips without data / a GPU.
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
fn wreck_flow_leaders_match_cpu() {
    let data = "../../../data".to_string();
    let w = match bayenv_world::World::load(Path::new(&data)) { Ok(w) => Arc::new(w), Err(e) => { bayenv_world::oracle::skip("wreck_flow", &format!("world: {e}")); return } };
    let start = 7.0 * 3600.0; let dt = 0.05;
    let sw = Arc::new(bayenv_sim::world::World::from_bayenv(&w));
    let pop = Arc::new(bayenv_sim::population::Population::generate_like_env(&sw, "real", N, 777.0, Some(Path::new(&data))).unwrap());
    let mut opts = bayenv_sim::sim::SimOpts::default(); opts.dt = dt; opts.seed = 777.0; opts.fast_reaction = false;
    // the 07:00 burst of earlier departures kept (skip_stale_departures off on both): it gives the crashes these tests need
    opts.skip_stale_departures = false;
    assert!(opts.wreck_lane_core && opts.wreck_side_pass && opts.scene_lane_end && opts.single_lane_squeeze && opts.deadlock_policy && opts.junction_priority);
    let cfg = bayenv_sim::env::EnvConfig { opts, start_time: Some(start), static_obstacles: Vec::new(), scenario_obstacles: Vec::new(), obstacles: None };
    let mut cpu = bayenv_sim::env::Env::new(sw.clone(), pop, cfg, Box::new(|w| bayenv_sim::harness::router_for(&w)));
    let mut enc = bayenv_sim::obs_v2::V2Encoder::new(&sw);
    let mut cobs: Vec<f32> = Vec::new();
    let cap = 4096;
    let mut gpus = Vec::new();
    for on in [true, false] {
        let mut o = GpuOptions { capacity: cap, start_time: start, seed: 777, obs: ObsMode::V2, refuel_budget_ms: f64::INFINITY, dt, fast_reaction: false, ..Default::default() };
        assert!(o.wreck_lane_core && o.wreck_side_pass && o.scene_lane_end && o.single_lane_squeeze && o.deadlock_policy && o.deadlock_break == 30);
        o.features.accidents = false; o.skip_stale_departures = false;
        if !on { o.wreck_side_pass = false; o.scene_lane_end = false; o.deadlock_policy = false; o.junction_priority = false; }
        let mut gpu = match bayenv_gpu::env::create(w.clone(), o) { Ok(s) => s, Err(e) => { eprintln!("wreck_flow: no GPU ({e}): not run"); return } };
        gpu.set_population(Arc::new(GpuPopulation::generate(&w, N, 777.0, true).unwrap()), true);
        gpus.push(gpu);
    }
    // per variant, per lane class (1, 2, 3, 4+): [rows, leader / gap differs, lane end differs, CPU scene lane ends, CPU passes beside a wreck]
    let mut tally = [[[0usize; 5]; 4]; 2];
    let mut junc = [(0usize, 0usize); 2];   // (rows with a junction conflict ahead, own-ahead input differs)
    let per = (30.0 / dt) as usize;
    for k in 0..(24.0 * 60.0 / dt) as usize {
        let rows: Vec<f32> = (0..cpu.sim.vs.high).flat_map(|i| if cpu.sim.vs.state[i] == 1 && cobs.len() >= (i + 1) * W { policy(&cobs[i * W..(i + 1) * W]) } else { [0.0, 0.0, 0.3] }).collect();
        let check = k >= 12 * per && k % per == 0;
        let snap = if check { Some(snapshot(&cpu.sim)) } else { None };
        let scenes: Vec<bayenv_gpu::sim::SceneImport> = if check { cpu.sim.active.iter().map(|&q| &cpu.sim.crashes[q]).filter(|r| r.edge >= 0).map(|r| bayenv_gpu::sim::SceneImport {
            time: r.time, vehicles: r.vehicles.iter().map(|&v| v as u32).collect(), lane_mask: r.lane_mask as u32, edge: r.edge as u32, s: r.s, x: r.x, y: r.y, z: r.z,
            block_end: r.block_end, clear_end: r.clear_end, squeeze_at: r.squeeze_at, squeeze: r.squeeze,
            response: match r.response { bayenv_sim::sim::Response::Active => 0, bayenv_sim::sim::Response::Shoulder => 1, _ => 2 }, is_crash: r.is_crash }).collect() } else { Vec::new() };
        cpu.act_rows(&rows, 0); enc.record_actions(&cpu.sim); cpu.sim.step(); let _ = cpu.take_records();
        for x in cpu.sim.actions.iter_mut() { *x = None; }
        let n = cpu.sim.vs.high; cobs.clear(); cobs.resize(n * W, 0.0);
        for i in 0..n { if cpu.sim.vs.state[i] == 1 { enc.encode_v2(&mut cpu.sim, i, &mut cobs[i * W..(i + 1) * W]); } }
        let Some(snap) = snap else { continue };
        assert!(cpu.sim.vs.high <= cap);
        // edges with an active, non-squeeze block (before and after the CPU step)
        let blocked: std::collections::HashSet<i32> = scenes.iter().filter(|r| r.response == 0 && !r.squeeze && r.lane_mask != 0).map(|r| r.edge as i32).collect();
        for (gk, gpu) in gpus.iter_mut().enumerate() {
            gpu.import_snapshot(&snap).unwrap();
            gpu.import_scenes(&scenes);
            let mut ga = vec![0f32; cap * 3]; ga[..rows.len()].copy_from_slice(&rows); for i in rows.len() / 3..cap { ga[3 * i + 2] = 0.3; }
            gpu.set_actions(&ga, 0); gpu.run_steps(1);
            let st = gpu.read_state(); let vs = &cpu.sim.vs;
            let sst = &snap.arrays["state"]; let ssp = &snap.arrays["spawnTime"];
            // junction_priority: the own-ahead input (8) of every car with a junction conflict ahead (input 65 < 1)
            let mut gobs = vec![0f32; cap * W]; gpu.read_obs_into(&mut gobs);
            for i in 0..vs.high {
                if vs.state[i] != 1 || st.u(i, 7) != 1 || i >= sst.len() || sst[i] != 1.0 || ssp[i] as f32 != vs.spawn_time[i] { continue; }
                if !(st.u(i, 0) as i32 == vs.edge[i] && (st.f(i, 1) - vs.s[i]).abs() < 0.01 && (st.f(i, 2) - vs.speed[i]).abs() < 0.01) { continue; }
                let (c, g) = (&cobs[i * W..(i + 1) * W], &gobs[i * W..(i + 1) * W]);
                if c[65] >= 1.0 || (c[65] - g[65]).abs() > 1e-3 { continue; }
                junc[gk].0 += 1; if (c[8] - g[8]).abs() > 5e-3 { junc[gk].1 += 1; }
            }
            for i in 0..vs.high {
                if vs.state[i] != 1 || st.u(i, 7) != 1 || i >= sst.len() || sst[i] != 1.0 || ssp[i] as f32 != vs.spawn_time[i] || vs.conn[i] >= 0 { continue; }
                if !blocked.contains(&vs.edge[i]) { continue; }
                if !(st.u(i, 0) as i32 == vs.edge[i] && (st.f(i, 1) - vs.s[i]).abs() < 0.01 && (st.f(i, 4) - vs.lat[i]).abs() < 0.01) { continue; }
                let lanes = sw.e_lanes[vs.edge[i] as usize].clamp(1, 4) as usize - 1;
                let t = &mut tally[gk][lanes];
                t[0] += 1;
                let (gl, gg) = (st.u(i, 20) as i32, st.f(i, 21));
                let lead_mis = gl != vs.leader[i] || (gg - vs.gap[i]).abs() > 0.05;
                let cle = if vs.lane_end_dist[i] < 1e8 { vs.lane_end_dist[i] } else { 1e9 };
                let end_mis = st.u(i, 32) as i32 != vs.lane_end_side[i] as i32 || (st.f(i, 31).min(1e9) - cle).abs() > 0.05 * cle.max(1.0).min(1.0);
                if lead_mis { t[1] += 1; } if end_mis { t[2] += 1; }
                if gk == 0 && (lead_mis || end_mis) && t[1] + t[2] <= 6 { eprintln!("  lanes {} slot {i} edge {} s {:.1} lane {} cpu leader {} gap {:.2} end {:.1}/{} | gpu leader {gl} gap {gg:.2} end {:.1}/{}", lanes + 1, vs.edge[i], vs.s[i], vs.lane[i], vs.leader[i], vs.gap[i], cle, vs.lane_end_side[i], st.f(i, 31), st.u(i, 32) as i32); }
                if vs.leader[i] == -2 && vs.lane_end_side[i] != 0 && cpu.sim.scene_lane_end(i).is_some() { t[3] += 1; }
                // beside a wreck: a crashed car on my edge within 30 m ahead in one of my lanes' lists that is not my leader
                if (0..vs.high).any(|j| vs.state[j] == 2 && vs.edge[j] == vs.edge[i] && vs.s[j] > vs.s[i] && vs.s[j] - vs.s[i] < 30.0 && vs.lane_lo[j] <= vs.lane_hi[i] && vs.lane_hi[j] >= vs.lane_lo[i] && vs.leader[i] != j as i32 && !bayenv_sim::leaders::wreck_in_path(vs, i, j)) { t[4] += 1; }
            }
        }
    }
    for gk in 0..2 { for l in 0..4 { let t = tally[gk][l]; eprintln!("{} lanes {}{}: {} rows on blocked edges, leader / gap differs {}, lane end differs {}, CPU scene lane ends {}, passing beside a wreck {}", if gk == 0 { "flags on " } else { "flags off" }, l + 1, if l == 3 { "+" } else { "" }, t[0], t[1], t[2], t[3], t[4]); } }
    // (1-lane closures are squeezed past after 2-5 min and have few cars behind them at 3,000 commuters: their leaders are
    // compared when present; the squeeze timing is checked by single_lane_squeeze_on_the_gpu)
    for l in 0..4 {
        let t = tally[0][l];
        if l > 0 { assert!(t[0] >= 20, "{} lanes: only {} rows on blocked edges", l + 1, t[0]); }
        assert!((t[1] + t[2]) as f64 <= 0.01 * t[0] as f64 + 1.0, "{} lanes: {} leader and {} lane-end rows of {} differ", l + 1, t[1], t[2], t[0]);
        if l >= 1 { assert!(t[3] > 0, "{} lanes: no scene lane end", l + 1); }
    }
    eprintln!("junction conflict rows: flags on {} (input 8 differs in {}), flags off {} ({})", junc[0].0, junc[0].1, junc[1].0, junc[1].1);
    assert!(junc[0].0 >= 20 && junc[0].1 as f64 <= 0.01 * junc[0].0 as f64 + 1.0, "junction_priority: input 8 differs in {} of {} rows", junc[0].1, junc[0].0);
    // (mutual standstills are rare at 3,000 commuters: the off variant need not differ here; the 100k runs of entry 56 show the effect)
    let off: usize = tally[1].iter().map(|t| t[1] + t[2]).sum();
    assert!(off > 10, "the flags off differ in only {off} rows: the test does not exercise them");
}

/// GpuOptions::single_lane_squeeze on the GPU host: a GPU closed loop (3,000 commuters, the same driver on the GPU's
/// own obs, 12 min); every crash scene closing all lanes is squeezed past after 2-5 min (full_squeeze_delay, the CPU's
/// function), with the flag off after min(block, squeeze_delay); with wreck_lane_core no scene has an empty mask;
/// gradual_tow: wrecks slide off the lanes at <= 0.5 m/s (flag TOW), never jump onto the shoulder (they do without it).
#[test]
fn single_lane_squeeze_on_the_gpu() {
    let w = match bayenv_world::World::load(Path::new("../../../data")) { Ok(w) => Arc::new(w), Err(e) => { bayenv_world::oracle::skip("wreck_flow", &format!("world: {e}")); return } };
    let (start, dt, cap) = (7.0 * 3600.0, 0.05, 4096);
    for on in [true, false] {
        let mut o = GpuOptions { capacity: cap, start_time: start, seed: 777, obs: ObsMode::V2, refuel_budget_ms: f64::INFINITY, dt, fast_reaction: false, ..Default::default() };
        if !on { o.single_lane_squeeze = false; o.wreck_lane_core = false; o.gradual_tow = false; }
        let stale = o.skip_stale_departures; o.skip_stale_departures = false;   // (the burst's crashes; checked below with the flag)
        let mut gpu = match bayenv_gpu::env::create(w.clone(), o) { Ok(s) => s, Err(e) => { eprintln!("wreck_flow: no GPU ({e}): not run"); return } };
        gpu.set_population(Arc::new(GpuPopulation::generate(&w, N, 777.0, true).unwrap()), true);
        // skip_stale_departures (DECISIONS.md 56): the trips that departed before 07:00 are not released at once
        assert_eq!(gpu.counters.stale_departures, 0);
        if on && stale {
            let mut o2 = GpuOptions { capacity: cap, start_time: start, seed: 777, obs: ObsMode::None, refuel_budget_ms: f64::INFINITY, dt, fast_reaction: false, ..Default::default() };
            o2.features.accidents = false;
            let mut g2 = bayenv_gpu::env::create(w.clone(), o2).unwrap();
            g2.set_population(Arc::new(GpuPopulation::generate(&w, N, 777.0, true).unwrap()), true);
            assert!(g2.counters.stale_departures > 100, "stale departures skipped: {}", g2.counters.stale_departures);
            eprintln!("skip_stale_departures: {} trips that departed before 07:00 skipped", g2.counters.stale_departures);
        }
        let mut gobs = vec![0f32; cap * W];
        // gradual_tow: per crashed slot the last lat; (largest lateral step of a TOW wreck, tows seen, wrecks that jumped > 1 m in a step)
        let mut last: Vec<Option<(f32, f32)>> = vec![None; cap];
        let (mut tow_step, mut towing, mut jumps) = (0f32, std::collections::HashSet::new(), 0usize);
        for _ in 0..(12.0 * 60.0 / dt) as usize {
            let st = gpu.read_state();
            for i in 0..cap {
                if st.u(i, 7) != 2 { last[i] = None; continue; }
                let (lat, sp) = (st.f(i, 4), st.f(i, 18));
                if let Some((l0, sp0)) = last[i] { if sp0 == sp {
                    let d = (lat - l0).abs();
                    if st.u(i, 10) & bayenv_gpu::layout::flag::TOW != 0 { towing.insert((i, sp.to_bits())); tow_step = tow_step.max(d); }
                    if d > 1.0 && st.u(i, 10) & bayenv_gpu::layout::flag::SHOULDER != 0 { jumps += 1; }
                } }
                last[i] = Some((lat, sp));
            }
            let rows: Vec<f32> = (0..cap).flat_map(|i| if st.u(i, 7) == 1 { policy(&gobs[i * W..(i + 1) * W]) } else { [0.0, 0.0, 0.3] }).collect();
            gpu.set_actions(&rows, 0); gpu.run_steps(1); let _ = gpu.take_records();
            gpu.read_obs_into(&mut gobs);
        }
        let (mut full, mut ok, mut empty, mut partial) = (0, 0, 0, 0);
        for r in gpu.crashes.iter().filter(|r| r.is_crash) {
            let lanes = w.graph.lanes[r.edge as usize] as u32;
            let mask = if r.squeeze { u32::MAX } else { r.lane_mask };
            if !r.squeeze && r.lane_mask == 0 { empty += 1; }
            let d = r.squeeze_at - r.time; let block = r.block_end - r.time;
            if r.lanes_blocked >= lanes {
                full += 1;
                let want = if on { bayenv_sim::contacts::full_squeeze_delay(120.0, r.edge as i32, r.time) } else { 900.0 };
                if (d - want.min(block)).abs() < 1e-6 && (!on || (120.0..=300.0).contains(&d.min(300.0))) { ok += 1; }
            } else { partial += 1; }
            let _ = mask;
        }
        eprintln!("flags {}: {full} full closures (squeeze timing as expected in {ok}), {partial} partial, {empty} with an empty mask", if on { "on" } else { "off" });
        assert!(full >= 3 && ok == full, "full closures {full}, as expected {ok}");
        eprintln!("  tows {} (largest lateral step {tow_step:.4} m), wrecks jumping > 1 m onto the shoulder {jumps}", towing.len());
        if on { assert_eq!(empty, 0, "wreck_lane_core: no scene without a lane"); }
        if on { assert!(!towing.is_empty() && tow_step <= 0.5 * dt as f32 + 1e-3 && jumps == 0, "gradual_tow: tows {}, step {tow_step}, jumps {jumps}", towing.len()); }
        else { assert!(towing.is_empty(), "no TOW flag without gradual_tow"); }   // (the JS squeezes after >= 10 min: few in 12 min)
    }
}
