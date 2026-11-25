//! Input version 5 (DECISIONS.md 64): this is tests/obs_v4_parity.rs at ObsMode::V5 / V4Encoder::new_v5 (rows of
//! OBS5 = the v4 row + the lane-guidance block of bayenv-sim lane_guide.rs, kernels/perceive4.wgsl laneGuideBlock),
//! with every index held to the same bounds and the lane block required to be exercised (coarse and fine reveals).
//! The v4 test's notes follow.
//! CPU input-version-4 rows (bayenv-sim obs_v4.rs V4Encoder) vs the GPU's (GpuOptions::obs = ObsMode::V4: the v3 row
//! plus kernels/traffic4.wgsl + kernels/perceive4.wgsl), per input index, set up as tests/obs_v3_parity.rs: the same
//! commuter population on both backends, every car driven open loop by the same per-commuter command, rows of cars in
//! step on both backends (and with no car out of step within 150 m) compared at steps 5, 45, 200 (1,000 and 10,000 commuters, steer_delay 0.15). The v3 part
//! (0..357) is held to that test's bounds; the v4 block (358..1885) to the same 1e-3 per index in all but 1 % of rows.
//! Run with OBS_V5_TABLE=1 for the per-index table. Skips without the world data or a GPU. DECISIONS.md 52.
use bayenv_gpu::{defines::ObsMode, sim::{GpuOptions, GpuPopulation}};
use bayenv_sim::obs::OBS3;
use bayenv_sim::obs_v4::{GRID_OFF, JN_OFF, TA_OFF};
use bayenv_sim::lane_guide::{LG_OFF, OBS5 as OBS4};
use std::{collections::HashMap, path::Path, sync::Arc};

const START: f64 = 7.5 * 3600.0;
const TOL: f32 = 1e-3;
/// Inputs exempt from the per-index check. None: with obs_after_step the GPU computes 62 / 65..69 (jyield.wgsl) after
/// integrate, with the rest of the row (they showed the state before the step until DECISIONS.md 44); the diagnostic
/// "GPU 65..69 = the CPU's of the state before the step" is printed only.
const GPU_STALE: [usize; 0] = [];
/// Rows of an index allowed over TOL (sim-state differences between the backends, DECISIONS.md 42): 1 %, at least 3
fn allowed(rows: usize) -> usize { (rows / 100).max(3) }
/// state agreement of a car in step (m, m/s)
const SYNC: f32 = 2e-3;

fn command(agent: i32, t: usize) -> [f32; 3] {
    let a = agent as f32;
    [0.12 * (0.7 * a + 0.04 * t as f32).sin(), 0.25 + 0.1 * (0.3 * a).sin().abs(), 0.0]
}

/// obs v2 inputs 65..69 of slot i now (obs_v2.rs encode_core)
fn junction_inputs(sim: &bayenv_sim::sim::Sim, i: usize) -> [f32; 5] {
    let mut jn = bayenv_sim::obs::JunctionObs::default();
    bayenv_sim::obs::junction_obs(sim, i, &mut jn);
    let jd = jn.distance < f64::INFINITY;
    let c = |x: f64| x.max(0.0).min(1.0) as f32;
    [if jd { c(jn.distance / 60.0) } else { 1.0 }, if jd && jn.time_to_conflict < f64::INFINITY { c(jn.time_to_conflict / 10.0) } else { 1.0 },
     if jd && jn.stopped { 1.0 } else { 0.0 }, if jn.in_box { 1.0 } else { 0.0 }, if jn.mouth_distance < f64::INFINITY { c(jn.mouth_distance / 60.0) } else { 1.0 }]
}

#[derive(Default)]
struct Diff { lg_coarse: usize, lg_fine: usize, lg_need: usize, cells: usize, jn: usize, jn_cars: usize, ta: usize, rows: usize, pre_n: usize, pre_ok: usize, clean_rows: usize, max: Vec<f32>, over: Vec<usize>, worst: Vec<(usize, f32, f32)> }

/// per check step: (compared rows, per-index max |gpu - cpu|, per-index rows over TOL)
fn run(w: &Arc<bayenv_world::World>, n: usize, steer_delay: f64, checks: &[usize]) -> Option<Vec<(usize, Diff)>> {
    let data = Path::new("../../../data");
    let cap = (n + 1023) / 1024 * 1024;
    let mut o = GpuOptions { capacity: cap, start_time: START, seed: 42, obs: ObsMode::V5, refuel_budget_ms: f64::INFINITY, skip_stale_departures: false, ..Default::default() };
    o.steer_delay = steer_delay;
    assert!(o.obs_after_step);
    let mut gpu = match bayenv_gpu::env::create(w.clone(), o) { Ok(s) => s, Err(e) => { eprintln!("obs_v5_parity: no GPU ({e}): not run"); return None } };
    gpu.set_population(Arc::new(GpuPopulation::generate(w, n, 42.0, true).unwrap()), true);
    let sw = Arc::new(bayenv_sim::world::World::from_bayenv(w));
    let pop = Arc::new(bayenv_sim::population::Population::generate_like_env(&sw, "real", n, 42.0, Some(data)).unwrap());
    let mut opts = bayenv_sim::sim::SimOpts::default(); opts.skip_stale_departures = false; opts.dt = 0.05; opts.seed = 42.0; opts.steer_delay = steer_delay;   // keep the start backlog: this test needs the sample (DECISIONS.md 56)
    let cfg = bayenv_sim::env::EnvConfig { opts, start_time: Some(START), static_obstacles: Vec::new(), scenario_obstacles: Vec::new(), obstacles: None };
    let mut cpu = bayenv_sim::env::Env::new(sw.clone(), pop, cfg, Box::new(|w| bayenv_sim::harness::router_for(&w)));
    let mut enc = bayenv_sim::obs_v4::V4Encoder::new_v5(&sw);
    let mut cobs: Vec<f32> = Vec::new(); let mut gobs = vec![0f32; cap * OBS4]; let mut acts = vec![0f32; cap * 3];
    let last = *checks.iter().max().unwrap();
    let mut out = Vec::new();
    for t in 0..=last {
        // CPU (bayenv-py CpuBackend obs="v4"): act, record, step, encode every driving car
        let nh = cpu.sim.vs.high;
        let rows: Vec<f32> = (0..nh).flat_map(|i| command(cpu.sim.vs.commuter[i], t)).collect();
        cpu.act_rows(&rows, 0);
        enc.record_actions(&cpu.sim);
        // the junction inputs 65..69 of the state before this step (diagnostic: the GPU's jyield writes them before
        // act / integrate)
        let pre_j: HashMap<usize, [f32; 5]> = if checks.contains(&t) { (0..cpu.sim.vs.high).filter(|&i| cpu.sim.vs.state[i] == 1).map(|i| (i, junction_inputs(&cpu.sim, i))).collect() } else { HashMap::new() };
        cpu.sim.step();
        for a in cpu.sim.actions.iter_mut() { *a = None; }
        let _ = cpu.take_records();
        let slots = bayenv_sim::obs::driving_slots(&cpu.sim);
        cobs.clear(); cobs.resize(slots.len() * OBS4, 0.0);
        enc.encode_batch(&mut cpu.sim, &slots, &mut cobs);
        // GPU: the same command per commuter; free slots get the CPU's default action (a car spawning in the step)
        let st = gpu.read_state();
        for i in 0..cap {
            let a = if st.u(i, 7) == 1 && gpu.slot_trip[i] >= 0 { command(gpu.slot_trip[i] / 2, t) } else { [0.0, 0.0, 0.3] };
            acts[3 * i..3 * i + 3].copy_from_slice(&a);
        }
        gpu.set_actions(&acts, 0); gpu.run_steps(1);
        let _ = gpu.take_records();
        if !checks.contains(&t) { continue; }
        gpu.read_obs_into(&mut gobs);
        let st = gpu.read_state();
        let routes = gpu.read_words("routes");
        let has_j = w.junctions.is_some();
        let live = |i: usize| st.u(i, 7) == 1 || st.u(i, 7) == 2;
        let by_trip: HashMap<i32, usize> = (0..cap).filter(|&i| live(i) && gpu.slot_trip[i] >= 0).map(|i| (gpu.slot_trip[i], i)).collect();
        let mut d = Diff { max: vec![0.0; OBS4], over: vec![0; OBS4], worst: vec![(0, 0.0, 0.0); OBS4], ..Default::default() };
        let vs = &cpu.sim.vs;
        // a car is in step when both backends have it in the same state; the GPU twin of CPU slot i
        let twin = |i: usize| -> Option<usize> {
            let &j = by_trip.get(&(vs.commuter[i] * 2 + vs.leg[i] as i32))?;
            let same = st.u(j, 7) as u8 == vs.state[i] && st.u(j, 0) as i32 == vs.edge[i] && (st.u(j, 14) & 255) as i8 == vs.lane[i]
                && (st.f(j, 1) - vs.s[i]).abs() < SYNC && (st.f(j, 4) - vs.lat[i]).abs() < SYNC && (st.f(j, 2) - vs.speed[i]).abs() < SYNC
                && (st.f(j, 5) - vs.heading_rel[i]).abs() < 1e-4 && st.u(j, 24) as u8 == vs.refuel_state[i]
                && st.u(j, 8) as i32 == vs.route_pos[i] && (if has_j { st.f(j, 30) as i32 - 1 } else { -1 }) == vs.conn[i] && {
                    let (off, len) = (st.par[j * 20] as usize, st.par[j * 20 + 1] as usize);
                    len == vs.routes[i].len() && routes[off..off + len].iter().zip(&vs.routes[i]).all(|(&w, &e)| (w & 0xFFFFF) as i32 == e) };
            if same { Some(j) } else { None }
        };
        // cars out of step (either backend), by position: rows within NEAR m of one are not compared
        const NEAR: f64 = 150.0;
        let mut bad: Vec<(f64, f64)> = Vec::new();
        let mut matched = std::collections::HashSet::new();
        for i in 0..vs.high {
            if vs.state[i] != 1 && vs.state[i] != 2 { continue; }
            match twin(i) { Some(j) => { matched.insert(j); } None => bad.push((vs.x[i] as f64, vs.z[i] as f64)) }
        }
        for j in 0..cap { if live(j) && !matched.contains(&j) { bad.push((st.pose[4 * j] as f64, st.pose[4 * j + 2] as f64)); } }
        let mut grid: HashMap<(i64, i64), Vec<(f64, f64)>> = HashMap::new();
        for &(x, z) in &bad { grid.entry(((x / NEAR).floor() as i64, (z / NEAR).floor() as i64)).or_default().push((x, z)); }
        let clean = |x: f64, z: f64| { let (cx, cz) = ((x / NEAR).floor() as i64, (z / NEAR).floor() as i64);
            !(-1..=1).any(|a| (-1..=1).any(|b| grid.get(&(cx + a, cz + b)).map_or(false, |v| v.iter().any(|p| (p.0 - x).hypot(p.1 - z) < NEAR)))) };
        let (mut out_of_step, mut near_bad, mut pre_n, mut pre_ok) = (0, 0, 0, 0);
        for (r, &i) in slots.iter().enumerate() {
            let Some(j) = twin(i) else { out_of_step += 1; continue };
            if !clean(vs.x[i] as f64, vs.z[i] as f64) { near_bad += 1; continue; }
            d.rows += 1;
            let (c, g) = (&cobs[r * OBS4..(r + 1) * OBS4], &gobs[j * OBS4..(j + 1) * OBS4]);
            if let Ok(ks) = std::env::var("OBS_V5_DEBUG") {
                for k in ks.split(',').map(|x| x.parse::<usize>().unwrap()) {
                    if (c[k] - g[k]).abs() > TOL {
                        let e = vs.edge[i] as usize;
                        let diffs: Vec<String> = (OBS3..OBS4).filter(|&q| (c[q] - g[q]).abs() > TOL).map(|q| format!("{q}: {} / {}", c[q], g[q])).collect();
                        eprintln!("DBG k {k} slot {i}/{j}: edge {} s {} lat {} v {} conn {} rpos {}/{} leader {} {} gpu {} {} | {diffs:?}", vs.edge[i], vs.s[i], vs.lat[i], vs.speed[i], vs.conn[i], vs.route_pos[i], vs.routes[i].len(), vs.leader[i], vs.gap[i], st.u(j, 20) as i32, st.f(j, 21));
                    }
                }
            }
            if let Some(p) = pre_j.get(&i) { pre_n += 1; if (65..70).all(|k| (p[k - 65] - g[k]).abs() <= TOL) { pre_ok += 1; } }
            // the v4 block is exercised: occupied grid cells, junction summaries, traffic seen ahead
            d.cells += (0..bayenv_sim::obs_v4::GRID_CELLS).filter(|&k| c[GRID_OFF + k] > 0.0).count();
            if c[JN_OFF] > 0.0 { d.jn += 1; if (0..4).any(|k| c[JN_OFF + 4 + 6 * k + 3] > 0.0) { d.jn_cars += 1; } }
            if (0..15).any(|k| c[TA_OFF + 4 * k] > 0.0) { d.ta += 1; }
            if c[LG_OFF] > 0.0 { d.lg_coarse += 1; } if c[LG_OFF + 4] > 0.0 { d.lg_fine += 1; if c[LG_OFF + 6] != 0.0 { d.lg_need += 1; } }
            if (0..OBS4).all(|k| GPU_STALE.contains(&k) || (c[k] - g[k]).abs() <= TOL) { d.clean_rows += 1; }
            for k in 0..OBS4 {
                let e = (c[k] - g[k]).abs();
                if !(e <= TOL) { d.over[k] += 1; }
                if e > d.max[k] || (e.is_nan() && !d.max[k].is_nan()) { d.max[k] = e; d.worst[k] = (i, c[k], g[k]); }
            }
        }
        let unsynced = format!("out of step {out_of_step}, within {NEAR} m of a car out of step {near_bad}; GPU 65..69 = the CPU's of the state before the step: {pre_ok} / {pre_n}");
        eprintln!("v4 n {n} steer_delay {steer_delay} step {t}: cpu driving {}, compared {} (not in step {unsynced})", slots.len(), d.rows);
        d.pre_n = pre_n; d.pre_ok = pre_ok;
        out.push((t, d));
    }
    Some(out)
}

fn report(n: usize, sd: f64, res: &[(usize, Diff)]) -> Vec<String> {
    let table = std::env::var("OBS_V5_TABLE").is_ok();
    let mut bad = Vec::new();
    for (t, d) in res {
        let worst = d.max.iter().cloned().fold(0.0f32, f32::max);
        let over: Vec<usize> = (0..OBS4).filter(|&k| d.over[k] > 0).collect();
        eprintln!("n {n} sd {sd} step {t}: {} rows, max |diff| {worst:.2e}, indices over {TOL}: {:?}", d.rows,
            over.iter().map(|&k| format!("{k}({}/{})", d.over[k], d.rows)).collect::<Vec<_>>());
        if table {
            for k in 0..OBS4 { if d.max[k] > 0.0 { let (i, c, g) = d.worst[k]; eprintln!("   [{k:3}] max {:.3e} over {:4}  (slot {i}: cpu {c} gpu {g})", d.max[k], d.over[k]); } }
        }
        let block = |a: usize, b: usize| (a..b).map(|k| d.max[k]).fold(0.0f32, f32::max);
        eprintln!("   max |diff| by block: 0..69 {:.1e} | 70..101 {:.1e} | bodies {:.1e} | junction {:.1e} | traffic {:.1e} | grid {:.1e}; rows within {TOL} everywhere: {} / {}",
            block(0, 70), block(70, 102), block(102, OBS3), block(JN_OFF, TA_OFF), block(TA_OFF, GRID_OFF), block(GRID_OFF, LG_OFF), d.clean_rows, d.rows);
        eprintln!("   lane guidance: max |diff| {:.1e}; coarse in {} rows, fine in {} ({} with a lane change needed)", block(LG_OFF, OBS4), d.lg_coarse, d.lg_fine, d.lg_need);
        if *t >= 45 && n >= 10000 { assert!(d.lg_coarse >= 50 && d.lg_fine >= 20 && d.lg_need >= 5, "lane guidance hardly exercised"); }
        eprintln!("   v4 block exercised: {:.1} occupied grid cells per row, junction summary in {} rows ({} with cars on a conflicting approach), traffic ahead in {} rows",
            d.cells as f64 / d.rows.max(1) as f64, d.jn, d.jn_cars, d.ta);
        // early in the morning the cars are sparse (the dense check is examples/obs_sweep.rs v4): at 10,000 commuters every block must still occur
        if *t >= 45 && n >= 10000 { assert!(d.cells >= 100 && d.jn * 10 > d.rows && d.jn_cars >= 5 && d.ta >= 50, "v4 block hardly exercised"); }
        let rows_over = |a: usize, b: usize| (a..b).map(|k| d.over[k]).max().unwrap_or(0);
        eprintln!("   most rows over {TOL} at one index: junction {} | traffic {} | grid {}", rows_over(JN_OFF, TA_OFF), rows_over(TA_OFF, GRID_OFF), rows_over(GRID_OFF, OBS4));
        for &k in &over { if !GPU_STALE.contains(&k) && d.over[k] > allowed(d.rows) { bad.push(format!("n {n} sd {sd} step {t} index {k}: {} / {} rows, max {:.3e}", d.over[k], d.rows, d.max[k])); } }
        if d.clean_rows * 100 < d.rows * 97 { bad.push(format!("n {n} sd {sd} step {t}: only {} / {} rows within {TOL}", d.clean_rows, d.rows)); }
    }
    bad
}

#[test]
fn cpu_v5_rows_match_gpu() {
    let w = match bayenv_world::World::load(Path::new("../../../data")) { Ok(w) => Arc::new(w), Err(e) => { bayenv_world::oracle::skip("obs_v5_parity", &format!("world: {e}")); return } };
    let mut bad = Vec::new();
    for n in [1000, 10000] {
        for sd in [0.15] {
            if let Ok(only) = std::env::var("OBS_V5_ONLY") { if only != format!("{n},{sd}") { continue; } }
            let Some(res) = run(&w, n, sd, &[5, 45, 200]) else { return };
            for (t, d) in &res { if *t >= 45 { assert!(d.rows >= if n >= 10000 { 300 } else { 30 }, "too few cars compared: {}", d.rows); } }
            bad.extend(report(n, sd, &res));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
