//! Traffic flow past wrecks (DECISIONS.md 51): a closed loop on one backend with the density driver (examples/
//! density.rs: lane keeper + IDM-ish pedals + stops) extended with lane changes out of an ending / closed lane
//! (obs v2 44 / 45 with the side lane's gaps) and junction yielding (62, 65..69: conflict car, yield at the mouth), the same population (n commuters, seed 777, 07:00, dt 0.05).
//! Prints every 10 sim min: cars on the road, moving (> 0.5 m/s), stopped > 5 min, arrivals, crash scenes; at the
//! end: the scene census (lanes blocked / road lanes by road lane count and wreck count, severity mix, block /
//! squeeze times), through-flow past partial blocks, and the top jam edges (cars stopped > 5 min) with their class
//! (Sim::jam_class: wreck / deadlock / junction / control / lane-end / queue; CPU only).
//!   cargo run --release -p bayenv-gpu --example wreck_flow -- <data> <cpu|gpu> [n=30000] [hours=3]
//! CPU flags from SIM_FLAGS ("squeeze_delay=900,deadlock_break=0,js_flow=1"), GPU flags from SNAP_FLAGS.
use bayenv_gpu::{defines::ObsMode, sim::{GpuOptions, GpuPopulation}};
use std::{collections::HashMap, path::Path, sync::Arc};

const W: usize = 70;

fn policy(o: &[f32]) -> [f32; 3] {
    let v = o[0] * 40.0; let vl = (o[1] * 40.0).max(5.0); let gap = o[8] * 120.0; let rel = o[9] * 20.0;
    let mut a = 0.8 * (0.9 * vl - v);
    let safe = 2.0 + 1.5 * v;
    if gap < safe + 15.0 { a = a.min(0.6 * (gap - safe) + 0.8 * rel); }
    // junctions: a conflicting car arriving soon / standing in my path (65..67), and yield-required (62) at the mouth (69)
    let inbox = o[68] > 0.5;
    let mut jg = 1e9f32;
    if o[65] < 0.999 && (o[66] < 0.4 || o[67] > 0.5) { jg = o[65] * 60.0 - if inbox { 2.0 } else { 3.0 }; }
    if o[62] > 0.5 && !inbox && o[69] < 0.999 { jg = jg.min(o[69] * 60.0 - 1.0); }
    if jg < safe + 15.0 { a = a.min(0.6 * (jg - safe) - 0.8 * v); }
    let stopc = o[53] > 0.5 || o[52] > 0.5 || (o[47] > 0.5 && o[61] < 0.5);
    let d = o[56] * 250.0;
    let need = stopc && d < v * v / 3.0 + 8.0;
    if need { a = a.min(-(v * v) / (2.0 * (d - 1.5).max(0.5)) - 0.3); }
    // lane change out of an ending / closed lane (44 = own lane end / 300, 45 = side: + left), side lane gaps 10..17
    let mut tgt = 0.0;
    let (end, side) = (o[44] * 300.0, o[45]);
    if end < 150.0 && side != 0.0 && o[68] < 0.5 {
        let (ah, bh) = if side > 0.0 { (o[10] * 120.0, o[12] * 120.0) } else { (o[14] * 120.0, o[16] * 120.0) };
        if ah > 4.0 + 0.3 * v && bh > 3.0 + 0.6 * v { tgt = side.signum(); }
    }
    // a lane change steers gently (at most 0.15 of full lock toward the target lane centre)
    let keep = if tgt == 0.0 { -0.6 * o[4] } else { (-0.19 * (o[4] - tgt)).clamp(-0.15, 0.15) };
    let steer = (keep + 0.6 * o[5]).clamp(-1.0, 1.0);
    let (mut g, mut b) = ((a / 3.0).clamp(0.0, 1.0), (-a / 6.5).clamp(0.0, 1.0));
    if v < 0.5 && (need || gap < 4.0 || jg < 2.0) && tgt == 0.0 { g = 0.0; b = 0.3; }
    [steer, g, b]
}

/// Why `policy` holds / brakes (the binding rule): "gap" (own-ahead input 8, incl. the env's junction-obstacle / lane-end
/// injection), "conflict" (its own junction rule on 65..67), "yield" (62 at the mouth), "control" (red / yellow / stop
/// sign at the stop line 56), "free".
fn hold_reason(o: &[f32]) -> &'static str {
    let v = o[0] * 40.0; let gap = o[8] * 120.0; let rel = o[9] * 20.0; let vl = (o[1] * 40.0).max(5.0);
    let safe = 2.0 + 1.5 * v; let inbox = o[68] > 0.5;
    let mut best = (0.8 * (0.9 * vl - v), "free");
    if gap < safe + 15.0 { let a = 0.6 * (gap - safe) + 0.8 * rel; if a < best.0 { best = (a, "gap"); } }
    if o[65] < 0.999 && (o[66] < 0.4 || o[67] > 0.5) { let jg = o[65] * 60.0 - if inbox { 2.0 } else { 3.0 }; if jg < safe + 15.0 { let a = 0.6 * (jg - safe) - 0.8 * v; if a < best.0 { best = (a, "conflict"); } } }
    if o[62] > 0.5 && !inbox && o[69] < 0.999 { let jg = o[69] * 60.0 - 1.0; if jg < safe + 15.0 { let a = 0.6 * (jg - safe) - 0.8 * v; if a < best.0 { best = (a, "yield"); } } }
    let stopc = o[53] > 0.5 || o[52] > 0.5 || (o[47] > 0.5 && o[61] < 0.5); let d = o[56] * 250.0;
    if stopc && d < v * v / 3.0 + 8.0 { let a = -(v * v) / (2.0 * (d - 1.5).max(0.5)) - 0.3; if a < best.0 { best = (a, "control"); } }
    best.1
}

fn set_cpu(o: &mut bayenv_sim::sim::SimOpts, k: &str, v: f64) {
    let b = v != 0.0;
    match k {
        "squeeze_delay" => o.squeeze_delay = v, "deadlock_break" => o.deadlock_break = v, "pass_wrecks" => o.pass_wrecks = b,
        "squeeze_speed" => o.squeeze_speed = v,
        "js_flow" => if b { o.wreck_lane_core = false; o.scene_lane_end = false; o.single_lane_squeeze = false; o.wreck_side_pass = false; o.deadlock_policy = false; o.deadlock_break = 0.0; },
        "wreck_lane_core" => o.wreck_lane_core = b, "scene_lane_end" => o.scene_lane_end = b, "single_lane_squeeze" => o.single_lane_squeeze = b,
        "wreck_side_pass" => o.wreck_side_pass = b, "deadlock_policy" => o.deadlock_policy = b, "full_squeeze_delay" => o.full_squeeze_delay = v,
        _ => panic!("unknown SIM_FLAGS key {k}"),
    }
}

#[derive(Default)]
struct SceneSample { lanes: i32, cars: usize, blocked: u32, span: Vec<i32>, severity: &'static str, cause: &'static str, block: f64, squeeze_in: f64 }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = a[1].clone(); let backend = a[2].clone();
    let n: usize = a.get(3).map_or(30000, |x| x.parse().unwrap());
    let hours: f64 = a.get(4).map_or(3.0, |x| x.parse().unwrap());
    let start = 7.0 * 3600.0; let dt = 0.05;
    let steps = (hours * 3600.0 / dt) as usize; let every = (if std::env::var("JAM_EVERY15").is_ok() { 300.0 } else { 600.0 } / dt) as usize;
    let w = Arc::new(bayenv_world::World::load(Path::new(&data)).unwrap());
    let t0 = std::time::Instant::now();
    if backend == "cpu" {
        let sw = Arc::new(bayenv_sim::world::World::from_bayenv(&w));
        let pop = Arc::new(bayenv_sim::population::Population::generate_like_env(&sw, "real", n, 777.0, Some(Path::new(&data))).unwrap());
        let mut opts = bayenv_sim::sim::SimOpts::default(); opts.dt = dt; opts.seed = 777.0; opts.parallel = true;
        if let Ok(v) = std::env::var("SIM_FLAGS") { for kv in v.split(',').filter(|x| !x.is_empty()) { let (k, b) = kv.split_once('=').unwrap_or((kv, "1")); set_cpu(&mut opts, k, b.parse().unwrap()); } }
        let cfg = bayenv_sim::env::EnvConfig { opts, start_time: Some(start), static_obstacles: Vec::new(), scenario_obstacles: Vec::new(), obstacles: None };
        let mut cpu = bayenv_sim::env::Env::new(sw.clone(), pop, cfg, Box::new(|w| bayenv_sim::harness::router_for(&w)));
        let mut enc = bayenv_sim::obs_v2::V2Encoder::new(&sw);
        let mut cobs: Vec<f32> = Vec::new();
        let mut arrived = 0u64;
        let mut samples: HashMap<usize, SceneSample> = HashMap::new();
        // through-flow: (scene id) -> passes while partial / full block; prev s by slot (sampled every second)
        let mut prev: Vec<(i32, f32)> = Vec::new();
        let (mut pass_partial, mut pass_full, mut partial_secs, mut full_secs) = (0u64, 0u64, 0.0f64, 0.0f64);
        // car-seconds within 150 m upstream of a partial block: [blocked lane, open lane] x [total, stopped]
        let mut up = [[0u64; 2]; 2];
        let sec = (1.0 / dt) as usize;
        for t in 0..steps {
            let vs = &cpu.sim.vs;
            let rows: Vec<f32> = (0..vs.high).flat_map(|i| if vs.state[i] == 1 && cobs.len() >= (i + 1) * W { policy(&cobs[i * W..(i + 1) * W]) } else { [0.0, 0.0, 0.3] }).collect();
            cpu.act_rows(&rows, 0); enc.record_actions(&cpu.sim); cpu.sim.step(); let r = cpu.take_records();
            for k in 0..r.len() { if r.kind[k] == 1 { arrived += 1; } }
            for x in cpu.sim.actions.iter_mut() { *x = None; }
            let h = cpu.sim.vs.high; cobs.clear(); cobs.resize(h * W, 0.0);
            let slots: Vec<usize> = (0..h).filter(|&i| cpu.sim.vs.state[i] == 1).collect();
            let mut buf = vec![0f32; slots.len() * W];
            enc.encode_batch(&mut cpu.sim, &slots, &mut buf);
            for (k, &i) in slots.iter().enumerate() { cobs[i * W..(i + 1) * W].copy_from_slice(&buf[k * W..(k + 1) * W]); }
            let sim = &cpu.sim;
            if (t + 1) % sec == 0 {
                // scene samples 30 s after opening (the wrecks have come to rest)
                for &ri in &sim.active {
                    let r = &sim.crashes[ri];
                    if !r.scene || samples.contains_key(&ri) || sim.time - r.time < 30.0 { continue; }
                    let lanes = sw.e_lanes[r.edge as usize];
                    let span = r.vehicles.iter().filter(|&&q| sim.vs.edge[q] == r.edge).map(|&q| sim.vs.lane_hi[q] as i32 - sim.vs.lane_lo[q] as i32 + 1).collect();
                    let m = if r.squeeze { 0 } else { r.lane_mask };
                    samples.insert(ri, SceneSample { lanes, cars: r.vehicles.len(), blocked: (0..lanes).filter(|l| (m >> l) & 1 != 0).count() as u32, span, severity: r.severity, cause: r.cause,
                        block: r.block_end - r.time, squeeze_in: r.squeeze_at - r.time });
                }
                // through-flow past active blocks (per edge: union of the active masks)
                let mut emask: HashMap<i32, (i64, f64)> = HashMap::new();
                for &ri in &sim.active { let r = &sim.crashes[ri]; if r.response == bayenv_sim::sim::Response::Active && !r.squeeze && r.lane_mask != 0 { let e = emask.entry(r.edge).or_insert((0, 0.0)); e.0 |= r.lane_mask; e.1 = e.1.max(r.s); } }
                for (&e, &(m, _)) in &emask { let lanes = sw.e_lanes[e as usize]; if (0..lanes).all(|l| (m >> l) & 1 != 0) { full_secs += 1.0; } else { partial_secs += 1.0; } }
                if prev.len() < h { prev.resize(h, (-1, 0.0)); }
                for i in 0..h {
                    if sim.vs.state[i] != 1 { continue; }
                    let e = sim.vs.edge[i];
                    if let Some(&(m, rs)) = emask.get(&e) {
                        let lanes = sw.e_lanes[e as usize]; let s = sim.vs.s[i] as f64;
                        if (0..lanes).all(|l| (m >> l) & 1 != 0) || s >= rs || s < rs - 150.0 { continue; }
                        let b = ((m >> sim.vs.lane[i]) & 1) as usize; let k = if b == 1 { 0 } else { 1 };
                        up[k][0] += 1; if sim.vs.speed[i] < 0.5 { up[k][1] += 1; }
                    }
                }
                for i in 0..h {
                    let (e, s) = (sim.vs.edge[i], sim.vs.s[i]);
                    if sim.vs.state[i] == 1 && prev[i].0 == e { if let Some(&(m, rs)) = emask.get(&e) { if prev[i].1 < rs as f32 && s >= rs as f32 { let lanes = sw.e_lanes[e as usize]; if (0..lanes).all(|l| (m >> l) & 1 != 0) { pass_full += 1; } else { pass_partial += 1; } } } }
                    prev[i] = (if sim.vs.state[i] == 1 { e } else { -1 }, s);
                }
            }
            if (t + 1) % every == 0 {
                let vs = &sim.vs;
                let (mut road, mut moving, mut long) = (0, 0, 0);
                for i in 0..vs.high { if vs.state[i] == 1 { road += 1; if vs.speed[i] > 0.5 { moving += 1; } if vs.stopped_since[i] >= 0.0 && sim.time - vs.stopped_since[i] as f64 > 300.0 && vs.speed[i] < 0.3 { long += 1; } } }
                let act = sim.active.iter().filter(|&&ri| sim.crashes[ri].scene && sim.crashes[ri].response == bayenv_sim::sim::Response::Active).count();
                let c = &sim.counters;
                println!("t+{:4.0} min road {road} moving {moving} stopped>5min {long} arrived {arrived} spawned {} | crash_events {} disabling {} minor {} crashed_veh {} active_scenes {act} deadlock_breaks {} wall {:.0}s",
                    (t + 1) as f64 * dt / 60.0, c.spawned, c.crashes, c.disabling_crashes, c.minor_contacts, c.crashed_vehicles, c.deadlock_breaks, t0.elapsed().as_secs_f64());
            }
        }
        let sim = &cpu.sim;
        let c = &sim.counters;
        println!("== final: spawned {} arrived {} ({:.1}% of {n} commuters) crash_events {} disabling {} crashed_veh {} minor {} by_severity {:?}", c.spawned, arrived, 100.0 * arrived as f64 / n as f64, c.crashes, c.disabling_crashes, c.crashed_vehicles, c.minor_contacts, c.by_severity);
        // disabling crashes by type / maneuver (contacts.rs classify_crash)
        let mut kinds: std::collections::BTreeMap<String, u64> = Default::default();
        for r in sim.crashes.iter().filter(|r| r.is_crash && r.scene) { *kinds.entry(format!("{} / {}", r.crash_type, r.maneuver)).or_default() += 1; }
        let mut kv: Vec<_> = kinds.into_iter().collect(); kv.sort_by(|a, b| b.1.cmp(&a.1));
        println!("== disabling crashes by type / maneuver: {:?}", kv);
        // scene census
        let mut by: std::collections::BTreeMap<(i32, usize), Vec<u32>> = Default::default();
        let mut sev: std::collections::BTreeMap<&str, (u64, f64, f64)> = Default::default();
        let mut span_hist: std::collections::BTreeMap<i32, u64> = Default::default();
        for s in samples.values() {
            by.entry((s.lanes.min(5), s.cars.min(3))).or_default().push(s.blocked);
            let e = sev.entry(if s.cause == "stranded" { "stranded" } else { s.severity }).or_insert((0, 0.0, 0.0)); e.0 += 1; e.1 += s.block; e.2 += s.squeeze_in.min(s.block);
            for &x in &s.span { *span_hist.entry(x).or_default() += 1; }
        }
        println!("== scenes sampled {} (30 s after opening); wreck lane span (lane_hi - lane_lo + 1) histogram {:?}", samples.len(), span_hist);
        println!("   road lanes, wrecks in scene: n scenes, blocked-lane histogram [0, 1, 2, ...], all lanes blocked %");
        for ((l, k), v) in &by {
            let mut hst = vec![0u32; (*l as usize) + 1]; let mut full = 0;
            for &b in v { hst[(b as usize).min(*l as usize)] += 1; if b as i32 >= *l { full += 1; } }
            println!("   {}{} lanes, {} wreck(s): {} scenes, {:?}, full {:.0}%", l, if *l >= 5 { "+" } else { "" }, k, v.len(), hst, 100.0 * full as f64 / v.len() as f64);
        }
        for (k, (cnt, b, sq)) in &sev { println!("   {k}: {cnt} scenes, mean block {:.1} min, mean in-lane time (to squeeze or block end) {:.1} min", b / *cnt as f64 / 60.0, sq / *cnt as f64 / 60.0); }
        println!("== through-flow past blocks: partial {pass_partial} cars in {:.0} edge-min ({:.2}/min), full {pass_full} cars in {:.0} edge-min ({:.2}/min)",
            partial_secs / 60.0, pass_partial as f64 / (partial_secs / 60.0).max(1e-9), full_secs / 60.0, pass_full as f64 / (full_secs / 60.0).max(1e-9));
        println!("== within 150 m upstream of partial blocks: blocked-lane cars {} car-s, stopped {:.0}%; open-lane cars {} car-s, stopped {:.0}%",
            up[0][0], 100.0 * up[0][1] as f64 / up[0][0].max(1) as f64, up[1][0], 100.0 * up[1][1] as f64 / up[1][0].max(1) as f64);
        // jam census
        let vs = &sim.vs;
        let mut cls: std::collections::BTreeMap<&str, u64> = Default::default();
        let mut per_edge: HashMap<i32, (u64, std::collections::BTreeMap<&str, u64>, u64)> = HashMap::new();
        let mut long_tot = 0; let mut stuck_dur = Vec::new();
        for i in 0..vs.high {
            if vs.state[i] != 1 || vs.speed[i] >= 0.3 || vs.stopped_since[i] < 0.0 { continue; }
            let d = sim.time - vs.stopped_since[i] as f64;
            if d <= 300.0 { continue; }
            long_tot += 1;
            let k = sim.jam_class(i);
            *cls.entry(k).or_default() += 1;
            if k == "wreck" { stuck_dur.push(d); }
            let e = per_edge.entry(vs.edge[i]).or_default(); e.0 += 1; *e.1.entry(k).or_default() += 1; if vs.conn[i] >= 0 { e.2 += 1; }
        }
        stuck_dur.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = if stuck_dur.is_empty() { 0.0 } else { stuck_dur[stuck_dur.len() / 2] / 60.0 };
        println!("== stopped > 5 min at the end: {long_tot}, by class {:?}; behind wrecks: median stopped {med:.1} min", cls);
        let mut top: Vec<_> = per_edge.into_iter().collect(); top.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        for (e, (cnt, k, inbox)) in top.iter().take(15) {
            let sc = sim.edge_crashes.get(e).map_or(0, |l| l.iter().filter(|&&ri| sim.crashes[ri].response == bayenv_sim::sim::Response::Active && !sim.crashes[ri].squeeze).count());
            println!("   edge {e} ({} lanes, rank {}, {:.0} m): {cnt} cars ({inbox} in box), active blocks {sc}, classes {:?}", sw.e_lanes[*e as usize], sw.e_rank[*e as usize], sw.e_length[*e as usize], k);
        }
    } else {
        let cap = if n > 40000 { 131072 } else { 65536 };
        let mut o = GpuOptions { capacity: cap, start_time: start, seed: 777, obs: ObsMode::V2, refuel_budget_ms: f64::INFINITY, dt, ..Default::default() };
        if let Ok(v) = std::env::var("SNAP_FLAGS") { for kv in v.split(',').filter(|x| !x.is_empty()) { let (k, b) = kv.split_once('=').unwrap_or((kv, "1")); if k == "squeeze_delay" { o.squeeze_delay = b.parse().unwrap(); } else if k == "deadlock_break" { o.deadlock_break = b.parse().unwrap(); } else if k == "collisions" { o.features.collisions = b != "0"; } else if k == "js_flow" { o.wreck_lane_core = false; o.wreck_side_pass = false; o.scene_lane_end = false; o.single_lane_squeeze = false; o.deadlock_policy = false; o.deadlock_break = 0; } else { o.set_flag(k, b != "0").unwrap(); } } }
        let mut gpu = bayenv_gpu::env::create(w.clone(), o).unwrap();
        gpu.set_population(Arc::new(GpuPopulation::generate(&w, n, 777.0, true).unwrap()), true);
        let mut gobs = vec![0f32; cap * W];
        let mut arrived = 0u64;
        for t in 0..steps {
            let st = gpu.read_state();
            let rows: Vec<f32> = (0..cap).flat_map(|i| if st.u(i, 7) == 1 { policy(&gobs[i * W..(i + 1) * W]) } else { [0.0, 0.0, 0.3] }).collect();
            gpu.set_actions(&rows, 0); gpu.run_steps(1);
            let r = gpu.take_records(); for k in 0..r.len() { if r.kind[k] == 1 { arrived += 1; } }
            gpu.read_obs_into(&mut gobs);
            if (t + 1) % every == 0 || t + 1 == steps {
                let st = gpu.read_state();
                let now = start + (t + 1) as f64 * dt;
                let (mut road, mut moving, mut long) = (0, 0, 0);
                let stopped = |i: usize| st.u(i, 7) == 1 && st.f(i, 2) < 0.3 && st.f(i, 12) >= 0.0 && now - st.f(i, 12) as f64 > 300.0;
                for i in 0..cap { if st.u(i, 7) == 1 { road += 1; if st.f(i, 2) > 0.5 { moving += 1; } if stopped(i) { long += 1; } } }
                let c = &gpu.counters;
                let sc = gpu.scene_rows();
                let sq = sc.iter().filter(|r| r.1 == 0).count();
                println!("t+{:4.0} min road {road} moving {moving} stopped>5min {long} arrived {arrived} | crash_events {} crashes {} crashed_veh {} minor {} active_scenes {} (mask 0 / squeezed {sq}) wall {:.0}s", (t + 1) as f64 * dt / 60.0, c.crash_events, c.crashes, c.crashed_vehicles, c.minor_contacts, sc.len(), t0.elapsed().as_secs_f64());
                if t + 1 == steps || (std::env::var("JAM_EVERY15").is_ok() && (t + 1) % (900.0 / dt) as usize == 0) {
                    // jam census: leader chains (body leaders only; -3 junction conflict / yield, -2 lane end)
                    let mut cls: std::collections::BTreeMap<&str, u64> = Default::default();
                    let mut per: HashMap<u32, (u64, std::collections::BTreeMap<&str, u64>)> = HashMap::new();
                    for i in 0..cap {
                        if !stopped(i) { continue; }
                        let mut k = i; let mut seen = std::collections::HashSet::new(); let mut c = "queue";
                        for _ in 0..400 {
                            let l = st.u(k, 20) as i32;
                            if l == -2 { c = "lane-end"; break; } if l == -3 { c = "junction"; break; } if l < 0 || l as usize >= cap { break; }
                            let lu = l as usize;
                            if st.u(lu, 7) == 2 { c = if st.u(lu, 0) == st.u(i, 0) { "wreck" } else { "wreck-downstream" }; break; }
                            if st.u(lu, 7) != 1 { break; }
                            if lu == i || !seen.insert(lu) { c = "deadlock"; break; }
                            if st.f(lu, 2) > 1.0 && st.f(k, 21) > 8.0 { c = "moving"; break; }
                            k = lu;
                        }
                        *cls.entry(c).or_default() += 1;
                        let e = per.entry(st.u(i, 0)).or_default(); e.0 += 1; *e.1.entry(c).or_default() += 1;
                    }
                    println!("== stopped > 5 min at the end: {long}, by class {:?}", cls);
                    let mut top: Vec<_> = per.into_iter().collect(); top.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
                    for (e, (cnt, k)) in top.iter().take(15) {
                        let blocks = sc.iter().filter(|r| r.0 == *e && r.1 != 0).count();
                        println!("   edge {e} ({} lanes, {:.0} m): {cnt} cars, active blocks {blocks}, classes {:?}", w.graph.lanes[*e as usize], w.graph.length[*e as usize], k);
                    }
                    // heads of the queues: per stopped > 5 min car the first car of its chain whose leader is not a stopped
                    // driving car; what that head stops for (its leader and its own obs v2 inputs)
                    let mut heads: std::collections::HashMap<usize, u64> = Default::default();
                    for i in 0..cap {
                        if !stopped(i) { continue; }
                        let mut k = i; let mut seen = std::collections::HashSet::new();
                        for _ in 0..400 { let l = st.u(k, 20) as i32; if l < 0 || l as usize >= cap { break; } let lu = l as usize; if st.u(lu, 7) != 1 || st.f(lu, 2) > 0.3 || !seen.insert(lu) { break; } k = lu; }
                        *heads.entry(k).or_default() += 1;
                    }
                    // in-box heads: the driver's binding rule and the control record (ctl words 0 approach, 1 type, 2 state, 5 signed
                    // stop-line distance: < 0 = behind the car)
                    let ctlw = gpu.read_words("ctl"); let cw = bayenv_gpu::layout::CTL_WORDS;
                    let mut boxwhy: std::collections::BTreeMap<String, (u64, u64)> = Default::default();
                    for (&k, &n) in heads.iter() {
                        let o = &gobs[k * W..(k + 1) * W];
                        if o[68] < 0.5 { continue; }
                        let (ap, ty, cs, cd) = (ctlw[k * cw] as i32, ctlw[k * cw + 1] as i32, ctlw[k * cw + 2], f32::from_bits(ctlw[k * cw + 5]));
                        let inside = ctlw[k * cw + 16] as i32;
                        let ctl = if ty < 0 || ap < 0 { "no control".to_string() } else { format!("ctl type {ty} state {cs} {} inside {}", if cd < 0.0 { "BEHIND" } else if cd < 30.0 { "ahead < 30 m" } else { "ahead >= 30 m" }, if inside >= 0 { "set" } else { "-" }) };
                        let key = format!("{} | {} | 62 {} | 65 {} 67 {} | 8 {}", hold_reason(o), ctl, o[62] > 0.5, if o[65] < 0.05 { "~0" } else if o[65] < 0.999 { "near" } else { "none" }, o[67] > 0.5, if o[8] < 0.05 { "<6 m" } else { ">=6 m" });
                        let e = boxwhy.entry(key).or_default(); e.0 += 1; e.1 += n;
                    }
                    let mut bv: Vec<_> = boxwhy.into_iter().collect(); bv.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
                    println!("== in-box heads by the driver's holding rule | control record | yield 62 | conflict 65 / 67 | own-ahead 8:");
                    for (k, (h, c)) in bv.iter().take(25) { println!("   {c:6} cars / {h:5} heads: {k}"); }
                    let mut why: std::collections::BTreeMap<String, (u64, u64)> = Default::default();
                    let mut hv: Vec<_> = heads.iter().map(|(&k, &n)| (n, k)).collect(); hv.sort(); hv.reverse();
                    for &(n, k) in &hv {
                        let o = &gobs[k * W..(k + 1) * W];
                        let l = st.u(k, 20) as i32; let gap = st.f(k, 21);
                        let lt = if l == -1 { "none".to_string() } else if l == -2 { "lane-end".into() } else if l == -3 { "junction-conflict".into() } else if l >= 0 && (l as usize) < cap { match st.u(l as usize, 7) { 1 => if st.f(l as usize, 2) > 0.3 { "moving car".into() } else { "stopped car (loop)".into() }, 2 => "wreck".into(), 0 => "FREE slot (stale)".into(), x => format!("state {x}") } } else { format!("{l}") };
                        let inbox = o[68] > 0.5; let ctl = if o[52] > 0.5 || o[53] > 0.5 { "red/yellow" } else if o[47] > 0.5 { "stop sign" } else if o[48] > 0.5 { "give-way" } else if o[49] > 0.5 { "ramp meter" } else if o[46] > 0.5 { "signal green" } else { "" };
                        let mut tags = vec![format!("leader {lt}")];
                        if gap < 3.0 { tags.push("gap<3".into()); } else if gap < 1e8 { tags.push(format!("gap {}", if gap < 10.0 { "3-10" } else { ">10" })); }
                        if inbox { tags.push("in box".into()); }
                        if !ctl.is_empty() && o[56] < 0.2 { tags.push(format!("ctl {ctl}")); }
                        if o[62] > 0.5 { tags.push("yield".into()); }
                        if o[65] < 0.999 { tags.push("conflict ahead".into()); }
                        if o[44] < 0.5 { tags.push(format!("lane end {:+}", o[45])); }
                        if now - (st.f(k, 18) as f64) < 120.0 { tags.push("spawned < 2 min".into()); }
                        let e = why.entry(tags.join(", ")).or_default(); e.0 += 1; e.1 += n;
                    }
                    let mut wv: Vec<_> = why.into_iter().collect(); wv.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
                    println!("== {} queue heads for {long} cars stopped > 5 min; by what the head stops for (heads, cars behind):", hv.len());
                    for (k, (h, c)) in wv.iter().take(30) { println!("   {c:6} cars / {h:5} heads: {k}"); }
                    // the heads of the 10 longest queues, raw
                    for &(n, k) in hv.iter().take(12) {
                        let o = &gobs[k * W..(k + 1) * W]; let e = st.u(k, 0);
                        println!("   head slot {k}: {n} cars, edge {e} ({} lanes, {:.0} m, {:.0} m/s) s {:.1} lane {} lo/hi {}/{} conn {} speed {:.2} leader {} gap {:.1} lane-end {:.0}/{} spawned {:.0} s ago flags {:#x} | obs gap {:.1} ctl {:?} stopline {:.0} yield {} conflict {:.1} mouth {:.1} inbox {} lane-end {:.0}/{}",
                            w.graph.lanes[e as usize], w.graph.length[e as usize], w.graph.speed_limit[e as usize], st.f(k, 1), st.u(k, 14) & 255, (st.u(k, 14) >> 8) & 255, (st.u(k, 14) >> 16) & 255, st.f(k, 30) as i32 - 1, st.f(k, 2), st.u(k, 20) as i32, st.f(k, 21), st.f(k, 31), st.u(k, 32) as i32, now - (st.f(k, 18) as f64), st.u(k, 10),
                            o[8] * 120.0, &o[46..56], o[56] * 250.0, o[62], o[65] * 60.0, o[69] * 60.0, o[68], o[44] * 300.0, o[45]);
                    }
                    let mut hst = std::collections::BTreeMap::<(u32, u32), u64>::new();
                    for r in &sc { if r.1 != 0 { let lanes = w.graph.lanes[r.0 as usize] as u32; *hst.entry((lanes.min(5), r.1.count_ones())).or_default() += 1; } }
                    println!("== active blocking scenes at the end by (road lanes, lanes blocked): {:?}", hst);
                }
            }
        }
        let c = &gpu.counters;
        println!("== final: stale departures skipped {} arrived {arrived} ({:.1}% of {n}) crashes {} crashed_veh {} by_severity [minor, moderate, severe, very severe] {:?} towed_to_shoulder {} hauled_away {}", c.stale_departures, 100.0 * arrived as f64 / n as f64, c.crashes, c.crashed_vehicles, c.by_severity, c.towed_to_shoulder, c.hauled_away);
    }
}
