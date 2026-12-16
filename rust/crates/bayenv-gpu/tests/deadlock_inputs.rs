//! GpuOptions::deadlock_inputs (DECISIONS.md 63; kernels/junction_priority.wgsl MF_DL_IN): two stopped policy cars on
//! crossing connectors of a real junction (A's front 1 m before the conflict point, B's 4 m; A goes first by
//! junction_priority, B sees A). The CPU pair is imported into the GPU; with the deadlock breaker's creep record written
//! for B (ctl 33 = until, 34 = A, as jdlApply sets it) B's input 65 (the junction conflict) leaves A out, as the CPU's
//! (bayenv-sim tests/junction_flow.rs); without the record, or with the flag off, B still sees A. Skips without data / a GPU.
use bayenv_gpu::{defines::ObsMode, sim::{GpuOptions, Snapshot}};
use std::{collections::HashMap, path::Path, sync::Arc};

const W: usize = 70;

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
    let mut flat = Vec::new(); let (mut off, mut len) = (vec![0.0; h], vec![0.0; h]);
    for i in 0..h { off[i] = flat.len() as f64; len[i] = vs.routes[i].len() as f64; flat.extend_from_slice(&vs.routes[i]); }
    arrays.insert("routeOff".into(), off); arrays.insert("routeLen".into(), len);
    let taper: Vec<f64> = (0..h).map(|i| if vs.conn[i] >= 0 { vs.conn[i] as f64 + 1.0 } else { 0.0 }).collect();
    arrays.insert("taper".into(), taper);
    Snapshot { version: 4, time: sim.time, step: sim.step_count as u64, dt: sim.dt, high: h, arrays, ctrl_ring: ring, route_flat: flat, work_start: Some(sim.pop.work_start.clone()) }
}

/// The CPU crossing pair of bayenv-sim tests/junction_flow.rs: (sim, A, B).
fn crossing_pair(g: &Arc<bayenv_sim::world::World>) -> Option<(bayenv_sim::sim::Sim, usize, usize)> {
    use bayenv_sim::sim::*;
    use bayenv_sim::vehicle::*;
    let mut sim = Sim::new(g.clone(), Arc::new(bayenv_sim::population::Population::default()), SimOpts { dt: 0.05, start_time: 7.0 * 3600.0, fuel: false, fast_reaction: false, ..SimOpts::default() }, bayenv_sim::harness::router_for(g));
    let j = g.j.as_ref().unwrap();
    let hl = 0.5 * bayenv_sim::physics::VEHICLE_PARAMS[0].l.max(4.5);
    let (m, c) = (0..j.move_count).find_map(|m| sim.conflicts_ro(m).iter().find(|c| c.s > 10.0 && c.s_other > 10.0 && (c.other as usize) != m).map(|c| (m, *c)))?;
    let mut put = |m: usize, t: f64| -> usize {
        let (e, l, en) = (j.info(m, 0) as i32, j.info(m, 1) as i32, j.info(m, 2) as i32);
        let (time, dt, step) = (sim.time, sim.dt, sim.step_count);
        let i = sim.vs.alloc(g, AllocArgs { type_idx: 0, traits: DEFAULT_TRAITS, route: &[e, en], commuter: -1, leg: 0, time, learner: false, dt, step, lane: l });
        sim.vs.conn[i] = m as i32; sim.vs.s[i] = (j.s_in(m) + t) as f32; sim.vs.speed[i] = 0.0;
        sim.vs.update_lanes(i, g, e as usize); sim.vs.update_pose(i, g); sim.vs.save_pose(i);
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
fn deadlock_inputs_hide_the_creep_partner_on_the_gpu() {
    let data = "../../../data".to_string();
    let w = match bayenv_world::World::load(Path::new(&data)) { Ok(w) => Arc::new(w), Err(e) => { bayenv_world::oracle::skip("deadlock_inputs", &format!("world: {e}")); return } };
    let sw = Arc::new(bayenv_sim::world::World::from_bayenv(&w));
    let Some((sim, a, b)) = crossing_pair(&sw) else { panic!("no crossing movement pair") };
    let snap = snapshot(&sim);
    let cap = 64; let cw = bayenv_gpu::layout::CTL_WORDS;
    // (flag, write the creep record) -> B's input 65
    let mut run = |flag: bool, creep: bool| -> Option<f32> {
        let mut o = GpuOptions { capacity: cap, start_time: sim.time, seed: 777, obs: ObsMode::V2, refuel_budget_ms: f64::INFINITY, dt: 0.05, fast_reaction: false, ..Default::default() };
        o.features.accidents = false; o.deadlock_inputs = flag;
        assert!(o.junction_priority && o.junction_obstacle && o.deadlock_break > 0);
        let mut gpu = match bayenv_gpu::env::create(w.clone(), o) { Ok(s) => s, Err(e) => { eprintln!("deadlock_inputs: no GPU ({e}): not run"); return None } };
        gpu.import_snapshot(&snap).unwrap();
        if creep {
            let until = (sim.time + 10.0) as f32;
            gpu.gpu.write("ctl", bytemuck::bytes_of(&until.to_bits()), ((b * cw + 33) * 4) as u64);
            gpu.gpu.write("ctl", bytemuck::bytes_of(&(a as u32)), ((b * cw + 34) * 4) as u64);
        }
        let mut ga = vec![0f32; cap * 3]; for i in 0..cap { ga[3 * i + 2] = 1.0; }
        gpu.set_actions(&ga, 0); gpu.run_steps(1);
        let mut obs = vec![0f32; cap * W]; gpu.read_obs_into(&mut obs);
        Some(obs[b * W + 65])
    };
    let Some(plain) = run(true, false) else { return };
    let off = run(false, true).unwrap();
    let on = run(true, true).unwrap();
    eprintln!("B's input 65: no creep {plain:.3}, creep + flag off {off:.3}, creep + deadlock_inputs {on:.3}");
    assert!(plain < 1.0, "not creeping: B sees A");
    assert!(off < 1.0, "flag off: creeping B still sees A");
    assert_eq!(on, 1.0, "deadlock_inputs: creeping B leaves its partner A out");
}
