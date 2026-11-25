//! `diverge_giveup` (DECISIONS.md 62; kernels/model_integrate.wgsl MF_DIVERGE_GIVEUP, bayenv-sim Sim::diverge_giveup):
//! a car stopped at a strict motorway diverge, 10 m before the node, in a lane that continues onto the out-edge it did
//! not plan (route [e, planned]). It holds the brake. Flag on: after DIVERGE_GIVEUP_WAIT s (not before) it misses the
//! exit while still standing there: the GPU reports EV_MISSED, the CPU re-plans [e, took, ...]. Flag off: nothing
//! happens. Skips without the world data or a GPU.
use bayenv_gpu::{defines::ObsMode, layout as L, sim::GpuOptions};
use bayenv_sim::world::World as SimWorld;
use std::{path::Path, sync::Arc};

const N: usize = 200;
const BEFORE: f64 = 10.0; // m before the diverge node

fn world() -> Option<Arc<bayenv_world::World>> {
    match bayenv_world::World::load(Path::new("../../../data")) { Ok(w) => Some(Arc::new(w)), Err(e) => { bayenv_world::oracle::skip("diverge_giveup", &format!("world: {e}")); None } }
}

/// The first (edge, lane, planned, took) with `lane` continuing onto the strict out-edge `took` but not onto `planned`.
fn find_case(g: &SimWorld) -> (usize, i32, usize, usize) {
    for e in 0..g.edge_count {
        if !g.is_shoulder_road(e) || g.e_length[e] < 200.0 || (g.j.is_some() && g.e_s_stop[e] < g.e_length[e]) { continue; }
        let to = g.e_to[e] as usize;
        let outs: Vec<usize> = (g.out_start[to]..g.out_start[to + 1]).map(|q| g.out_edges[q as usize] as usize).filter(|&o| o as i32 != g.e_rev[e] && g.hop(e, o).strict).collect();
        if outs.len() != 2 { continue; }
        let ok = |o: usize, k: i32| { let l = g.map_lane(e, o, k); l >= 0 && l < g.e_lanes[o] };
        for k in 0..g.e_lanes[e] {
            if ok(outs[0], k) && !ok(outs[1], k) { return (e, k, outs[1], outs[0]); }
            if ok(outs[1], k) && !ok(outs[0], k) { return (e, k, outs[0], outs[1]); }
        }
    }
    panic!("no strict diverge with a lane leading onto one branch only");
}

/// GPU: missed-exit count after 20 s and after 40 s standing, and whether the car is still on `e` and stopped
fn run_gpu(w: &Arc<bayenv_world::World>, g: &SimWorld, case: (usize, i32, usize, usize), on: bool) -> Option<(u64, u64, bool)> {
    let (e, lane, planned, _) = case;
    let o = GpuOptions { capacity: 1024, obs: ObsMode::None, diverge_giveup: on, ..Default::default() };
    let mut s = match bayenv_gpu::env::create(w.clone(), o) { Ok(s) => s, Err(err) => { eprintln!("diverge_giveup: no GPU ({err}): not run"); return None } };
    bayenv_gpu::env::scatter(&mut s, N, 5);
    let st = s.read_state();
    let i = (0..N).find(|&i| st.u(i, L::veh::STATE) == 1 && st.par[i * L::PAR_WORDS + 1] >= 2).expect("a driving car");
    let a: Vec<f32> = (0..s.cap).flat_map(|_| [0.0, 0.0, 1.0]).collect();
    s.set_actions(&a, 0);
    s.run_steps(30);
    let packer = bayenv_gpu::pack::RoutePacker::new(&w.graph);
    let words = packer.pack_route(&w.graph, &[e as i32, planned as i32]);
    let st = s.read_state();
    let off = st.par[i * L::PAR_WORDS] as u64;
    s.gpu.write("routes", bytemuck::cast_slice(&words[..2]), off * 4);
    s.gpu.write("par", bytemuck::cast_slice(&[2u32]), ((i * L::PAR_WORDS + 1) * 4) as u64);
    let s0 = (g.e_length[e] - BEFORE) as f32;
    let lat0 = ((lane as f64 + 0.5) * g.lane_w(e, s0 as f64)) as f32;
    let mut v = st.veh[i * L::VEH_WORDS..(i + 1) * L::VEH_WORDS].to_vec();
    v[L::veh::EDGE] = e as u32; v[L::veh::S] = s0.to_bits(); v[L::veh::SPEED] = 0f32.to_bits(); v[4] = lat0.to_bits(); v[5] = 0f32.to_bits(); v[6] = 0f32.to_bits();
    v[8] = 0; v[9] = 0; v[L::veh::STOPPED_SINCE] = (-1f32).to_bits();
    s.gpu.write("veh", bytemuck::cast_slice(&v), (i * L::VEH_WORDS * 4) as u64);
    let m0 = s.counters.missed_exits;
    s.run_steps((20.0 / s.dt) as usize);
    let m20 = s.counters.missed_exits - m0;
    s.run_steps((20.0 / s.dt) as usize);
    let m40 = s.counters.missed_exits - m0;
    let st = s.read_state();
    Some((m20, m40, st.u(i, L::veh::EDGE) as usize == e && st.f(i, L::veh::SPEED) < 0.2))
}

/// CPU: route[1] after 20 s and after 40 s standing
fn run_cpu(g: &Arc<SimWorld>, case: (usize, i32, usize, usize), on: bool) -> (i32, i32, bool) {
    use bayenv_sim::{sim::*, vehicle::*};
    let (e, lane, planned, _) = case;
    let opts = SimOpts { dt: 0.05, start_time: 7.0 * 3600.0, fuel: false, diverge_giveup: on, ..SimOpts::default() };
    let mut sim = Sim::new(g.clone(), Arc::new(bayenv_sim::population::Population::default()), opts, bayenv_sim::harness::router_for(g));
    let (time, dt, step) = (sim.time, sim.dt, sim.step_count);
    let route = [e as i32, planned as i32];
    let i = sim.vs.alloc(g, AllocArgs { type_idx: 0, traits: DEFAULT_TRAITS, route: &route, commuter: -1, leg: 0, time, learner: false, dt, step, lane });
    sim.vs.s[i] = (g.e_length[e] - BEFORE) as f32; sim.vs.speed[i] = 0.0; sim.vs.set_reaction_time(i, 0.05, dt);
    sim.vs.update_lanes(i, g, e); sim.vs.update_pose(i, g); sim.vs.save_pose(i);
    if sim.drivers.len() <= i { sim.drivers.resize(i + 1, Driver::None); }
    if sim.actions.len() <= i { sim.actions.resize(i + 1, None); }
    sim.drivers[i] = Driver::External;
    let mut r = [0i32; 2];
    for k in 0..2 {
        for _ in 0..(20.0 / dt) as usize {
            sim.actions[i] = Some(Action { steer: Some(0.0), steer_rate: None, gas: 0.0, brake: 1.0 });
            sim.step();
        }
        r[k] = sim.vs.routes[i][1];
    }
    (r[0], r[1], sim.vs.edge[i] as usize == e && sim.vs.speed[i] < 0.2)
}

#[test]
fn stopped_at_a_diverge_misses_the_exit() {
    let Some(w) = world() else { return };
    let g = Arc::new(SimWorld::from_bayenv(&w));
    let case = find_case(&g);
    let (e, lane, planned, took) = case;
    let (con, coff) = (run_cpu(&g, case, true), run_cpu(&g, case, false));
    eprintln!("e{e} ({} lanes) lane {lane}: planned e{planned}, lane leads onto e{took}; cpu on {con:?} off {coff:?}", g.e_lanes[e]);
    assert_eq!(coff, (planned as i32, planned as i32, true), "cpu, off: keeps its route");
    assert_eq!(con, (planned as i32, took as i32, true), "cpu, on: re-planned via the edge its lane leads onto after 30 s, still standing");
    let Some(gon) = run_gpu(&w, &g, case, true) else { return };
    let goff = run_gpu(&w, &g, case, false).unwrap();
    eprintln!("  gpu on {gon:?} off {goff:?}");
    assert_eq!(goff, (0, 0, true), "gpu, off: no missed exit");
    assert_eq!(gon, (0, 1, true), "gpu, on: one missed exit between 20 and 40 s, still standing");
}
