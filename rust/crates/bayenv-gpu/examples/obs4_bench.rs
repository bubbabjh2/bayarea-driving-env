//! CPU encode cost of the input-version-4 rows (bayenv-sim obs_v4.rs) against v3: n commuters from 07:30, `steps` steps
//! open loop (light gas, the obs_v4_parity command), then every driving car encoded with V3Encoder and V4Encoder
//! (encode_batch, rayon), each timed over `reps` repetitions after a warm-up.
//!   cargo run --release -p bayenv-gpu --example obs4_bench -- <data> [n=10000,100000] [steps=40] [reps=5]
use std::{path::Path, sync::Arc, time::Instant};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = a.get(1).cloned().unwrap_or("../data".into());
    let sizes: Vec<usize> = a.get(2).map_or("10000,100000".into(), |s| s.clone()).split(',').map(|s| s.parse().unwrap()).collect();
    let steps: usize = a.get(3).map_or(40, |s| s.parse().unwrap());
    let reps: usize = a.get(4).map_or(5, |s| s.parse().unwrap());
    let w = bayenv_world::World::load(Path::new(&data)).unwrap();
    let sw = Arc::new(bayenv_sim::world::World::from_bayenv(&w));
    let t = Instant::now(); let _ = bayenv_sim::obs_v4::tables(&sw); println!("v4 tables {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    for n in sizes {
        let pop = Arc::new(bayenv_sim::population::Population::generate_like_env(&sw, "real", n, 42.0, Some(Path::new(&data))).unwrap());
        let mut opts = bayenv_sim::sim::SimOpts::default(); opts.dt = 0.05; opts.seed = 42.0;
        let cfg = bayenv_sim::env::EnvConfig { opts, start_time: Some(7.5 * 3600.0), static_obstacles: Vec::new(), scenario_obstacles: Vec::new(), obstacles: None };
        let mut cpu = bayenv_sim::env::Env::new(sw.clone(), pop, cfg, Box::new(|w| bayenv_sim::harness::router_for(&w)));
        for t in 0..steps {
            let rows: Vec<f32> = (0..cpu.sim.vs.high).flat_map(|i| { let a = cpu.sim.vs.commuter[i] as f32; [0.0, 0.25 + 0.1 * (0.3 * a).sin().abs(), 0.0 * t as f32] }).collect();
            cpu.act_rows(&rows, 0); cpu.sim.step(); let _ = cpu.take_records(); for x in cpu.sim.actions.iter_mut() { *x = None; }
        }
        let slots = bayenv_sim::obs::driving_slots(&cpu.sim);
        let mut e3 = bayenv_sim::obs_v3::V3Encoder::new(&sw); let mut e4 = bayenv_sim::obs_v4::V4Encoder::new(&sw);
        let mut o3 = vec![0f32; slots.len() * bayenv_sim::obs::OBS3]; let mut o4 = vec![0f32; slots.len() * bayenv_sim::obs_v4::OBS4];
        e3.encode_batch(&mut cpu.sim, &slots, &mut o3); e4.encode_batch(&mut cpu.sim, &slots, &mut o4);
        let t = Instant::now(); for _ in 0..reps { e3.encode_batch(&mut cpu.sim, &slots, &mut o3); } let ms3 = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let t = Instant::now(); for _ in 0..reps { e4.agg.step = -1; e4.encode_batch(&mut cpu.sim, &slots, &mut o4); } let ms4 = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let t = Instant::now(); for _ in 0..reps { e4.agg.build(&cpu.sim, &e4.tab); } let ms_agg = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let cells = (0..slots.len()).map(|r| (0..bayenv_sim::obs_v4::GRID_CELLS).filter(|&k| o4[r * bayenv_sim::obs_v4::OBS4 + bayenv_sim::obs_v4::GRID_OFF + k] > 0.0).count()).sum::<usize>() as f64 / slots.len().max(1) as f64;
        println!("n {n}: {} driving after {steps} steps ({cells:.1} occupied grid cells per row), {} threads: v3 rows {ms3:.1} ms ({:.2} us/car), v4 rows {ms4:.1} ms ({:.2} us/car; of it the traffic buckets {ms_agg:.1} ms), v4 block alone {:.1} ms ({:.2} us/car)",
            slots.len(), rayon::current_num_threads(), 1e3 * ms3 / slots.len() as f64, 1e3 * ms4 / slots.len() as f64, ms4 - ms3, 1e3 * (ms4 - ms3) / slots.len() as f64);
    }
}
