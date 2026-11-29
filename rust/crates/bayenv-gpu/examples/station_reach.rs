//! Refuel-plan reachability (capacity diag, stranded cars). stdin rows: trip,edge,goal_edge,fuel_frac,km_per_frac ;
//! plans like the host (StationNetwork::plan_many from to[edge] to to[goal]) and prints the distance to the chosen
//! station along the plan vs the car's range (fuel_frac x km_per_frac), and the nearest-on-route alternative.
use bayenv_sim::fuel::StationNetwork;
use std::io::BufRead;
use std::path::Path;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w = std::sync::Arc::new(bayenv_world::World::load(Path::new(&a[1])).unwrap());
    let st = &w.stations; let n = st.len();
    let net = StationNetwork { cfg: Default::default(), node: st.iter().map(|s| s.node as i32).collect(), pumps: st.iter().map(|s| s.pumps as i32).collect(),
        x: st.iter().map(|s| s.x).collect(), z: st.iter().map(|s| s.z).collect(), busy: vec![0; n], served: vec![0; n], queue: vec![Vec::new(); n], max_queue: 0, planned: 0, plan_failed: 0 };
    let mut r = bayenv_gpu::sim::host::NavRouter(bayenv_world::nav::Router::new(&w.graph, &bayenv_world::nav::RouterOpts { weight: 1.25, ..Default::default() }));
    let g = &w.graph;
    let is_st: std::collections::HashSet<i32> = net.node.iter().copied().collect();
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap(); let p: Vec<&str> = line.split(',').collect();
        let (trip, e, ge, f, kpf): (&str, usize, usize, f64, f64) = (p[0], p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap(), p[4].parse().unwrap());
        let plan = net.plan_many(&w.graph, &mut r, &[(g.to[e] as i32, g.to[ge] as i32)]).pop().flatten();
        let range = f * kpf;
        match plan {
            None => println!("{trip} plan None range {range:.1}"),
            Some(pl) => {
                let d: f64 = pl.edges[..=pl.stop_index].iter().map(|&x| g.length[x as usize]).sum::<f64>() / 1000.0;
                let tot: f64 = pl.edges.iter().map(|&x| g.length[x as usize]).sum::<f64>() / 1000.0;
                // first station node passed along the direct route
                let direct = bayenv_world::nav::Router::new(&w.graph, &bayenv_world::nav::RouterOpts { weight: 1.25, ..Default::default() }).route(g.to[e] as usize, g.to[ge] as usize);
                let mut first_on = -1.0; if let Some(dr) = &direct { let mut acc = 0.0; for &x in dr { acc += g.length[x as usize]; if is_st.contains(&(g.to[x as usize] as i32)) { first_on = acc / 1000.0; break; } } }
                println!("{trip} station_km {d:.1} range_km {range:.1} reachable {} plan_total_km {tot:.1} first_station_on_direct_route_km {first_on:.1}", (d <= range) as u8);
            }
        }
    }
}
