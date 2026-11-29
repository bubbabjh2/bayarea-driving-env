//! Missed-exit reroute check (capacity diag). stdin rows: slot,edge,took,planned,goal_edge ; routes to[took] -> to[goal]
//! (Router w 1.25 as the host reroute) and BFS reachability over out-edges (twins allowed = U-turns at nodes).
use bayenv_world::nav::{Router, RouterOpts};
use bayenv_world::World;
use std::io::BufRead;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w = World::load(&a[1]).expect("world"); let g = &w.graph; let lg = &w.lane_graph;
    let mut r = Router::new(g, &RouterOpts { weight: 1.25, ..Default::default() });
    let bfs = |s: usize| { let mut seen = vec![false; g.node_count]; let mut st = vec![s]; seen[s] = true;
        while let Some(n) = st.pop() { for &e in lg.out_edges(n) { let t = g.to[e as usize] as usize; if !seen[t] { seen[t] = true; st.push(t); } } } seen };
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap(); let p: Vec<usize> = line.split(',').map(|x| x.trim().parse().unwrap()).collect();
        let (slot, e, took, planned, ge) = (p[0], p[1], p[2], p[3], p[4]);
        let goal = g.to[ge] as usize; let f = g.to[took] as usize;
        let path = r.route(f, goal);
        let reach = bfs(f); let n_reach = reach.iter().filter(|&&x| x).count();
        let rp = bfs(g.to[planned] as usize)[goal];
        println!("slot {slot} edge {e} took {took} (to {f}) goal edge {ge} (node {goal}): route {} ; BFS reach goal {} (reach {n_reach} nodes) ; from planned exit {rp} ; goal edge from-node out {} in {}",
            path.as_ref().map_or("None".to_string(), |x| format!("{} edges", x.len())), reach[goal], lg.out_edges(g.to[ge] as usize).len(), lg.in_edges(g.from[ge] as usize).len());
    }
}
