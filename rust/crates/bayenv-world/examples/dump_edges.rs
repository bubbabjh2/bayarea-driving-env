//! Edge table for failure analysis: id, class, lanes, length, from, to, eflags, speed limit, start x/z, end x/z, in/out
//! degree of the to-node, reverse edge, gore, s_exit, s_stop.   cargo run --release -p bayenv-world --example dump_edges -- <dataDir>
use bayenv_world::{LoadOptions, World};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w = World::load_with(&a[1], &LoadOptions::default()).expect("world");
    let g = &w.graph;
    if a.len() > 2 { for e in a[2..].iter().map(|x| x.parse::<usize>().unwrap()) { for k in g.pt_start[e] as usize..g.pt_start[e + 1] as usize { println!("PT,{},{:.1},{:.1},{:.1},{:.1}", e, g.cum[k], g.px[k], g.pz[k], g.ys[k]); } } return; }
    println!("edge,class,lanes,len,from,to,flags,lim,x0,z0,x1,z1,to_in,to_out,rev,gore,s_exit,s_stop,y");
    for e in 0..g.edge_count {
        let (p0, p1) = (g.pt_start[e] as usize, g.pt_start[e + 1] as usize - 1);
        let t = g.to[e] as usize;
        println!("{},{},{},{:.1},{},{},{},{:.2},{:.1},{:.1},{:.1},{:.1},{},{},{},{:.1},{:.1},{:.1},{:.1}", e, g.class[e], g.lanes[e], g.length[e], g.from[e], g.to[e], g.eflags[e], g.speed_limit[e],
            g.px[p0], g.pz[p0], g.px[p1], g.pz[p1], g.in_start[t + 1] - g.in_start[t], g.out_start[t + 1] - g.out_start[t], g.reverse[e],
            g.gore.get(e).copied().unwrap_or(-1.0), g.s_exit.get(e).copied().unwrap_or(-1.0), g.s_stop.get(e).copied().unwrap_or(-1.0), g.y.get(e).copied().unwrap_or(0.0));
    }
}
