//! diverge_giveup condition check (capacity diag). stdin rows: slot,edge,next,lat ; prints the kernel's conditions.
use bayenv_world::hops::{hop_map, map_lane};
use bayenv_world::{LoadOptions, World};
use std::io::BufRead;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w = World::load_with(&a[1], &LoadOptions::default()).expect("world");
    let g = &w.lane_graph;
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap(); let p: Vec<&str> = line.split(',').collect();
        let (slot, e, en, lat): (&str, usize, usize, f64) = (p[0], p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap());
        let le = g.length[e] as f64; let geo = bayenv_world::lanes::LaneGeometry::build(g); let lw = geo.lane_width(e, le);
        let ln = (lat / lw).floor().clamp(0.0, g.lanes[e] as f64 - 1.0) as i32;
        let h = hop_map(g, e, en); let ml = map_lane(g, e, en, ln);
        let mut outs = String::new();
        for &o in g.out_edges(g.to(e)) { let o = o as usize; if o == en { continue; }
            let ho = hop_map(g, e, o); let mo = map_lane(g, e, o, ln);
            outs += &format!(" [o {} rev {} strict {} ml {} /{} cls {}]", o, (o as i32 == g.twin[e]) as u8, ho.strict as u8, mo, g.lanes[o], g.cls[o]); }
        println!("{slot} e {e} cls {} lanes {} lw_end {:.2} ln {ln} -> next {en} cls {} lanes {} strict {} shift {} ml {ml}{outs}", g.cls[e], g.lanes[e], lw, g.cls[en], g.lanes[en], h.strict as u8, h.shift);
    }
}
