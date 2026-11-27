//! Lane-end geometry check for stuck lane-end queue heads (capacity analysis). stdin: CSV rows
//! slot,held,edge,cls,lanes,len,s,lane,side,endDist,... (header skipped). For each head it finds the node where its lane
//! ends (this edge's end, or one strict hop further when endDist says so) and reports, per row:
//!   kind: drop  = the lane continues onto no out-edge of that node (a physical lane drop / merge)
//!         route = the lane continues onto another strict out-edge (an exit-only lane for this route)
//!         route-junction = it continues only through a junction hop (non-strict mapLane never ends a lane)
//!         ?     = the end node could not be matched from endDist
//!   side_ok: the lane on the merge side exists on the edge the car is on
//!   span: road on which the ending lane exists before its end along the car's own path: s + endDist, plus the
//!         upstream edges through single strict in-hops whose lane maps onto it (back_more = 1: stopped at a node
//!         with several in-edges, so the lane may be longer on some other approach)
//!   restore: for a drop, the lane count returns to >= the old count within 2 strict hops after the node (m, else -1)
//!   cargo run --release -p bayenv-world --example lane_ends -- <dataDir> < roots.csv
use bayenv_world::hops::{hop_map, map_lane};
use bayenv_world::{LoadOptions, World};
use std::io::BufRead;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w = World::load_with(&a[1], &LoadOptions::default()).expect("world");
    let g = &w.lane_graph;
    let outs = |e: usize| -> Vec<usize> { g.out_edges(g.to(e)).iter().map(|&o| o as usize).filter(|&o| o as i32 != g.twin[e]).collect() };
    let ins = |e: usize| -> Vec<usize> { g.in_edges(g.from(e)).iter().map(|&i| i as usize).filter(|&i| i as i32 != g.twin[e]).collect() };
    let cont = |e: usize, l: i32| -> Vec<(usize, i32)> { outs(e).into_iter().filter_map(|o| { let m = map_lane(g, e, o, l); (m >= 0 && m < g.lanes[o] as i32).then_some((o, m)) }).collect() };
    println!("slot,held,edge,cls,lanes,len_census,len_graph,lane,side,endDist,kind,end_edge,end_lane,end_lanes,n_out,side_ok,span,back_more,restore");
    for line in std::io::stdin().lock().lines().skip(1) {
        let line = line.unwrap(); let p: Vec<&str> = line.split(',').collect();
        let (e, lane, side): (usize, i32, i32) = (p[2].parse().unwrap(), p[7].parse().unwrap(), p[8].parse().unwrap());
        let (s, end_d): (f64, f64) = (p[6].parse().unwrap(), p[9].parse().unwrap());
        let mut ee = e; let mut el = lane; let mut rem = end_d - (g.length[e] as f64 - s); let mut ok = rem.abs() < 1.5;
        // one or two further strict hops (endDist sums edge lengths along the route; pick the out-edge whose length fits)
        for _ in 0..3 {
            if ok { break; }
            let c: Vec<(usize, i32)> = cont(ee, el).into_iter().filter(|&(o, _)| (rem - g.length[o] as f64) > -1.5).collect();
            let fit: Vec<&(usize, i32)> = c.iter().filter(|&&(o, _)| (rem - g.length[o] as f64).abs() < 1.5).collect();
            if fit.len() == 1 { ee = fit[0].0; el = fit[0].1; ok = true; break; }
            if c.len() == 1 { rem -= g.length[c[0].0] as f64; ee = c[0].0; el = c[0].1; continue; }
            break;
        }
        let n_out = outs(ee).len();
        let cs = cont(ee, el);
        let kind = if !ok { "?" } else if cs.is_empty() { "drop" } else if cs.iter().any(|&(o, _)| hop_map(g, ee, o).strict) { "route" } else { "route-junction" };
        let sl = lane + side; let side_ok = sl >= 0 && sl < g.lanes[e] as i32;
        // span back from (ee, el)
        let (mut span, mut be, mut bl, mut more) = (s + end_d, e, lane, 0);
        for _ in 0..20 {
            let i = ins(be); if i.len() != 1 { more = (i.len() > 1) as i32; break; }
            let pe = i[0]; if !hop_map(g, pe, be).strict { break; }
            let found = (0..g.lanes[pe] as i32).find(|&l| map_lane(g, pe, be, l) == bl);
            match found { Some(l) => { span += g.length[pe] as f64; be = pe; bl = l; } None => break }
            if span > 2000.0 { break; }
        }
        let mut restore = -1.0;
        if kind == "drop" {
            let (mut cur, mut d) = (ee, 0.0);
            for _ in 0..2 {
                let o = outs(cur); if o.len() != 1 || !hop_map(g, cur, o[0]).strict { break; }
                cur = o[0]; if g.lanes[cur] >= g.lanes[ee] { restore = d; break; } d += g.length[cur] as f64;
            }
        }
        println!("{},{},{},{},{},{},{:.1},{},{},{},{},{},{},{},{},{},{:.0},{},{:.0}", p[0], p[1], e, p[3], p[4], p[5], g.length[e], lane, side, end_d, kind, ee, el, g.lanes[ee], n_out, side_ok as i32, span, more, restore);
    }
}
