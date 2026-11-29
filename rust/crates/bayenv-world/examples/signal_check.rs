//! Signal reachability check (capacity diag): for every signal approach and movement (through / left / right),
//! is it ever green over one cycle (0.25 s steps)? Lists the never-green ones; args after the data dir: edges to print.
use bayenv_world::controls::{TrafficControls, ctrl, light};
use bayenv_world::World;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w = World::load(&a[1]).expect("world"); let g = &w.graph;
    let tc = TrafficControls::new(g, w.controls_pack.as_ref().expect("controls"));
    let want: Vec<i32> = a[2..].iter().map(|x| x.parse().unwrap()).collect();
    let (mut n, mut never) = (0, [0usize; 3]);
    for ap in 0..tc.approach_count {
        let c = tc.ap_control[ap]; if c < 0 { continue; } let c = c as usize;
        if tc.ty[c] != ctrl::SIGNAL { continue; }
        n += 1; let cy = tc.cycle[c] as f64; let mut gm = [false; 3];
        for (k, mv) in [0u8, 1, 2].iter().enumerate() { let mut t = 0.0; while t < cy { if tc.state_of(ap, *mv, 36000.0 + t).state == light::GREEN { gm[k] = true; break; } t += 0.25; } if !gm[k] { never[k] += 1; } }
        if want.contains(&tc.ap_edge[ap]) || (!gm[0] && want.is_empty()) {
            println!("ap {ap} edge {} control {c} cycle {cy} group {} protL {} phases {:?} green(through,left,right) {:?}", tc.ap_edge[ap], tc.ap_group[ap], tc.ap_prot_left[ap],
                tc.phases[c].iter().map(|p| (p.group, p.left, p.g, p.y, p.r)).collect::<Vec<_>>(), gm);
        }
    }
    println!("signal approaches {n}; never green: through {} left {} right {}", never[0], never[1], never[2]);
}
