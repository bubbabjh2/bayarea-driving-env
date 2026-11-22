//! Input version 4: the "same road surface" filter of the bird's-eye grid (obs_v4.rs V4Tables::same_surface,
//! rust/docs/obs-v4.md), on the real world. Places found by geometry, not by edge id, so the test survives a rebake:
//! - stacked decks: two bridge edges of >= 4 lanes, one above the other (the Bay Bridge west span, upper westbound
//!   over lower eastbound): a car on the other deck is never in my grid;
//! - overpasses: a bridge edge crossing over an edge that is not on a bridge with >= 5 m between them: the car on the
//!   other level is not in the grid (in >= 95 % of crossings; the rest have ramps short enough to be the same road);
//! - steep hills (San Francisco): the car 60..110 m ahead on my edge or the next one, 6+ m higher or lower: in the grid
//!   (the v3 rule, |dy| < 2.5 m, drops it);
//! - on-ramps: a car near the end of a ramp merging into my freeway edge is in the grid.
//! Skips without the world data.
use bayenv_sim::obs_v4::{road_y, V4Tables};
use bayenv_sim::world::World;
use std::collections::HashMap;

fn world() -> Option<World> {
    match bayenv_world::World::load(std::path::Path::new("../../../data")) {
        Ok(w) => Some(World::from_bayenv(&w)),
        Err(e) => { eprintln!("obs_v4_surface: no world ({e}): not run"); None }
    }
}

/// (x, z, y, heading) of edge e's centre line at s
fn at(g: &World, e: usize, s: f64) -> (f64, f64, f64, f64) {
    let v0 = g.v_start[e] as usize; let n = g.v_start[e + 1] as usize - v0;
    let mut i = 0; while i + 2 < n && g.cum[v0 + i + 1] < s { i += 1; }
    let (a, b) = (v0 + i, v0 + i + 1);
    let sl = g.cum[b] - g.cum[a];
    let t = if sl > 0.0 { ((s - g.cum[a]) / sl).clamp(0.0, 1.0) } else { 0.0 };
    let (dx, dz) = (g.px[b] - g.px[a], g.pz[b] - g.pz[a]);
    (g.px[a] + dx * t, g.pz[a] + dz * t, road_y(g, e, s), dz.atan2(dx))
}

/// is a car on edge f at sf in the grid of a car on edge e at se? (the encoder's call: straight-line distance, height
/// of the other car, its distance ahead along my heading)
fn sees(g: &World, t: &V4Tables, e: usize, se: f64, f: usize, sf: f64) -> bool {
    let (x, z, _, h) = at(g, e, se);
    let (xj, zj, yj, _) = at(g, f, sf);
    let (dx, dz) = (xj - x, zj - z);
    t.same_surface(g, e, se, f, dx.hypot(dz), yj, dx * h.cos() + dz * h.sin())
}

/// sample points every 5 m: (edge, s, x, z, y)
fn samples(g: &World, keep: impl Fn(usize) -> bool) -> Vec<(usize, f64, f64, f64, f64)> {
    let mut v = Vec::new();
    for e in 0..g.edge_count {
        if !keep(e) { continue; }
        let len = g.e_length[e]; let n = (len / 5.0).ceil() as usize;
        for k in 0..=n { let s = (k as f64 * 5.0).min(len); let (x, z, y, _) = at(g, e, s); v.push((e, s, x, z, y)); }
    }
    v
}

/// pairs of points of `a` and `b` within `r` m in plan and `dy_min` m apart in height: (ea, sa, eb, sb, dy)
fn stacked(a: &[(usize, f64, f64, f64, f64)], b: &[(usize, f64, f64, f64, f64)], r: f64, dy_min: f64) -> Vec<(usize, f64, usize, f64, f64)> {
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (k, p) in b.iter().enumerate() { grid.entry(((p.2 / 10.0).floor() as i64, (p.3 / 10.0).floor() as i64)).or_default().push(k); }
    let mut out = Vec::new();
    for p in a {
        let (cx, cz) = ((p.2 / 10.0).floor() as i64, (p.3 / 10.0).floor() as i64);
        for dx in -1..=1 { for dz in -1..=1 {
            let Some(l) = grid.get(&(cx + dx, cz + dz)) else { continue };
            for &k in l { let q = &b[k]; if q.0 != p.0 && (q.2 - p.2).hypot(q.3 - p.3) < r && (q.4 - p.4).abs() >= dy_min { out.push((p.0, p.1, q.0, q.1, q.4 - p.4)); } }
        } }
    }
    out
}

#[test]
fn grid_sees_my_road_surface_only() {
    let Some(g) = world() else { return };
    let t0 = std::time::Instant::now();
    let t = V4Tables::for_sim_world(&g);
    let lane_km: f64 = (0..g.edge_count).map(|e| g.e_length[e] * g.e_lanes[e].max(1) as f64).sum::<f64>() / 1000.0;
    eprintln!("world: {} nodes, {} edges, {:.0} lane-km; v4 tables in {:.2} s: neighbourhood {} words ({:.1} per edge, {:.1} MB), {} traffic buckets ({:.1} MB)",
        g.node_count, g.edge_count, lane_km, t0.elapsed().as_secs_f64(), t.nb_words.len(), t.nb_words.len() as f64 / g.edge_count as f64,
        (t.nb_words.len() + t.nb_start.len()) as f64 * 4e-6, t.tb_n, t.tb_n as f64 * 12e-6);
    let bridge = |e: usize| g.e_is_bridge.get(e).copied().unwrap_or(false);

    // stacked decks: the Bay Bridge west span (the two 5-lane bridge edges > 2.5 km west of Yerba Buena Island,
    // x < -19000: upper deck westbound over lower deck eastbound, ~4 m apart in plan, 10..17 m in height)
    let span: Vec<usize> = (0..g.edge_count).filter(|&e| bridge(e) && g.e_lanes[e] == 5 && g.e_length[e] > 2500.0 && at(&g, e, 0.5 * g.e_length[e]).0 < -19000.0).collect();
    assert_eq!(span.len(), 2, "Bay Bridge west span decks: {span:?}");
    let deck = samples(&g, |e| span.contains(&e));
    let decks = stacked(&deck, &deck, 8.0, 6.0);
    let seen = decks.iter().filter(|d| sees(&g, &t, d.0, d.1, d.2, d.3)).count();
    let dys: Vec<f64> = decks.iter().map(|d| d.4.abs()).collect();
    let (dmin, dmax) = dys.iter().fold((f64::INFINITY, 0f64), |a, &x| (a.0.min(x), a.1.max(x)));
    // the same deck 100 m ahead is seen
    let same = span.iter().filter(|&&e| sees(&g, &t, e, 1000.0, e, 1100.0)).count();
    eprintln!("Bay Bridge west span: decks {span:?}; {} point pairs one above the other (dy {dmin:.1}..{dmax:.1} m); other deck seen: {seen}; same deck 100 m ahead seen: {same} / 2", decks.len());
    assert!(decks.len() >= 200, "decks not found over each other: {}", decks.len());
    assert_eq!(seen, 0, "a car on the other deck is in the grid");
    assert_eq!(same, 2);
    // any other stacked wide bridge edges (>= 4 lanes, within 8 m in plan, >= 6 m apart)
    let wide: Vec<_> = samples(&g, |e| bridge(e) && g.e_lanes[e] >= 4);
    let other = stacked(&wide, &wide, 8.0, 6.0);
    let seen_o = other.iter().filter(|d| sees(&g, &t, d.0, d.1, d.2, d.3)).count();
    eprintln!("all stacked wide bridge decks: {} point pairs, other level seen: {seen_o}", other.len());
    assert_eq!(seen_o, 0);

    // overpasses: a bridge over a road not on a bridge
    let over: Vec<_> = samples(&g, bridge);
    let under: Vec<_> = samples(&g, |e| !bridge(e));
    let cross = stacked(&under, &over, 2.0, 5.0);
    let mut by_pair: HashMap<(usize, usize), (f64, usize, f64)> = HashMap::new();
    for c in &cross { by_pair.entry((c.0, c.2)).or_insert((c.1, c.2, c.3)); }
    let n = by_pair.len();
    let seen = by_pair.iter().filter(|((e, _), (se, f, sf))| sees(&g, &t, *e, *se, *f, *sf) || sees(&g, &t, *f, *sf, *e, *se)).count();
    eprintln!("overpass crossings (>= 5 m apart): {n}; the other level seen from either: {seen} ({:.2} %)", 100.0 * seen as f64 / n.max(1) as f64);
    assert!(n >= 20, "too few overpasses found: {n}");
    assert!(seen * 20 <= n, "the other level of an overpass seen in {seen} of {n} crossings");

    // steep hills: the car 60..110 m ahead on my edge or the next, |dy| >= 6 m (a 6..10 % grade)
    let (mut hills, mut hill_seen, mut v3_seen) = (0usize, 0usize, 0usize);
    for e in 0..g.edge_count {
        if bridge(e) || g.e_length[e] < 40.0 { continue; }
        let len = g.e_length[e];
        let se = (len - 30.0).max(0.0).min(10.0);
        let (_, _, y0, _) = at(&g, e, se);
        // on my edge
        let mut cand = Vec::new();
        if len > se + 60.0 { cand.push((e, (se + 100.0).min(len))); }
        let n_to = g.e_to[e] as usize;
        for k in g.out_start[n_to]..g.out_start[n_to + 1] {
            let f = g.out_edges[k as usize] as usize;
            if g.e_rev[e] == f as i32 { continue; }
            let d_on = len - se; if d_on < 110.0 && g.e_length[f] > 110.0 - d_on { cand.push((f, 100.0 - d_on.min(100.0))); }
        }
        for (f, sf) in cand {
            let (_, _, yj, _) = at(&g, f, sf);
            if (yj - y0).abs() < 6.0 { continue; }
            hills += 1;
            if sees(&g, &t, e, se, f, sf) { hill_seen += 1; }
            if (yj - y0).abs() < 2.5 { v3_seen += 1; }
        }
    }
    eprintln!("steep hills (leader 60..110 m ahead, |dy| >= 6 m): {hills}; in the grid: {hill_seen}; with the v3 |dy| < 2.5 m rule: {v3_seen}");
    assert!(hills >= 50, "too few steep places found: {hills}");
    assert_eq!(hill_seen, hills, "a car ahead up / down the hill on my road is not in the grid");

    // on-ramps: a car 20 m before the end of a ramp (link) edge, me 40 m before the merge node on the freeway edge
    let (mut ramps, mut ramp_seen) = (0usize, 0usize);
    for f in 0..g.edge_count {
        if !g.e_is_link[f] || g.e_length[f] < 40.0 { continue; }
        let n = g.e_to[f] as usize;
        for k in g.in_start[n]..g.in_start[n + 1] {
            let e = g.in_edges[k as usize] as usize;
            if e == f || g.e_is_link[e] || g.e_lanes[e] < 2 || g.e_length[e] < 60.0 { continue; }
            ramps += 1;
            if sees(&g, &t, e, g.e_length[e] - 40.0, f, g.e_length[f] - 20.0) { ramp_seen += 1; }
        }
    }
    eprintln!("on-ramp merges: {ramps}; the ramp car in the grid: {ramp_seen}");
    assert!(ramps >= 20, "too few ramps found: {ramps}");
    assert_eq!(ramp_seen, ramps, "a car on a ramp merging into my road is not in the grid");
}

