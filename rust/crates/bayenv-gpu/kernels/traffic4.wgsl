// Input version 4 (bayenv-sim obs_v4.rs TrafficAgg): per (edge, lane, 25 m bucket) cars, speed sum and slowest speed
// in cm/s, from the state after the step, shared by every car's traffic-ahead inputs (perceive4.wgsl). Integers with
// atomics: the same numbers as the CPU in any order. tbk: 3 words per bucket (count, speed sum, min speed).
// v4tab: [E + 1 neighbourhood starts | neighbourhood words | E x (bucket start, buckets per lane)] at V4_TB_OFF.
// Injected: V4_TB_OFF, V4_TB_N
// #include common.wgsl

@group(1) @binding(0) var<storage, read> veh: array<Veh>;
@group(1) @binding(1) var<storage, read> v4tab: array<u32>;
@group(1) @binding(2) var<storage, read_write> tbk: array<atomic<u32>>;

@compute @workgroup_size(256)
fn tclear(@builtin(global_invocation_id) g: vec3u) {
  let k = g.x; if (k >= V4_TB_N) { return; }
  atomicStore(&tbk[3u * k], 0u); atomicStore(&tbk[3u * k + 1u], 0u); atomicStore(&tbk[3u * k + 2u], 0xffffffffu);
}

@compute @workgroup_size(256)
fn tcount(@builtin(global_invocation_id) g: vec3u) {
  let j = g.x; if (j >= P.cap) { return; }
  let v = veh[j]; if (v.state != DRIVING && v.state != CRASHED) { return; }
  let e = v.edge; let nl = max(eLanes(e), 1u);
  let l = min(vLane(v), nl - 1u);
  let nb = v4tab[V4_TB_OFF + 2u * e + 1u];
  let b = min(u32(max(v.s, 0.0) / 25.0), nb - 1u);
  let k = v4tab[V4_TB_OFF + 2u * e] + l * nb + b;
  var cm = 0u; if (v.state == DRIVING) { cm = u32(max(v.speed, 0.0) * 100.0 + 0.5); }
  atomicAdd(&tbk[3u * k], 1u); atomicAdd(&tbk[3u * k + 1u], cm); atomicMin(&tbk[3u * k + 2u], cm);
}
