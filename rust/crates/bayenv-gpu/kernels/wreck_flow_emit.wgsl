// bayenv-gpu model patch of common.wgsl emitWreck (resolved into contacts.wgsl, resolve_fused and integrate.wgsl), wreck
// flow (DECISIONS.md 51; the host prepends `const MF_LANE_CORE: bool`). GpuOptions::wreck_lane_core = bayenv-sim
// contacts.rs wreck_lanes: lo / hi are the lanes the wreck reaches into further than a lane-centred car clears
// (w / 2 - 0.9 - 0.3 m), its centre lane if none; an off-lane wreck (lane hi < lo; the JS packs hi 255 into the type
// bits) reports lo 1 / hi 0 (no lane). Bits 24..27 carry the centre lane (the host's fallback mask, as the CPU's).
//#orig emit
fn emitWreck(j: u32, v: Veh, typeIdx: u32) {
  emit(10u | (vLo(v) << 8u) | (vHi(v) << 12u) | (typeIdx << 16u), j, v.edge, bitcast<u32>(v.s));
}
//#end
//#patch emit
fn emitWreck(j: u32, v: Veh, typeIdx: u32) {
  if (!MF_LANE_CORE) { emit(10u | (vLo(v) << 8u) | (vHi(v) << 12u) | (typeIdx << 16u), j, v.edge, bitcast<u32>(v.s)); return; }
  let lo = vLo(v); let hi = vHi(v);
  var nlo = 1u; var nhi = 0u;
  if (hi < 128u && hi >= lo) {
    let w = laneWAt(v.edge, v.s); let he = halfExtent(v, par[j]); let clr = 0.5 * w - 0.9 - 0.3;
    nlo = 99u;
    for (var l = lo; l <= hi; l = l + 1u) {
      let ov = min(f32(l + 1u) * w, v.lat + he) - max(f32(l) * w, v.lat - he);
      if (ov > clr) { nlo = min(nlo, l); nhi = max(nhi, l); }
    }
    if (nlo == 99u) { nlo = vLane(v); nhi = vLane(v); }
  }
  emit(10u | ((nlo & 15u) << 8u) | ((nhi & 15u) << 12u) | ((typeIdx & 255u) << 16u) | ((vLane(v) & 15u) << 24u), j, v.edge, bitcast<u32>(v.s));
}
//#end
