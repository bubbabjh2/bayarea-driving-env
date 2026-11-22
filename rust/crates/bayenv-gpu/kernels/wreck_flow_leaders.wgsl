// bayenv-gpu model patch of the leaders stage (src/gpu/kernels/leaders.wgsl), wreck flow (DECISIONS.md 51; the host
// prepends `const MF_SIDE_PASS: bool` / `const MF_SCENE_END: bool`). bayenv-sim leaders.rs is the reference.
// MF_SIDE_PASS (GpuOptions::wreck_side_pass, SimOpts::wreck_side_pass): a wreck ahead in one of my lanes that does not
// reach my body laterally (|lat difference| >= my half extent + its half extent + 0.3 m) is beside my path, not ahead.
//#orig side-pass
    for (var n = 0u; n < 8u; n = n + 1u) { if (pw < 0 || a < 0 || veh[u32(a)].state != CRASHED || veh[u32(a)].s > veh[u32(pw)].s + 0.1) { break; } a = blocking(aheadIn(u32(a), l), l); }
//#end
//#patch side-pass
    for (var n = 0u; n < 8u; n = n + 1u) { if (pw < 0 || a < 0 || veh[u32(a)].state != CRASHED || veh[u32(a)].s > veh[u32(pw)].s + 0.1) { break; } a = blocking(aheadIn(u32(a), l), l); }
    for (var n = 0u; n < 64u; n = n + 1u) {
      if (!MF_SIDE_PASS || a < 0) { break; }
      let va = veh[u32(a)];
      if (va.state != CRASHED || va.edge != e || abs(va.lat - v.lat) < halfExtent(v, pi) + halfExtent(va, par[u32(a)]) + 0.3) { break; }
      a = blocking(aheadIn(u32(a), l), l);
    }
//#end
// MF_SCENE_END (GpuOptions::scene_lane_end, SimOpts::scene_lane_end): my lane closed by an active, non-squeeze scene
// ahead on my edge (within 250 m) is a lane end 5 m before the scene position, its side toward the nearest open lane
// (left first) of the closure (the blocks within 60 m of the nearest one); none when every lane is closed.
//#orig scene-end
  veh[i].laneEndDist = endDist;
  veh[i].laneEndSide = side;
//#end
//#patch scene-end
  if (MF_SCENE_END && vConn(v) < 0 && blockHead(e) != 0u) {
    let myL = i32(vLane(v));
    var rs = 1e9; var bq = blockHead(e);
    for (var n = 0u; n < 64u; n = n + 1u) {
      if (bq == 0u) { break; }
      let r = blockAt(bq - 1u);
      if (r.state == 1u && (r.flags & 1u) == 0u && r.s > si && r.s - si <= 250.0 && ((r.laneMask >> u32(myL)) & 1u) != 0u && r.s < rs) { rs = r.s; }
      bq = r.next;
    }
    if (rs < 1e9) {
      var all = 0u; bq = blockHead(e);
      for (var n = 0u; n < 64u; n = n + 1u) {
        if (bq == 0u) { break; }
        let r = blockAt(bq - 1u);
        if (r.state == 1u && (r.flags & 1u) == 0u && r.s > si && abs(r.s - rs) < 60.0) { all = all | r.laneMask; }
        bq = r.next;
      }
      let nL = i32(eLanes(e)); var open = -1;
      for (var d = 1; d < nL; d = d + 1) {
        if (myL + d < nL && ((all >> u32(myL + d)) & 1u) == 0u) { open = myL + d; break; }
        if (myL - d >= 0 && ((all >> u32(myL - d)) & 1u) == 0u) { open = myL - d; break; }
      }
      let dS = max(0.0, rs - si - 5.0);
      if (open >= 0 && dS < endDist) {
        endDist = dS; side = select(-1, 1, open > myL);
        let tl = vTarget(v);
        let merging = (tl >= 0 && tl != myL && (v.flags & F_POLICY) == 0u) || v.headingRel * f32(side) > 0.04;
        let gg = select(dS - MERGE_ROOM, dS, merging) - hl - 1.0;
        if (gg < gap) { gap = gg; leader = -2; zip = false; }
      }
    }
  }
  veh[i].laneEndDist = endDist;
  veh[i].laneEndSide = side;
//#end
