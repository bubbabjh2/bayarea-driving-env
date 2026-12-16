// bayenv-gpu model patch of src/gpu/kernels/integrate.wgsl (the crashed-car branch), wreck flow (DECISIONS.md 52; the host
// prepends `const MF_GRADUAL_TOW: bool`; applied after kernels/model_integrate.wgsl). GpuOptions::gradual_tow = bayenv-sim
// contacts.rs advance_tows: a wreck the host flagged TOW (32768; TOW_KERB 65536 = no shoulder room) moves toward its
// target lat (the shoulder, -(hw + 0.3); with TOW_KERB its right side at the kerb line, -shoulder + hw + 0.05) at
// 0.5 m/s and turns toward the nearer lane heading at 0.1 rad/s, kinematically; the next step's contacts separate it
// from any body it meets. The host hauls a TOW_KERB wreck away 30 s after the start. Edge frame only.
//#orig tow
      if ((v.flags & F_SCORED) == 0u && (v.flags & (F_COLLIDED | F_STRANDED)) != 0u) {
//#end
//#patch tow
      if (MF_GRADUAL_TOW && (veh[i].flags & 32768u) != 0u && vConn(veh[i]) < 0) {
        let w = veh[i]; let pc = par[i]; let hw = 0.5 * pc.width;
        let sh = select(P.shoulder, P.freewayShoulder, (eFlags(w.edge) & 64u) != 0u);
        let tgt = select(-(hw + 0.3), -sh + hw + 0.05, (w.flags & 65536u) != 0u);
        let dl = clamp(tgt - w.lat, -0.5 * dt, 0.5 * dt);
        var goal = 0.0; if (abs(w.headingRel) > 1.5707963) { goal = select(-3.14159265, 3.14159265, w.headingRel > 0.0); }
        let dh = clamp(goal - w.headingRel, -0.1 * dt, 0.1 * dt);
        if (abs(dl) > 1e-4 || abs(dh) > 1e-4) {
          veh[i].lat = w.lat + dl; veh[i].headingRel = w.headingRel + dh; veh[i].speed = 0.0; veh[i].vLat = 0.0; veh[i].yawRate = 0.0;
          veh[i].lanes = derivedLanes(w.edge, w.s, w.lat + dl, halfExtent(veh[i], pc), -1);
          updatePose(i);
        }
      }
      if ((v.flags & F_SCORED) == 0u && (v.flags & (F_COLLIDED | F_STRANDED)) != 0u) {
//#end
