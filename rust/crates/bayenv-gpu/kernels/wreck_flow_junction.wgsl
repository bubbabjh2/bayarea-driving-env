// bayenv-gpu model patch of src/gpu/kernels/junction.wgsl (jdlFind / jdlApply, the deadlock breaker), wreck flow
// (DECISIONS.md 51; the host prepends `const MF_DL_POLICY: bool`). GpuOptions::deadlock_policy = bayenv-sim leaders.rs
// break_deadlocks with SimOpts::deadlock_policy: policy cars take part too, standing still > deadlock_break s (stuckDL; the JS:
// built-in drivers only, 20 s; stuckJ itself, also box_standstill's, keeps 20 s); a policy car going first sees its blocker CREEP_GAP_POLICY (8 m) ahead (a body
// blocker: its real gap, at most 3 m), so a pedal policy creeps through.
//#orig still
fn stuckJ(k: u32) -> bool { let vk = veh[k]; return vk.state == DRIVING && vk.speed < 0.3 && vk.stoppedSince >= 0.0 && simTime() - vk.stoppedSince > 20.0; }
//#end
//#patch still
fn stuckJ(k: u32) -> bool { let vk = veh[k]; return vk.state == DRIVING && vk.speed < 0.3 && vk.stoppedSince >= 0.0 && simTime() - vk.stoppedSince > 20.0; }
fn stuckDL(k: u32) -> bool { if (!MF_DL_POLICY) { return stuckJ(k); } let vk = veh[k]; return vk.state == DRIVING && vk.speed < 0.3 && vk.stoppedSince >= 0.0 && simTime() - vk.stoppedSince > f32(P.dlBreak); }
fn creepGapJ(i: u32) -> f32 { let vi = veh[i]; if (!MF_DL_POLICY || (vi.flags & F_POLICY) == 0u) { return 3.0; } if (vi.leader >= 0) { return min(vi.gap, 3.0); } return 8.0; }
//#end
//#orig stuck-i
  if (!stuckJ(i)) { return; }
//#end
//#patch stuck-i
  if (!stuckDL(i)) { return; }
//#end
//#orig stuck-w
!stuckJ(u32(w))
//#end
//#patch stuck-w
!stuckDL(u32(w))
//#end
//#orig find
  if (P.dlBreak == 0u || veh[i].state != DRIVING || (veh[i].flags & F_POLICY) != 0u) { return; }   // built-in drivers only (sim.js)
//#end
//#patch find
  if (P.dlBreak == 0u || veh[i].state != DRIVING || ((veh[i].flags & F_POLICY) != 0u && !MF_DL_POLICY)) { return; }
//#end
//#orig apply
  if (P.dlBreak == 0u || veh[i].state != DRIVING || (veh[i].flags & F_POLICY) != 0u) { return; }
  let now = simTime();
//#end
//#patch apply
  if (P.dlBreak == 0u || veh[i].state != DRIVING || ((veh[i].flags & F_POLICY) != 0u && !MF_DL_POLICY)) { return; }
  let now = simTime();
//#end
//#orig creep1
    veh[i].leader = -3; veh[i].gap = 3.0; atomicStore(&ctl[i * CW + 28u], NONE);
    return;
//#end
//#patch creep1
    veh[i].gap = creepGapJ(i); veh[i].leader = -3; atomicStore(&ctl[i * CW + 28u], NONE);
    return;
//#end
//#orig creep2
    if (w >= 0 && u32(w) == atomicLoad(&ctl[i * CW + 34u]) && veh[u32(w)].state != CRASHED) { veh[i].leader = -3; veh[i].gap = 3.0; atomicStore(&ctl[i * CW + 28u], NONE); }
//#end
//#patch creep2
    if (w >= 0 && u32(w) == atomicLoad(&ctl[i * CW + 34u]) && veh[u32(w)].state != CRASHED) { veh[i].gap = creepGapJ(i); veh[i].leader = -3; atomicStore(&ctl[i * CW + 28u], NONE); }
//#end
