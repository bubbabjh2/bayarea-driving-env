// bayenv-gpu model patch of src/gpu/kernels/jyield.wgsl junctionInputs, junction flow (DECISIONS.md 55; the host
// prepends `const MF_JUNC_PRIO: bool`; applied after kernels/model_jyield.wgsl). GpuOptions::junction_priority =
// bayenv-sim obs.rs junction_obs `ob_*` / junction_yields_to_me: inputs 65..67 the nearest conflict (with
// junction_priority_inputs, MF_JUNC_PRIO_IN, DECISIONS.md 57, without a car that waits for me too);
// the junction obstacle (own-ahead injection, `jobst`) leaves out a stopped (driving, < 0.5 m/s) conflicting car j
// that waits for me: I am nearer the conflict point than j's front by more than 0.5 m, or as near and the lower slot;
// when j is on the point only if my front is past it too and I am the lower slot. jobst word 2 = that obstacle car + 1
// (the deadlock breaker's wait partner, kernels/junction_priority_dl.wgsl). MF_DL_IN (deadlock_inputs, DECISIONS.md 63):
// a car the breaker has creep on treats its stopped partner as a car that waits for it.
//#orig vars
  var mouth = 1e9; var dist = 1e9; var ttc = 1e9; var stopped = false;
//#end
//#patch vars
  var mouth = 1e9; var dist = 1e9; var ttc = 1e9; var stopped = false;
  var odist = 1e9; var ottc = 1e9; var ostopped = false; var opart = -1;
//#end
//#orig prio
          if (di < dist) { dist = max(0.0, di); ttc = select(dj / max(0.1, vj.speed), 0.0, onIt); stopped = vj.state != DRIVING || vj.speed < 0.5; }
//#end
//#patch prio
          var waits = false;
          if (vj.state == DRIVING && vj.speed < 0.5) {
            let mine = max(0.0, di); let theirs = max(0.0, dj - hlOf(j));
            if (onIt) { waits = di <= 0.0 && i < j; } else { waits = mine + 0.5 < theirs || (abs(mine - theirs) <= 0.5 && i < j); }
          }
          // MF_DL_IN (deadlock_inputs, DECISIONS.md 63): while the deadlock breaker has me creep on (ctl 33 = until, 34 = the
          // partner), the stopped partner I creep past waits for me (bayenv-sim obs.rs junction_obs, Sim::creep_until)
          if (MF_DL_IN && !waits && vj.state == DRIVING && vj.speed < 0.5 && P.dlBreak != 0u && bitcast<f32>(ctl[i * CW + 33u]) > simTime() && ctl[i * CW + 34u] == j) { waits = true; }
          // MF_JUNC_PRIO_IN (junction_priority_inputs): inputs 65..67 leave it out too
          if (!(waits && MF_JUNC_PRIO_IN) && di < dist) { dist = max(0.0, di); ttc = select(dj / max(0.1, vj.speed), 0.0, onIt); stopped = vj.state != DRIVING || vj.speed < 0.5; }
          if (!waits && di < odist) { odist = max(0.0, di); ottc = select(dj / max(0.1, vj.speed), 0.0, onIt); ostopped = vj.state != DRIVING || vj.speed < 0.5; opart = i32(j); }
//#end
//#orig obst
    if (dist < 1e8) { let myT = (dist + pi.length) / max(v.speed, 1.0); if (stopped || ttc < myT + 2.0) { jg = max(0.0, dist - 2.0); } }
    jobst[4u * i] = bitcast<u32>(jg); jobst[4u * i + 1u] = simStep();
//#end
//#patch obst
    if (odist < 1e8) { let myT = (odist + pi.length) / max(v.speed, 1.0); if (ostopped || ottc < myT + 2.0) { jg = max(0.0, odist - 2.0); } }
    jobst[4u * i] = bitcast<u32>(jg); jobst[4u * i + 1u] = simStep(); jobst[4u * i + 2u] = select(0u, u32(opart + 1), ostopped);
//#end
