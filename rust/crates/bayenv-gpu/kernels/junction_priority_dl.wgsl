// bayenv-gpu model patch of src/gpu/kernels/junction.wgsl waitsJ (the deadlock breaker's wait chain), junction flow
// (DECISIONS.md 55; the host prepends `const MF_JUNC_PRIO_DL: bool`; with deadlock_break and junction_obstacle):
// bayenv-sim leaders.rs break_deadlocks with SimOpts::junction_priority: a policy car with no leader waits for its
// stopped junction-obstacle car (jobst word 2, kernels/junction_priority.wgsl, last step's), so loops the priority
// rule leaves (3+ cars) are broken after deadlock_break s.
//#orig bind
@group(1) @binding(5) var<storage, read> hitems: array<u32>;
//#end
//#patch bind
@group(1) @binding(5) var<storage, read> hitems: array<u32>;
@group(1) @binding(6) var<storage, read> jobst: array<u32>;
//#end
//#orig waits
  return bitcast<i32>(atomicLoad(&ctl[k * CW + 32u]));
}
//#end
//#patch waits
  let y = bitcast<i32>(atomicLoad(&ctl[k * CW + 32u]));
  if (y >= 0 || !MF_JUNC_PRIO_DL || L != -1 || (veh[k].flags & F_POLICY) == 0u) { return y; }
  if (jobst[4u * k + 1u] + 2u >= simStep()) { let q = i32(jobst[4u * k + 2u]) - 1; if (q >= 0 && u32(q) < P.cap && veh[u32(q)].state == DRIVING && veh[u32(q)].speed < 0.5) { return q; } }
  return y;
}
//#end
