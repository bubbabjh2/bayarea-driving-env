// bayenv-gpu model patch of the junction-yield stage (src/gpu/kernels/jyield.wgsl), with GpuOptions::junction_obstacle
// (the host prepends `const MF_JUNC_OBST: bool`): the junction-conflict obstacle of bayenv-sim's obs v2 encoder
// (obs_v2.rs: adjust.js `junctionObs` as a stopped obstacle in the own-ahead slot, inputs 8 / 9). The CPU puts
// max(0, conflict distance - 2) into the own-ahead gap when the conflicting body is stopped or reaches the conflict
// point within the car's own time to it + 2 s (my_t = (distance + length) / max(v, 1)); the JS GPU never did, so a car
// at a busy box saw a free lane ahead where the CPU saw an obstacle. junctionInputs stores that gap (raw metres, 1e9
// none) and the step it was computed in into `jobst` (4 words per slot; word 2 = the obstacle car + 1 with
// junction_priority, kernels/junction_priority.wgsl; allocated with the flag; every ctl word is
// taken); kernels/model_sense.wgsl puts it into input 8 / 9 after the neighbours, as the CPU does.
//#orig junction-obstacle-bind
@group(1) @binding(3) var<storage, read_write> inputs: array<f32>;
//#end
//#patch junction-obstacle-bind
@group(1) @binding(3) var<storage, read_write> inputs: array<f32>;
@group(1) @binding(4) var<storage, read_write> jobst: array<u32>;
//#end
//#orig junction-obstacle
  inputs[b + 4u] = select(1.0, clamp(mouth / 60.0, 0.0, 1.0), mouth < 1e8);
}
//#end
//#patch junction-obstacle
  inputs[b + 4u] = select(1.0, clamp(mouth / 60.0, 0.0, 1.0), mouth < 1e8);
  if (MF_JUNC_OBST) {
    var jg = 1e9;
    if (dist < 1e8) { let myT = (dist + pi.length) / max(v.speed, 1.0); if (stopped || ttc < myT + 2.0) { jg = max(0.0, dist - 2.0); } }
    jobst[4u * i] = bitcast<u32>(jg); jobst[4u * i + 1u] = simStep();
  }
}
//#end
// MF_CHAIN_YIELD (GpuOptions::chain_yield, low-density failure census 2026-11-27): a car on the connector of one
// junction whose route's next edge ends at another junction so close that the car could not stop for it after leaving
// the connector (its comfortable stopping distance v^2 / (2 maxDecel) + v * 0.3 s pedal delay exceeds the distance
// from the connector end to that edge's stop line) gets the next junction's give-way decision now: yieldJ is run for
// the next movement with my position projected onto the short edge, and when I must give way the stop line of the
// short edge becomes the junction obstacle in the own-ahead inputs (jobst), as a stopped body there would. Without it
// the yield for the second junction exists only in the few metres of the short edge outside both boxes, so cars on
// 5-25 m edges between close junctions entered the second box at speed with no input (census: 29 % of the 100k
// crashed vehicles, 1217 distinct nodes).
//#orig chain-yield
    junctionInputs(i, v, pi);
//#end
//#patch chain-yield
    junctionInputs(i, v, pi);
    if (MF_CHAIN_YIELD && MF_JUNC_OBST) { chainYield(i, v2, pi); }
//#end
//#orig chain-yield-fn
fn boxBusyJ(i: u32, mu: u32) -> bool {
//#end
//#patch chain-yield-fn
const CHAIN_PEDAL_DELAY: f32 = 0.3;   // fast_reaction pedal delay (DECISIONS 58)
fn chainYield(i: u32, v: Veh, pi: VPar) {
  let mc = vConn(v); if (mc < 0) { return; }
  let mu = u32(mc);
  if (v.routePos + 2u >= pi.routeLen) { return; }
  let n1 = movOutEdge(mu);
  if (n1 != routeEdge(pi, v.routePos + 1u) || !(eSStop(n1) < eLength(n1))) { return; }
  let m2 = jMovement(n1, movOutLane(mu), routeEdge(pi, v.routePos + 2u)); if (m2 < 0) { return; }
  let hl = hlOf(i);
  let stopD = v.speed * v.speed / (2.0 * max(pi.maxDecel, 0.5)) + v.speed * CHAIN_PEDAL_DELAY;
  let win = min(eSStop(n1), movSIn(u32(m2))) - movSOut(mu) - hl;   // stop room once off the connector
  if (win >= stopD) { return; }
  let rem = max(0.0, movSIn(mu) + movLen(mu) - v.s);
  var vv = v; vv.edge = n1; vv.s = movSOut(mu) - rem; vv.leader = -1; vv.routePos = v.routePos + 1u;
  if (!yieldJ(i, vv, pi, u32(m2))) { return; }
  // MF_CHAIN_PARTNER: a car the deadlock breaker sends first does not wait for the partner it creeps past (as jyield)
  if (MF_CHAIN_PARTNER && P.dlBreak != 0u && bitcast<f32>(ctl[i * CW + 33u]) > simTime() && ybJ == bitcast<i32>(ctl[i * CW + 34u])) { return; }
  let g = max(0.0, rem + win - 2.0);
  let o = 4u * i;
  if (jobst[o + 1u] != simStep() || g < bitcast<f32>(jobst[o])) { jobst[o] = bitcast<u32>(g); jobst[o + 1u] = simStep();
    // MF_CHAIN_PARTNER (prototype, capacity-2026-11-27): name the car I give way to (jobst word 2 = car + 1, only when
    // stopped, as junction_priority does) so the deadlock breaker's wait chain can see this obstacle
    if (MF_CHAIN_PARTNER) { var pw = 0u; if (ybJ >= 0 && u32(ybJ) < P.cap && veh[u32(ybJ)].state == DRIVING && veh[u32(ybJ)].speed < 0.5) { pw = u32(ybJ) + 1u; } jobst[o + 2u] = pw; } }
}
fn boxBusyJ(i: u32, mu: u32) -> bool {
//#end
