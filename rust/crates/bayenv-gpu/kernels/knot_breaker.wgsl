// bayenv-gpu model patch of src/gpu/kernels/junction.wgsl (the deadlock breaker), knot breaker (prototype,
// capacity-2026-11-27; the host prepends `const MF_KNOT_WAIT: bool`, `MF_KNOT_ROT: bool`, `MF_KNOT_GAP: bool`;
// applied after junction_priority_dl.wgsl). Off = unchanged.
//   MF_KNOT_WAIT: the wait chain follows the binding constraint: a policy car whose fresh junction obstacle
//     (jobst, nearer than its leader) is a stopped car waits for that car, not for its leader far ahead.
//   MF_KNOT_ROT: the car of a closed wait loop that goes first rotates every 20 s (hash of slot and epoch) instead of
//     always the lowest slot, so a loop whose lowest slot cannot move gets another member tried.
//   MF_KNOT_GAP: a creeping policy car whose blocker is a body overlapping it (gap < 0) sees it 8 m ahead.
//   MF_KNOT_LONG: the wait chain is followed up to 32 hops instead of 10 (kh at 10:30: one 11-car ring, 68 cars behind it).
//#orig waits-head
fn waitsJ(k: u32) -> i32 {
  let L = veh[k].leader; if (L >= 0) { return L; }
//#end
//#patch waits-head
fn knotKey(s: u32) -> u32 {
  if (!MF_KNOT_ROT) { return s; }
  var h = (s ^ (u32(simTime() / 20.0) * 0x9E3779B9u)) * 0x85EBCA6Bu; h = h ^ (h >> 13u); h = h * 0xC2B2AE35u; h = h ^ (h >> 16u);
  return h;
}
fn waitsJ(k: u32) -> i32 {
  let L = veh[k].leader;
  if (L >= 0) {
    if (MF_KNOT_WAIT && (veh[k].flags & F_POLICY) != 0u && jobst[4u * k + 1u] + 2u >= simStep()) {
      let jg = bitcast<f32>(jobst[4u * k]); let q = i32(jobst[4u * k + 2u]) - 1;
      if (q >= 0 && u32(q) < P.cap && jg < veh[k].gap && veh[u32(q)].state == DRIVING && veh[u32(q)].speed < 0.5) { return q; }
    }
    return L;
  }
//#end
//#orig rot
if (wu < lo) { lo = wu; }
//#end
//#patch rot
if (knotKey(wu) < knotKey(lo) || (knotKey(wu) == knotKey(lo) && wu < lo)) { lo = wu; }
//#end
//#orig creepgap
if (vi.leader >= 0) { return min(vi.gap, 3.0); } return 8.0; }
//#end
//#patch creepgap
if (vi.leader >= 0) { if (MF_KNOT_GAP && vi.gap < 0.0) { return 8.0; } return min(vi.gap, 3.0); } return 8.0; }
//#end
//#orig hops
  var seen: array<u32, 10>; var ns = 0u; var k = i; var lo = i; var ok = false;
  for (var n = 0u; n < 10u; n = n + 1u) {
//#end
//#patch hops
  var seen: array<u32, 32>; var ns = 0u; var k = i; var lo = i; var ok = false;
  for (var n = 0u; n < select(10u, 32u, MF_KNOT_LONG); n = n + 1u) {
//#end
