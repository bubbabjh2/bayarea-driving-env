// bayenv-gpu model patch of src/gpu/kernels/leaders.wgsl controlObs, junction flow (DECISIONS.md 57;
// GpuOptions::control_past_stop = bayenv-sim extra.rs control_obs with SimOpts::control_past_stop): a car that crossed a
// signal's stop line stays "inside" that intersection (its cluster's other stop lines are not its control) while it is
// still in a junction box or slow (< 2 m/s); the 15 s only run once it moves on. The JS: 15 s after the stop line, so a
// car held in the box saw its own intersection's inner stop line (a divided road's median line, red for it) ahead.
//#orig inside
  if (ins >= 0 && now - bitcast<f32>(ctl[o + 17u]) > 15.0) { ins = -1; }
//#end
//#patch inside
  if (ins >= 0 && (vConn(v) >= 0 || v.speed < 2.0)) { ctl[o + 17u] = bitcast<u32>(now); }
  if (ins >= 0 && now - bitcast<f32>(ctl[o + 17u]) > 15.0) { ins = -1; }
//#end
