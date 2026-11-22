// bayenv-gpu model patch of src/gpu/kernels/ops.wgsl, wreck flow (DECISIONS.md 51; the host prepends
// `const MF_TOW_S: bool`). GpuOptions::single_lane_squeeze: TOW_SHOULDER's a = the shoulder position the host chose
// (f32 bits; behind any wreck already on the shoulder there, bayenv-sim contacts.rs shoulder_free_s), 0 = the JS clamp.
//#orig tow-s
        veh[i].s = min(eLength(veh[i].edge) - 15.0, max(15.0, veh[i].s));
//#end
//#patch tow-s
        veh[i].s = min(eLength(veh[i].edge) - 15.0, max(15.0, veh[i].s));
        if (MF_TOW_S && o.z != 0u) { veh[i].s = bitcast<f32>(o.z); }
//#end
