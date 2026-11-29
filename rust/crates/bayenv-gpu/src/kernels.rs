//! The WGSL kernels of `src/gpu/kernels/` (embedded unchanged at compile time) and the pipeline table of
//! `GPUSim._compile()`. `// #include x.wgsl` lines are resolved like `device.js loadKernelSource`.
use crate::defines::{prefix, ObsMode};

pub const SOURCES: &[(&str, &str)] = &[
    ("act", include_str!("../../../../src/gpu/kernels/act.wgsl")),
    ("build", include_str!("../../../../src/gpu/kernels/build.wgsl")),
    ("collidefns", include_str!("../../../../src/gpu/kernels/collidefns.wgsl")),
    ("common", include_str!("../../../../src/gpu/kernels/common.wgsl")),
    ("contacts", include_str!("../../../../src/gpu/kernels/contacts.wgsl")),
    ("controls", include_str!("../../../../src/gpu/kernels/controls.wgsl")),
    ("courtesy", include_str!("../../../../src/gpu/kernels/courtesy.wgsl")),
    ("density", include_str!("../../../../src/gpu/kernels/density.wgsl")),
    ("hash", include_str!("../../../../src/gpu/kernels/hash.wgsl")),
    ("integrate", include_str!("../../../../src/gpu/kernels/integrate.wgsl")),
    ("junction", include_str!("../../../../src/gpu/kernels/junction.wgsl")),
    ("jyield", include_str!("../../../../src/gpu/kernels/jyield.wgsl")),
    ("leaders", include_str!("../../../../src/gpu/kernels/leaders.wgsl")),
    ("lists", include_str!("../../../../src/gpu/kernels/lists.wgsl")),
    ("ops", include_str!("../../../../src/gpu/kernels/ops.wgsl")),
    ("perceive", include_str!("../../../../src/gpu/kernels/perceive.wgsl")),
    ("physics", include_str!("../../../../src/gpu/kernels/physics.wgsl")),
    ("scan", include_str!("../../../../src/gpu/kernels/scan.wgsl")),
    ("sense", include_str!("../../../../src/gpu/kernels/sense.wgsl")),
    ("spawn", include_str!("../../../../src/gpu/kernels/spawn.wgsl")),
    ("yield", include_str!("../../../../src/gpu/kernels/yield.wgsl")),
];

pub fn raw(name: &str) -> &'static str {
    let n = name.trim_end_matches(".wgsl");
    // diagnostics (kernel experiments): BAYENV_KDIR/<name>.wgsl replaces a source
    if let Ok(d) = std::env::var("BAYENV_KDIR") { if let Ok(t) = std::fs::read_to_string(std::path::Path::new(&d).join(format!("{n}.wgsl"))) { return Box::leak(t.into_boxed_str()); } }
    SOURCES.iter().chain(HOST_SOURCES).find(|(k, _)| *k == n).map(|(_, s)| *s).unwrap_or_else(|| panic!("no kernel source {name}"))
}

/// `loadKernelSource(name)`: the file with every `// #include <file>` line replaced (recursively).
pub fn load(name: &str) -> String { resolve_includes(raw(name)) }

/// Kernels of this crate (`crates/bayenv-gpu/kernels/`): modified copies / helpers, see the header of each file.
pub const HOST_SOURCES: &[(&str, &str)] = &[
    ("contact_args", include_str!("../kernels/contact_args.wgsl")),
    ("step_mark", include_str!("../kernels/step_mark.wgsl")),
    ("collided", include_str!("../kernels/collided.wgsl")),
    ("resolve_fused", include_str!("../kernels/resolve_fused.wgsl")),
    ("sorted", include_str!("../kernels/sorted.wgsl")),
    ("list_args", include_str!("../kernels/list_args.wgsl")),
    ("scan4k", include_str!("../kernels/scan4k.wgsl")),
    ("patches", include_str!("../kernels/patches.wgsl")),
    ("obs_f16", include_str!("../kernels/obs_f16.wgsl")),
    ("cpu_connector_join", include_str!("../kernels/cpu_connector_join.wgsl")),
    ("contact_tangent", include_str!("../kernels/contact_tangent.wgsl")),
    ("contact_order", include_str!("../kernels/contact_order.wgsl")),
    ("spawn_order", include_str!("../kernels/spawn_order.wgsl")),
    ("leaders_order", include_str!("../kernels/leaders_order.wgsl")),
    ("courtesy_order", include_str!("../kernels/courtesy_order.wgsl")),
    ("junction_order", include_str!("../kernels/junction_order.wgsl")),
    ("jyield_order", include_str!("../kernels/jyield_order.wgsl")),
    ("hash_order", include_str!("../kernels/hash_order.wgsl")),
    ("model_contacts", include_str!("../kernels/model_contacts.wgsl")),
    ("model_integrate", include_str!("../kernels/model_integrate.wgsl")),
    ("spawn_clearance", include_str!("../kernels/spawn_clearance.wgsl")),
    ("model_sense", include_str!("../kernels/model_sense.wgsl")),
    ("model_jyield", include_str!("../kernels/model_jyield.wgsl")),
    ("model_leaders", include_str!("../kernels/model_leaders.wgsl")),
    ("model_perceive", include_str!("../kernels/model_perceive.wgsl")),
    ("model_junction", include_str!("../kernels/model_junction.wgsl")),
    ("heading_preview", include_str!("../kernels/heading_preview.wgsl")),
    ("perceive4", include_str!("../kernels/perceive4.wgsl")),
    ("traffic4", include_str!("../kernels/traffic4.wgsl")),
    ("wreck_flow_emit", include_str!("../kernels/wreck_flow_emit.wgsl")),
    ("wreck_flow_leaders", include_str!("../kernels/wreck_flow_leaders.wgsl")),
    ("wreck_flow_junction", include_str!("../kernels/wreck_flow_junction.wgsl")),
    ("wreck_flow_ops", include_str!("../kernels/wreck_flow_ops.wgsl")),
    ("wreck_flow_tow", include_str!("../kernels/wreck_flow_tow.wgsl")),
    ("junction_priority", include_str!("../kernels/junction_priority.wgsl")),
    ("junction_priority_dl", include_str!("../kernels/junction_priority_dl.wgsl")),
    ("knot_breaker", include_str!("../kernels/knot_breaker.wgsl")),
    ("control_inside", include_str!("../kernels/control_inside.wgsl")),
];

/// Lane-list-order variant of a per-car kernel (kernels/sorted.wgsl): the entry `entry` of `src` becomes the
/// function `{entry}_at` and the wrapper entry `{entry}_sorted` is appended.
pub fn sorted_source(src: &str, entry: &str, wg: u32) -> String {
    let sig_g = format!("fn {entry}(@builtin(global_invocation_id) g: vec3u)");
    let sig_li = format!("fn {entry}(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32)");
    let (sig, li) = if src.contains(&sig_li) { (sig_li, true) } else { (sig_g, false) };
    let p = src.find(&sig).unwrap_or_else(|| panic!("sorted_source: no `{sig}`"));
    let attr = src[..p].rfind("@compute").expect("sorted_source: no @compute before the entry");
    let mut out = String::with_capacity(src.len() + 4096);
    out.push_str(&src[..attr]);
    out.push_str(&if li { format!("fn {entry}_at(g: vec3u, li: u32)") } else { format!("fn {entry}_at(g: vec3u)") });
    out.push_str(&src[p + sig.len()..]); out.push('\n');
    if !src.contains("var<storage, read> vidx") { out.push_str(&load("lists")); out.push('\n'); }
    // template sections: //#if G / //#if LI ... //#endif
    let mut keep = true;
    for line in host_raw("sorted").lines() {
        let t = line.trim();
        if let Some(c) = t.strip_prefix("//#if ") { keep = (c == "LI") == li; continue; }
        if t == "//#endif" { keep = true; continue; }
        if keep { out.push_str(&line.replace("ENTRY", entry).replace("WG", &wg.to_string())); out.push('\n'); }
    }
    out
}
pub fn host_raw(name: &str) -> &'static str { HOST_SOURCES.iter().find(|(k, _)| *k == name).map(|(_, s)| *s).unwrap_or_else(|| panic!("no host kernel {name}")) }

/// `// #include <file>` lines of `text` replaced by the files of `src/gpu/kernels/` (recursively).
pub fn resolve_includes(text: &str) -> String {
    text.split('\n').map(|line| {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("//") { let r = rest.trim_start(); if let Some(f) = r.strip_prefix("#include") {
            let f = f.trim(); if !f.is_empty() && f.split_whitespace().count() >= 1 { return load(f.split_whitespace().next().unwrap()); } } }
        line.to_string()
    }).collect::<Vec<_>>().join("\n")
}

/// One compiled pipeline of the sim: (label, source file, entry point, gets the defines prefix).
pub struct KernelSpec { pub label: &'static str, pub file: &'static str, pub entry: &'static str, pub defines: bool }

/// `GPUSim._compile()` order. `junctions` = world has a junction pack, `v3` = obs v3.
pub fn specs(junctions: bool, v3: bool) -> Vec<KernelSpec> {
    let k = |label, file, entry, defines| KernelSpec { label, file, entry, defines };
    let mut v = vec![
        k("build.tick", "build", "tick", true), k("build.clear", "build", "clear", true), k("build.count", "build", "count", true),
        k("build.scatter", "build", "scatter", true), k("build.sortLanes", "build", "sortLanes", true),
        k("scanBlocks", "scan", "scanBlocks", false), k("addSums", "scan", "addSums", false),
        k("leaders", "leaders", "main", true), k("integrate", "integrate", "main", true), k("ops", "ops", "main", true), k("act", "act", "main", true), k("sense", "sense", "main", true),
        k("hash.hclear", "hash", "hclear", true), k("hash.hcount", "hash", "hcount", true), k("hash.hscatter", "hash", "hscatter", true),
        k("contacts.barrier", "contacts", "barrier", true), k("contacts.detect", "contacts", "detect", true), k("contacts.resolve", "contacts", "resolve", true),
        k("contacts.ownClear", "contacts", "ownClear", true), k("contacts.ownMin", "contacts", "ownMin", true), k("contacts.resolveRound", "contacts", "resolveRound", true),
        k("integrate.newPose", "integrate", "newPose", true), k("spawn", "spawn", "spawn", true), k("leave", "spawn", "leave", true),
        k("density.clear", "density", "clearCounts", true), k("density.count", "density", "countCars", true),
        k("density.trafClear", "density", "clearTraffic", true), k("density.trafCount", "density", "countTraffic", true),
    ];
    if junctions {
        v.extend([k("junction.clear", "junction", "jclear", true), k("junction.clearOff", "junction", "jclearOff", true),
            k("courtesy.propose", "courtesy", "propose", true), k("courtesy.apply", "courtesy", "apply", true), k("junction.link", "junction", "jlink", true),
            k("junction.perceive", "junction", "jperceive", true), k("junction.dlFind", "junction", "jdlFind", true), k("junction.dlApply", "junction", "jdlApply", true),
            k("junction.yield", "jyield", "jyield", true), k("junction.reroute", "jyield", "rerouteScan", true)]);
    }
    if v3 { v.push(k("perceive", "perceive", "main", true)); }
    v
}

/// Final source of a kernel as compiled (defines prefix + resolved file).
pub fn source(spec: &KernelSpec, obs: ObsMode, cap: usize) -> String {
    let body = load(spec.file);
    if spec.defines { prefix(obs, cap) + &body } else { body }
}

/// `parseBindings`: `@group(g) @binding(b) var<space[, access]> name`.
#[derive(Clone, Debug, PartialEq)]
pub struct Decl { pub group: u32, pub binding: u32, pub space: String, pub access: String, pub name: String }
/// Storage buffers a kernel binds (WebGPU maxStorageBuffersPerShaderStage counts them over all groups of the stage).
pub fn storage_buffers(code: &str) -> u32 { parse_bindings(code).iter().filter(|d| d.space != "uniform").count() as u32 }
/// The adapter's maxStorageBuffersPerShaderStage against what kernel `label` binds: a clear error before pipeline
/// creation (the device check only requires 10; with steer_delay >= 0 and obs_after_step the sense kernel also binds
/// `actions`, with junction_obstacle `jobst`).
pub fn check_storage_limit(label: &str, code: &str, limit: u32) -> Result<(), String> {
    let n = storage_buffers(code);
    if n > limit {
        return Err(format!("kernel {label} binds {n} storage buffers but the GPU adapter allows {limit} per shader stage (maxStorageBuffersPerShaderStage); \
            the sense kernel's model patches add `actions` (steer_delay >= 0 with obs_after_step) and `jobst` (junction_obstacle): \
            turn those GpuOptions off or use a larger adapter"));
    }
    Ok(())
}
pub fn parse_bindings(code: &str) -> Vec<Decl> {
    let mut out = Vec::new(); let b = code.as_bytes(); let mut i = 0;
    while let Some(p) = code[i..].find("@group(") {
        let s = i + p; i = s + 7;
        let parse_num = |j: &mut usize| -> Option<u32> { let st = *j; while *j < b.len() && b[*j].is_ascii_digit() { *j += 1; } code[st..*j].parse().ok() };
        let mut j = s + 7; let Some(g) = parse_num(&mut j) else { continue }; if b.get(j) != Some(&b')') { continue; } j += 1;
        while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
        if !code[j..].starts_with("@binding(") { continue; } j += 9;
        let Some(bi) = parse_num(&mut j) else { continue }; if b.get(j) != Some(&b')') { continue; } j += 1;
        while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
        if !code[j..].starts_with("var") { continue; } j += 3;
        let (mut space, mut access) = ("handle".to_string(), "read".to_string());
        while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
        if b.get(j) == Some(&b'<') {
            let e = j + code[j..].find('>').unwrap(); let inner: Vec<&str> = code[j + 1..e].split(',').map(|x| x.trim()).collect();
            space = inner[0].to_string(); if inner.len() > 1 { access = inner[1].to_string(); } j = e + 1;
        }
        while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
        let st = j; while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') { j += 1; }
        out.push(Decl { group: g, binding: bi, space, access, name: code[st..j].to_string() }); i = j;
    }
    out
}

/// Text of the function `fn name(` in `src` (to its closing brace): (start, end) byte offsets.
fn find_fn(src: &str, name: &str) -> Option<(usize, usize)> {
    let a = src.find(&format!("fn {name}("))?;
    let open = a + src[a..].find('{')?;
    let mut depth = 0i32;
    for (i, c) in src[open..].char_indices() {
        if c == '{' { depth += 1; } else if c == '}' { depth -= 1; if depth == 0 { return Some((a, open + i + 1)); } }
    }
    None
}
fn sections<'a>(text: &'a str, tag: &str) -> Vec<(&'a str, String)> {
    let mut out = Vec::new(); let mut cur: Option<(&str, Vec<&str>)> = None;
    for line in text.lines() {
        if let Some(n) = line.strip_prefix(tag) { cur = Some((n.trim(), Vec::new())); continue; }
        if line.trim() == "//#end" { if let Some((n, l)) = cur.take() { out.push((n, l.join("\n"))); } continue; }
        if let Some((_, l)) = cur.as_mut() { l.push(line); }
    }
    out
}
/// Apply a text-patch file of this crate (`//#orig id` / `//#patch id` snippet pairs, e.g. kernels/cpu_connector_join.wgsl)
/// to a resolved kernel source; panics unless every original snippet occurs exactly once (a changed upstream kernel).
pub fn patch_text(src: &str, file: &str) -> String {
    let text = host_raw(file);
    let origs = sections(text, "//#orig ");
    let mut out = src.to_string();
    for (name, body) in sections(text, "//#patch ") {
        let orig = &origs.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{file} {name}: no //#orig")).1;
        assert_eq!(out.matches(orig.as_str()).count(), 1, "kernel patch {file} {name}: the original text is not in the source exactly once");
        out = out.replacen(orig.as_str(), &body, 1);
    }
    out
}
/// The model-fix flags of GpuOptions (all false = the JS kernels unchanged; see `GpuOptions` for each).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelFixes {
    pub cpu_connector_join: bool, pub contact_tangent: bool,
    pub wreck_real_mass: bool, pub curvature_dynamics: bool, pub wreck_end_stop: bool, pub contact_episodes: bool,
    pub connector_barrier: bool, pub box_barrier: bool, pub wreck_cross: bool, pub chain_yield: bool, pub brake_hold: bool, pub heavy_brakes: bool, pub barrier_soft_push: bool, pub impact_reverse: bool,
    pub static_hold: bool, pub idle_creep: bool, pub mountable_kerbs: bool, pub lane_drop_hop: bool, pub diverge_giveup: bool, pub hill_rollback: bool,
    /// GpuOptions::obs_after_step (kernels/model_sense.wgsl MF_OBS_AFTER: the delay-compensation window after integrate)
    pub obs_after_step: bool,
    /// GpuOptions::guide_in_box (kernels/model_sense.wgsl MF_GUIDE_BOX)
    pub guide_in_box: bool,
    /// GpuOptions::obs_ring_fix (kernels/model_sense.wgsl MF_RING_FIX)
    pub obs_ring_fix: bool,
    /// GpuOptions::junction_obstacle (kernels/model_jyield.wgsl + model_sense.wgsl MF_JUNC_OBST)
    pub junction_obstacle: bool,
    /// GpuOptions::waits_prev_step (kernels/model_leaders.wgsl)
    pub waits_prev_step: bool,
    /// GpuOptions::box_standstill (kernels/model_junction.wgsl)
    pub box_standstill: bool,
    /// GpuOptions::lane_end_into (kernels/model_leaders.wgsl MF_LANE_END_INTO)
    pub lane_end_into: bool,
    /// GpuOptions::junction_cand_cap (kernels/model_junction.wgsl MF_CAND_CAP)
    pub junction_cand_cap: bool,
    /// GpuOptions::sense_list_behind (kernels/model_sense.wgsl MF_LIST_BEHIND)
    pub sense_list_behind: bool,
    /// GpuOptions::guide_odometer (kernels/model_sense.wgsl MF_GUIDE_ODO)
    pub guide_odometer: bool,
    /// GpuOptions::sector_snap (kernels/model_perceive.wgsl MF_SECTOR_SNAP)
    pub sector_snap: bool,
    /// GpuOptions::guide_stop_spawn (kernels/model_sense.wgsl MF_GUIDE_STOP)
    pub guide_stop_spawn: bool,
    /// GpuOptions::side_lookahead (kernels/model_sense.wgsl MF_SIDE_LOOK)
    pub side_lookahead: bool,
    /// GpuOptions::ramp_merge_visible (kernels/model_leaders.wgsl MF_RAMP_VISIBLE)
    pub ramp_merge_visible: bool,
    /// steer_delay in steps (None = the JS: steering delayed by the reaction time like the pedals)
    pub steer_delay_steps: Option<u32>,
    /// kernels/spawn_clearance.wgsl (spawn.wgsl; the host writes the start index into the spawn-queue entry)
    pub spawn_clearance: bool,
    /// GpuOptions::wreck_lane_core (kernels/wreck_flow_emit.wgsl MF_LANE_CORE, contacts + integrate)
    pub wreck_lane_core: bool,
    /// GpuOptions::wreck_side_pass (kernels/wreck_flow_leaders.wgsl MF_SIDE_PASS)
    pub wreck_side_pass: bool,
    /// GpuOptions::scene_lane_end (kernels/wreck_flow_leaders.wgsl MF_SCENE_END)
    pub scene_lane_end: bool,
    /// GpuOptions::single_lane_squeeze (kernels/wreck_flow_ops.wgsl MF_TOW_S)
    pub single_lane_squeeze: bool,
    /// GpuOptions::deadlock_policy with deadlock_break != 0 (kernels/wreck_flow_junction.wgsl MF_DL_POLICY)
    pub deadlock_policy: bool,
    /// GpuOptions::gradual_tow (kernels/wreck_flow_tow.wgsl MF_GRADUAL_TOW, after model_integrate)
    pub gradual_tow: bool,
    /// GpuOptions::junction_priority (kernels/junction_priority.wgsl MF_JUNC_PRIO, jyield)
    pub junction_priority: bool,
    /// GpuOptions::junction_priority_inputs (kernels/junction_priority.wgsl MF_JUNC_PRIO_IN)
    pub junction_priority_inputs: bool,
    /// GpuOptions::deadlock_inputs with deadlock_break != 0 (kernels/junction_priority.wgsl MF_DL_IN)
    pub deadlock_inputs: bool,
    /// GpuOptions::control_past_stop (kernels/control_inside.wgsl, leaders)
    pub control_past_stop: bool,
}
impl ModelFixes {
    /// every fix on (the GpuOptions default is this with curvature_dynamics, brake_hold and spawn_clearance off: `ModelFixes::default_model()`)
    pub fn default_model() -> ModelFixes { ModelFixes { curvature_dynamics: false, brake_hold: false, spawn_clearance: false, ..ModelFixes::all() } }
    pub fn all() -> ModelFixes {
        ModelFixes { cpu_connector_join: true, contact_tangent: true, wreck_real_mass: true, curvature_dynamics: true, wreck_end_stop: true, contact_episodes: true,
            connector_barrier: true, box_barrier: true, wreck_cross: true, chain_yield: true, brake_hold: true, heavy_brakes: true, barrier_soft_push: true, impact_reverse: true, spawn_clearance: true,
            static_hold: true, idle_creep: true, mountable_kerbs: true, lane_drop_hop: true, diverge_giveup: true, hill_rollback: true, obs_after_step: true, guide_in_box: true, obs_ring_fix: true, junction_obstacle: true, waits_prev_step: true, box_standstill: true, lane_end_into: true, junction_cand_cap: true, sense_list_behind: true, guide_odometer: true, side_lookahead: true, ramp_merge_visible: true, sector_snap: true, guide_stop_spawn: true, wreck_lane_core: true, wreck_side_pass: true, scene_lane_end: true, single_lane_squeeze: true, deadlock_policy: true, gradual_tow: true, junction_priority: true, junction_priority_inputs: true, deadlock_inputs: true, control_past_stop: true, steer_delay_steps: Some(3) }
    }
    /// kernels/model_integrate.wgsl is applied (any of its flags on)
    pub fn integrate_on(&self) -> bool { self.curvature_dynamics || self.wreck_end_stop || self.brake_hold || self.heavy_brakes || self.impact_reverse || self.static_hold || self.idle_creep || self.lane_drop_hop || self.diverge_giveup || self.steer_delay_steps.is_some() || self.hill_rollback }
    /// kernels/model_contacts.wgsl is applied (any of its flags on)
    pub fn contacts_on(&self) -> bool { self.wreck_real_mass || self.contact_episodes || self.connector_barrier || self.box_barrier || self.wreck_cross || self.barrier_soft_push || self.impact_reverse || self.mountable_kerbs || self.hill_rollback }
}
fn mf_consts(pairs: &[(&str, bool)]) -> String { pairs.iter().map(|(n, b)| format!("const MF_{n}: bool = {b};\n")).collect() }
/// Model patches selected by GpuOptions (default off: the JS kernels unchanged) for the kernel file `file`.
/// `file` "contacts" also covers kernels/resolve_fused.wgsl (contacts.wgsl + collidefns.wgsl included unchanged).
pub fn model_patches(src: String, file: &str, m: &ModelFixes) -> String { fuelrange_patch(routefix_patch(giveup_patch(model_patches_outer(src, file, m), file), file), file) }
/// prototype BAYENV_FUELRANGE (see sim.rs fuelrange_on): EV_LOWFUEL b = spawn flag | range (m) << 1
fn fuelrange_patch(s: String, file: &str) -> String {
    if !crate::sim::fuelrange_on() { return s; }
    let rep = |s: String, a: &str, b: &str| -> String { assert_eq!(s.matches(a).count(), 1, "fuelrange patch anchor: {a}"); s.replace(a, b) };
    let rng = |t: &str, f: &str| format!("(min(u32({f} / (litresPerKm({t}, P.fuelPlanSpeed) * P.fuelPlanFactor) * 1000.0), 0x3fffffffu) << 1u)");
    match file {
        "integrate" => rep(s, "emit(EV_LOWFUEL, i, v.edge, 0u);", &format!("emit(EV_LOWFUEL, i, v.edge, {});", rng("pi.typeIdx", "v.fuel"))),
        "spawn" => rep(s, "emit(EV_LOWFUEL, i, e, 1u);", &format!("emit(EV_LOWFUEL, i, e, 1u | {});", rng("q.par.typeIdx", "v.fuel"))),
        _ => s,
    }
}
/// prototype (capacity-2026-11-28): BAYENV_GIVEUP = any of "refuel,junc" (unset = unchanged); see sim.rs giveup_flags
fn giveup_patch(s: String, file: &str) -> String {
    let (refuel, junc) = crate::sim::giveup_flags();
    let rep = |s: String, a: &str, b: &str| -> String { assert_eq!(s.matches(a).count(), 1, "giveup patch anchor: {a}"); s.replace(a, b) };
    match file {
        "integrate" if s.contains("MF_DIVERGE_GIVEUP && P.hasLG") => {
            let s = if refuel { rep(s, "vConn(v) < 0 && v.refuelState == 0u && v.laneEndSide != 0", "vConn(v) < 0 && v.refuelState <= 1u && v.laneEndSide != 0") } else { s };
            if junc { rep(s, "if (o == en0 || i32(o) == eRev(v.edge) || hopMap(v.edge, o).x != 1) { continue; }", "if (o == en0 || i32(o) == eRev(v.edge)) { continue; }") } else { s }
        }
        "ops" if refuel => rep(s, "    case 13u: {", "    case 15u: {
      // BAYENV_GIVEUP=refuel: diverge-giveup re-plan of a car with a planned refuel stop (host giveup_replan).
      // a = routeOff, b = routeLen; routes[a-2] = stop index (i32, -1 = no stop), routes[a-1] = route length.
      if ((routes[o.z] & ROUTE_EDGE_MASK) == veh[i].edge && veh[i].state == DRIVING && veh[i].refuelState <= 1u && vConn(veh[i]) < 0) {
        par[i].routeOff = o.z; par[i].routeLen = o.w; veh[i].routePos = 0u;
        veh[i].routeTotal = bitcast<f32>(routes[o.z - 1u]); veh[i].routeDist = veh[i].s;
        let sp = bitcast<i32>(routes[o.z - 2u]);
        veh[i].stopPos = sp;
        if (sp >= 0) { veh[i].refuelState = 1u; veh[i].flags = (veh[i].flags | F_REFUEL) & ~F_FUELREQ; }
        else { veh[i].refuelState = 0u; veh[i].flags = veh[i].flags & ~F_REFUEL; }
        let v = veh[i]; let t = vTarget(v); if (t >= 0) { veh[i].lanes = packLanes(vLane(v), vLo(v), vHi(v), i32(vLane(v))); }
      }
    }
    case 13u: {"),
        _ => s,
    }
}
/// prototype (capacity-2026-11-29): BAYENV_ROUTEFIX (unset = unchanged; see sim.rs routefix_on). The route ops 9 / 14 / 15
/// accept a route whose first 8 edges contain the car's current edge (it moved on before the op landed): routePos = that
/// index, routeTotal less the edges before it; on a connector the next route edge must be the connector's out-edge (op 9
/// and op 15 also take a car on a connector). A rejected op emits event 24 (slot, GPU routeOff, op << 24 | routeLen) so
/// the host puts its route / station mirror back to what the GPU has.
fn routefix_patch(s: String, file: &str) -> String {
    if file != "ops" || !crate::sim::routefix_on() { return s; }
    assert!(s.contains("case 15u: {"), "BAYENV_ROUTEFIX needs BAYENV_GIVEUP=refuel (op 15)");
    let rep = |s: String, a: &str, b: &str| -> String { assert_eq!(s.matches(a).count(), 1, "routefix patch anchor: {a}"); s.replace(a, b) };
    let s = rep(s, "@compute @workgroup_size(64)", "fn rfMatch(i: u32, off: u32, len: u32) -> i32 {
  let cn = vConn(veh[i]);
  for (var k = 0u; k < min(len, 8u); k = k + 1u) {
    if ((routes[off + k] & ROUTE_EDGE_MASK) == veh[i].edge) {
      if (cn < 0 || (k + 1u < len && (routes[off + k + 1u] & ROUTE_EDGE_MASK) == movOutEdge(u32(cn)))) { return i32(k); }
      return -1;
    }
  }
  return -1;
}
fn rfPre(off: u32, k: u32) -> f32 { var t = 0.0; for (var j = 0u; j < k; j = j + 1u) { t = t + eLength(routes[off + j] & ROUTE_EDGE_MASK); } return t; }
fn rfReject(i: u32, code: u32) { emit(24u, i, par[i].routeOff, (code << 24u) | (par[i].routeLen & 0xffffffu)); }
fn rfLate(i: u32, k: i32, code: u32) { if (k > 0 || vConn(veh[i]) >= 0) { emit(25u, i, u32(k), code); } }
@compute @workgroup_size(64)");
    // op 9 SET_ROUTE_REFUEL
    let s = rep(s, "      if ((routes[o.z] & ROUTE_EDGE_MASK) == veh[i].edge && veh[i].state == DRIVING && veh[i].refuelState == 0u) {
        par[i].routeOff = o.z; par[i].routeLen = o.w; veh[i].routePos = 0u;
        veh[i].stopPos = bitcast<i32>(routes[o.z - 2u]);
        veh[i].routeTotal = bitcast<f32>(routes[o.z - 1u]);", "      let rk = rfMatch(i, o.z, o.w);
      if (rk >= 0 && veh[i].state == DRIVING && veh[i].refuelState == 0u && bitcast<i32>(routes[o.z - 2u]) >= rk) {
        par[i].routeOff = o.z; par[i].routeLen = o.w; veh[i].routePos = u32(rk); rfLate(i, rk, 9u);
        veh[i].stopPos = bitcast<i32>(routes[o.z - 2u]);
        veh[i].routeTotal = bitcast<f32>(routes[o.z - 1u]) - rfPre(o.z, u32(rk));");
    let s = rep(s, "      } else {
        veh[i].flags = veh[i].flags & ~F_FUELREQ;
      }", "      } else {
        veh[i].flags = veh[i].flags & ~F_FUELREQ; rfReject(i, 9u);
      }");
    // op 14 SET_ROUTE
    let s = rep(s, "      if ((routes[o.z] & ROUTE_EDGE_MASK) == veh[i].edge && veh[i].state == DRIVING && veh[i].refuelState == 0u && (cn < 0 || (o.w > 1u && (routes[o.z + 1u] & ROUTE_EDGE_MASK) == movOutEdge(u32(cn))))) {
        par[i].routeOff = o.z; par[i].routeLen = o.w; veh[i].routePos = 0u;
        veh[i].routeTotal = bitcast<f32>(routes[o.z - 1u]); veh[i].routeDist = veh[i].s;
        let v = veh[i]; let t = vTarget(v); if (t >= 0) { veh[i].lanes = packLanes(vLane(v), vLo(v), vHi(v), i32(vLane(v))); }
      }", "      let rk = rfMatch(i, o.z, o.w);
      if (rk >= 0 && veh[i].state == DRIVING && veh[i].refuelState == 0u) {
        par[i].routeOff = o.z; par[i].routeLen = o.w; veh[i].routePos = u32(rk); rfLate(i, rk, 14u);
        veh[i].routeTotal = bitcast<f32>(routes[o.z - 1u]) - rfPre(o.z, u32(rk)); veh[i].routeDist = veh[i].s;
        let v = veh[i]; let t = vTarget(v); if (t >= 0) { veh[i].lanes = packLanes(vLane(v), vLo(v), vHi(v), i32(vLane(v))); }
      } else { rfReject(i, 14u); }");
    // op 15 (giveup / missed re-plan of a refuel car)
    let s = rep(s, "      if ((routes[o.z] & ROUTE_EDGE_MASK) == veh[i].edge && veh[i].state == DRIVING && veh[i].refuelState <= 1u && vConn(veh[i]) < 0) {
        par[i].routeOff = o.z; par[i].routeLen = o.w; veh[i].routePos = 0u;
        veh[i].routeTotal = bitcast<f32>(routes[o.z - 1u]); veh[i].routeDist = veh[i].s;
        let sp = bitcast<i32>(routes[o.z - 2u]);", "      let rk = rfMatch(i, o.z, o.w); let sp0 = bitcast<i32>(routes[o.z - 2u]);
      if (rk >= 0 && veh[i].state == DRIVING && veh[i].refuelState <= 1u) {
        par[i].routeOff = o.z; par[i].routeLen = o.w; veh[i].routePos = u32(rk); rfLate(i, rk, 15u);
        veh[i].routeTotal = bitcast<f32>(routes[o.z - 1u]) - rfPre(o.z, u32(rk)); veh[i].routeDist = veh[i].s;
        let sp = select(-1, sp0, sp0 >= rk);");
    let s = rep(s, "        let v = veh[i]; let t = vTarget(v); if (t >= 0) { veh[i].lanes = packLanes(vLane(v), vLo(v), vHi(v), i32(vLane(v))); }
      }
    }
    case 13u: {", "        let v = veh[i]; let t = vTarget(v); if (t >= 0) { veh[i].lanes = packLanes(vLane(v), vLo(v), vHi(v), i32(vLane(v))); }
      } else { rfReject(i, 15u); }
    }
    case 13u: {");
    s
}
fn model_patches_outer(src: String, file: &str, m: &ModelFixes) -> String {
    let out = model_patches_inner(wreck_flow_patches(src, file, m), file, m);
    match file {
        "integrate" if m.gradual_tow => mf_consts(&[("GRADUAL_TOW", true)]) + &patch_text(&out, "wreck_flow_tow"),
        // junction_priority acts on the junction obstacle (junction_obstacle's injection) and the breaker's wait chain
        "jyield" if m.junction_priority && m.junction_obstacle => mf_consts(&[("JUNC_PRIO", true), ("JUNC_PRIO_IN", m.junction_priority_inputs), ("DL_IN", m.deadlock_inputs)]) + &patch_text(&out, "junction_priority"),
        "junction" if m.junction_priority && m.junction_obstacle && m.deadlock_policy => {
            let s = mf_consts(&[("JUNC_PRIO_DL", true)]) + &patch_text(&out, "junction_priority_dl");
            // prototype (capacity-2026-11-27): BAYENV_KNOT = any of "wait,rot,gap" (unset = unchanged)
            match std::env::var("BAYENV_KNOT") {
                Ok(k) => mf_consts(&[("KNOT_WAIT", k.contains("wait")), ("KNOT_ROT", k.contains("rot")), ("KNOT_GAP", k.contains("gap")), ("KNOT_LONG", k.contains("long"))]) + &patch_text(&s, "knot_breaker"),
                Err(_) => s,
            }
        }
        _ => out,
    }
}
fn model_patches_inner(src: String, file: &str, m: &ModelFixes) -> String {
    match file {
        "integrate" => {
            let src = if m.cpu_connector_join { patch_text(&src, "cpu_connector_join") } else { src };
            if !m.integrate_on() { return src; }
            mf_consts(&[("HEAVY_BRAKES", m.heavy_brakes), ("BRAKE_HOLD", m.brake_hold), ("IMPACT_REVERSE", m.impact_reverse), ("WRECK_END_STOP", m.wreck_end_stop), ("CURVATURE", m.curvature_dynamics), ("STATIC_HOLD", m.static_hold), ("IDLE_CREEP", m.idle_creep), ("LANE_DROP_HOP", m.lane_drop_hop), ("DIVERGE_GIVEUP", m.diverge_giveup), ("ROLLBACK", m.hill_rollback)])
                + &format!("const MF_STEER_DELAY: i32 = {};\n", m.steer_delay_steps.map_or(-1, |k| k as i32))
                + &patch_text(&src, "model_integrate")
        }
        "contacts" => {
            let src = if m.contact_tangent { patch_text(&src, "contact_tangent") } else { src };
            if !m.contacts_on() { return src; }
            mf_consts(&[("WRECK_REAL_MASS", m.wreck_real_mass), ("IMPACT_REVERSE", m.impact_reverse), ("SOFT_PUSH", m.barrier_soft_push), ("EPISODES", m.contact_episodes), ("CONN_BARRIER", m.connector_barrier), ("WRECK_CROSS", m.wreck_cross), ("BOX_BARRIER", m.box_barrier), ("MOUNTABLE_KERBS", m.mountable_kerbs), ("ROLLBACK", m.hill_rollback)])
                + &patch_text(&src, "model_contacts")
        }
        "spawn" if m.spawn_clearance => patch_text(&src, "spawn_clearance"),
        "perceive" if m.sector_snap => format!("const MF_SECTOR_SNAP: bool = {};\n", m.sector_snap) + &patch_text(&src, "model_perceive"),
        "leaders" if m.waits_prev_step || m.lane_end_into || m.ramp_merge_visible => format!("const MF_WAITS_PREV: bool = {};\nconst MF_LANE_END_INTO: bool = {};\nconst MF_RAMP_VISIBLE: bool = {};\n", m.waits_prev_step, m.lane_end_into, m.ramp_merge_visible) + &patch_text(&src, "model_leaders"),
        "junction" if m.box_standstill || m.junction_cand_cap => format!("const MF_BOX_STILL: bool = {};\nconst CAND_SWEPT: u32 = {}u;\nconst CAND_PATH: u32 = {}u;\n", m.box_standstill, if m.junction_cand_cap { 128 } else { 32 }, if m.junction_cand_cap { 128 } else { 48 }) + &patch_text(&src, "model_junction"),
        "jyield" if m.junction_obstacle => format!("const MF_JUNC_OBST: bool = {};\nconst MF_CHAIN_YIELD: bool = {};\nconst MF_CHAIN_PARTNER: bool = {};\n", m.junction_obstacle, m.chain_yield, std::env::var("BAYENV_CHAIN_PARTNER").is_ok()) + &patch_text(&src, "model_jyield"),
        "sense" if (m.steer_delay_steps.is_some() || m.obs_after_step || m.guide_in_box || m.obs_ring_fix || m.junction_obstacle || m.sense_list_behind || m.guide_odometer || m.guide_stop_spawn || m.side_lookahead) && std::env::var("BAYENV_NO_SENSE_PATCH").is_err() =>   // diagnostics: BAYENV_NO_SENSE_PATCH=1 = the JS window
            format!("const MF_STEER_DELAY: i32 = {};\nconst MF_OBS_AFTER: bool = {};\nconst MF_GUIDE_BOX: bool = {};\nconst MF_RING_FIX: bool = {};\nconst MF_JUNC_OBST: bool = {};\nconst MF_LIST_BEHIND: bool = {};\nconst MF_GUIDE_ODO: bool = {};\nconst MF_GUIDE_STOP: bool = {};\nconst MF_SIDE_LOOK: bool = {};\n", m.steer_delay_steps.map_or(-1, |k| k as i32), m.obs_after_step, m.guide_in_box, m.obs_ring_fix, m.junction_obstacle, m.sense_list_behind, m.guide_odometer, m.guide_stop_spawn, m.side_lookahead) + &patch_text(&src, "model_sense"),
        _ => src,
    }
}
/// Wreck-flow patches (DECISIONS.md 51; flags off: the kernels unchanged), applied before the other model patches.
fn wreck_flow_patches(src: String, file: &str, m: &ModelFixes) -> String {
    match file {
        "contacts" | "integrate" if m.wreck_lane_core => mf_consts(&[("LANE_CORE", true)]) + &patch_text(&src, "wreck_flow_emit"),
        "leaders" if m.wreck_side_pass || m.scene_lane_end || m.control_past_stop => {
            let src = if m.control_past_stop { patch_text(&src, "control_inside") } else { src };
            if m.wreck_side_pass || m.scene_lane_end { mf_consts(&[("SIDE_PASS", m.wreck_side_pass), ("SCENE_END", m.scene_lane_end)]) + &patch_text(&src, "wreck_flow_leaders") } else { src }
        }
        "junction" if m.deadlock_policy => mf_consts(&[("DL_POLICY", true)]) + &patch_text(&src, "wreck_flow_junction"),
        "ops" if m.single_lane_squeeze => mf_consts(&[("TOW_S", true)]) + &patch_text(&src, "wreck_flow_ops"),
        _ => src,
    }
}
/// Determinism patches selected by GpuOptions (off: the JS kernels unchanged) for the kernel file `file` (see
/// `model_patches` for "contacts"): kernels/contact_order.wgsl (`deterministic_contacts`), kernels/spawn_order.wgsl
/// (`deterministic_spawn`), kernels/leaders_order.wgsl, courtesy_order.wgsl, junction_order.wgsl, jyield_order.wgsl, hash_order.wgsl
/// (`deterministic_leaders`).
pub fn order_patches(src: String, file: &str, o: &crate::sim::GpuOptions) -> String {
    let src = if o.deterministic_contacts && file == "contacts" { patch_text(&src, "contact_order") } else { src };
    let src = if o.deterministic_spawn && file == "spawn" { patch_text(&src, "spawn_order") } else { src };
    let src = if o.deterministic_leaders && file == "leaders" { patch_text(&src, "leaders_order") } else { src };
    let src = if o.deterministic_leaders && file == "courtesy" { patch_text(&src, "courtesy_order") } else { src };
    let src = if o.deterministic_leaders && file == "junction" { patch_text(&src, "junction_order") } else { src };
    let src = if o.deterministic_leaders && file == "jyield" { patch_text(&src, "jyield_order") } else { src };
    if o.deterministic_leaders && file == "hash" { patch_text(&src, "hash_order") } else { src }
}
/// Claim / commit rounds per step of the deterministic spawn (kernels/spawn_order.wgsl): a spawn or station re-entry
/// that loses its lane to a smaller id tries the lanes left in the next round (the JS kernel: in the same pass), and
/// after the last round in the next step.
pub const DET_ROUNDS: usize = 1;
/// Apply kernels/patches.wgsl to a resolved kernel source: each patched function present in `src` is replaced
/// (panics when its text differs from the original the patch was written for).
pub fn patch(src: &str) -> String {
    let text = host_raw("patches");
    let origs = sections(text, "//#orig ");
    let mut out = src.to_string();
    let skip = std::env::var("BAYENV_NOPATCH").unwrap_or_default();   // diagnostics: comma list of patches to leave out
    for (name, body) in sections(text, "//#patch ") {
        if skip.split(',').any(|x| x == name) { continue; }
        let Some((a, b)) = find_fn(&out, name) else { continue };
        let orig = &origs.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("patch {name}: no //#orig")).1;
        let norm = |x: &str| x.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(norm(&out[a..b]), norm(orig), "kernel patch {name}: the original function changed upstream");
        out.replace_range(a..b, &body);
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn sector_snap_files_aligned_bodies_alike() {
        // a body straight behind with a +-0.1 mm lateral offset: without the snap sectors 7 / 0, with it the same
        use bayenv_sim::obs::{sector_of, snap_left};
        assert_ne!(sector_of(-35.0, snap_left(1e-4, false)), sector_of(-35.0, snap_left(-1e-4, false)));
        assert_eq!(sector_of(-35.0, snap_left(1e-4, true)), sector_of(-35.0, snap_left(-1e-4, true)));
        assert_eq!(sector_of(35.0, snap_left(1e-4, true)), sector_of(35.0, snap_left(-1e-4, true)));
        let m = super::ModelFixes { sector_snap: true, ..super::ModelFixes::default() };
        assert!(super::model_patches(super::load("perceive"), "perceive", &m).contains("snapLeft3(dx * s - dz * c)"));
    }
    #[test]
    fn sense_storage_buffers_checked_against_the_limit() {
        // default model: steer delay + obs_after_step bind `actions`, junction_obstacle `jobst`
        let m = super::ModelFixes::default_model();
        let src = super::model_patches(super::load("sense"), "sense", &m);
        let n = super::storage_buffers(&src);
        let js = super::storage_buffers(&super::load("sense"));
        assert_eq!(n, js + 2, "patched sense: {n} storage buffers, JS {js}");
        assert!(super::check_storage_limit("sense", &src, n).is_ok());
        let e = super::check_storage_limit("sense", &src, n - 1).unwrap_err();
        assert!(e.contains("maxStorageBuffersPerShaderStage") && e.contains("steer_delay"), "{e}");
        eprintln!("sense storage buffers: JS {js}, default model {n}");
    }
    use super::ModelFixes;
    fn only(f: impl Fn(&mut ModelFixes)) -> ModelFixes { let mut m = ModelFixes::default(); f(&mut m); m }
    #[test]
    fn cpu_connector_join_applies() {
        let src = super::load("integrate");
        assert_eq!(super::model_patches(src.clone(), "integrate", &ModelFixes::default()), src);   // flags off: the JS kernel unchanged
        let p = super::model_patches(src.clone(), "integrate", &only(|m| m.cpu_connector_join = true));
        assert!(p.contains("if (sArr > sIn + 0.3 && P.hasLG != 0u)") && !p.contains("if (s > sIn + 0.3 && P.hasLG != 0u)"));
        assert_eq!(super::model_patches(super::load("contacts"), "contacts", &only(|m| m.cpu_connector_join = true)), super::load("contacts"));
    }
    #[test]
    fn order_patches_apply() {
        let on = crate::sim::GpuOptions::default();
        let off = crate::sim::GpuOptions { deterministic_contacts: false, deterministic_spawn: false, deterministic_leaders: false, ..Default::default() };
        for f in ["contacts", "spawn", "leaders", "courtesy", "junction", "jyield", "hash", "integrate"] {
            let src = super::load(f);
            assert_eq!(super::order_patches(src.clone(), f, &off), src, "{f}: flags off = the JS kernel");
            let p = super::order_patches(src.clone(), f, &on);   // panics unless every original snippet is there once
            assert_eq!(p == src, f == "integrate", "{f}");
        }
        let fused = super::resolve_includes(super::host_raw("resolve_fused"));
        assert!(super::order_patches(fused, "contacts", &on).contains("((i + j) & 0x3ffffu)"));
    }
    #[test]
    fn contact_tangent_applies() {
        let src = super::load("contacts");
        assert_eq!(super::model_patches(src.clone(), "contacts", &ModelFixes::default()), src);
        assert_eq!(super::model_patches(super::load("integrate"), "integrate", &only(|m| m.contact_tangent = true)), super::load("integrate"));
        let p = super::model_patches(src.clone(), "contacts", &only(|m| m.contact_tangent = true));
        assert!(p.contains("let tn = tx * c.nx + tz * c.nz;") && !p.contains("if (tl > 1e-6) {"));
        let f = super::resolve_includes(super::host_raw("resolve_fused"));
        assert!(super::model_patches(f, "contacts", &only(|m| m.contact_tangent = true)).contains("let tn = tx * c.nx + tz * c.nz;"));
    }
    #[test]
    fn model_and_order_patches_combine() {
        // the model fixes and the determinism patches touch the same kernels: every combination applies
        let det_on = crate::sim::GpuOptions::default();
        let det_off = crate::sim::GpuOptions { deterministic_contacts: false, deterministic_spawn: false, deterministic_leaders: false, ..Default::default() };
        for mf in [ModelFixes::default(), ModelFixes::default_model(), ModelFixes::all()] {
            for o in [&det_on, &det_off] {
                for f in ["contacts", "integrate", "spawn", "leaders", "courtesy", "junction", "jyield", "hash"] {
                    let _ = super::order_patches(super::model_patches(super::load(f), f, &mf), f, o);
                }
                let fused = super::resolve_includes(super::host_raw("resolve_fused"));
                let _ = super::order_patches(super::model_patches(fused, "contacts", &mf), "contacts", &crate::sim::GpuOptions { deterministic_spawn: false, deterministic_leaders: false, ..o.clone() });
            }
        }
    }
    #[test]
    fn model_fixes_apply() {
        // every patch applies to its file (and the fused resolve), each flag alone and all together
        let all = ModelFixes::all();
        let i = super::model_patches(super::load("integrate"), "integrate", &all);
        assert!(i.contains("const MF_CURVATURE: bool = true;") && i.contains("MF_HEAVY_BRAKES && m > 5000.0"));
        let c = super::model_patches(super::load("contacts"), "contacts", &all);
        assert!(c.contains("const MF_EPISODES: bool = true;") && c.contains("fn connBarrier("));
        let f = super::model_patches(super::resolve_includes(super::host_raw("resolve_fused")), "contacts", &all);
        assert!(f.contains("fn connBarrier("));
        let sp = super::model_patches(super::load("spawn"), "spawn", &all);
        assert!(sp.contains("v.routePos = k0;") && sp.contains("bitcast<f32>(q.p1)"));
        assert_eq!(super::model_patches(super::load("spawn"), "spawn", &ModelFixes::default_model()), super::load("spawn"), "spawn_clearance off: the JS kernel");
        let one: [fn(&mut ModelFixes); 44] = [|m| m.chain_yield = true, |m| m.wreck_cross = true, |m| m.side_lookahead = true, |m| m.ramp_merge_visible = true, |m| m.deadlock_inputs = true, |m| m.diverge_giveup = true, |m| m.control_past_stop = true, |m| m.junction_priority_inputs = true, |m| m.junction_priority = true, |m| m.gradual_tow = true, |m| m.wreck_lane_core = true, |m| m.wreck_side_pass = true, |m| m.scene_lane_end = true, |m| m.single_lane_squeeze = true, |m| m.deadlock_policy = true, |m| m.box_barrier = true, |m| m.lane_drop_hop = true, |m| m.wreck_real_mass = true, |m| m.curvature_dynamics = true, |m| m.wreck_end_stop = true, |m| m.contact_episodes = true,
            |m| m.connector_barrier = true, |m| m.brake_hold = true, |m| m.heavy_brakes = true, |m| m.barrier_soft_push = true, |m| m.impact_reverse = true, |m| m.spawn_clearance = true,
            |m| m.static_hold = true, |m| m.idle_creep = true, |m| m.steer_delay_steps = Some(3), |m| m.mountable_kerbs = true, |m| m.hill_rollback = true, |m| m.obs_after_step = true, |m| m.guide_in_box = true, |m| m.obs_ring_fix = true, |m| m.junction_obstacle = true, |m| m.waits_prev_step = true, |m| m.box_standstill = true, |m| m.lane_end_into = true, |m| m.junction_cand_cap = true, |m| m.sense_list_behind = true, |m| m.guide_odometer = true, |m| m.sector_snap = true, |m| m.guide_stop_spawn = true];
        let se = super::model_patches(super::load("sense"), "sense", &all);
        assert!(se.contains("const MF_STEER_DELAY: i32 = 3;") && se.contains("pending = last sds steps"));
        assert!(se.contains("const MF_SIDE_LOOK: bool = true;") && se.contains("fn sideAheadNext(") && se.contains("sideBehindPrev(v, pi, u32(lc))"), "side_lookahead patch");
        let le = super::model_patches(super::load("leaders"), "leaders", &all);
        assert!(le.contains("const MF_RAMP_VISIBLE: bool = true;") && le.contains("if (!MF_RAMP_VISIBLE && gE2 >= 0.0"), "ramp_merge_visible patch");
        let le0 = super::model_patches(super::load("leaders"), "leaders", &ModelFixes { ramp_merge_visible: true, ..ModelFixes::default() });
        assert!(le0.contains("const MF_RAMP_VISIBLE: bool = true;"), "ramp_merge_visible alone applies the leaders patch");
        assert_eq!(super::model_patches(super::load("sense"), "sense", &ModelFixes::default()), super::load("sense"), "steer_delay off: the JS kernel");
        for f in one { let m = only(f); for file in ["integrate", "contacts", "spawn", "sense", "jyield", "leaders", "junction", "perceive", "ops"] { let _ = super::model_patches(super::load(file), file, &m); } }
    }
}
