# Design decisions of the Rust port

The environment was first written in JavaScript: a CPU simulator (`src/sim`) and a WebGPU simulator (`src/gpu`).
This file records the decisions behind the Rust port in `rust/`, with the reasons, the alternatives that were tried
or considered, and the measurements behind them. Measurements are on an Apple M4 Max (10 performance + 4 efficiency
cores) unless stated, mostly on a machine shared with other jobs, so throughput figures are ranges or best-of runs
under the bench lock. Details live in `crates/bayenv-sim/BENCHMARKS.md`, `README.md`, `ARCHITECTURE.md` and
`docs/*.md`.

Each entry: date, decision, why, alternatives, numbers, and one line to say it on camera.

---

## 1. Port the simulator to Rust

- **Date:** 2026-11-20
- **Decision:** Re-implement the JS CPU sim and the host side of the WebGPU sim in Rust (crates `bayenv-world`,
  `bayenv-sim`, `bayenv-gpu`). The GPU kernels stay the same WGSL, run through `wgpu` (Metal on macOS).
- **Why:** Reinforcement learning needs millions of simulated car-steps per second, deterministic runs, and many
  environments in one process. The JS sim runs in one thread per process (Node or a browser) and the GPU sim needs a
  browser tab. Rust gives native speed, real threads with no garbage collector, and precise control of floating-point
  operations, which the bit-exactness goal (entry 3) depends on.
- **Alternatives:** keep JS and run many Node processes (each process loads its own copy of the world, about 1 GB of
  memory, and pays the single-thread cost); C++ (same speed, no memory safety and a harder build for Python users).
- **Numbers:** real world, 100,000 commuters: JS 7.4 steps/s; Rust 26.4 steps/s on one thread, 127 steps/s with the
  parallel phases. Real world, 2,000 commuters, one thread: JS 821 steps/s, Rust 4,920 steps/s.
- **On camera:** "We rewrote the simulator in Rust so it runs natively on every core, about seventeen times faster on
  the big map."

## 2. Python bindings with PyO3 and maturin

- **Date:** 2026-11-20
- **Decision:** Expose the environments to Python as the `bayenv` module (`crates/bayenv-py`), built with PyO3 and
  maturin, with numpy arrays in and out. One `Env` / `VecEnv` API covers both backends (`backend="cpu"` or `"gpu"`).
- **Why:** RL tooling is in Python. PyO3 releases the GIL while the Rust code steps, and maturin produces a normal
  wheel (`pip install`). Actions and observations cross the boundary as contiguous float arrays, no per-car Python
  objects.
- **Alternatives:** a socket or shared-memory server (an extra process and serialisation on every step); ctypes or
  cffi over a C ABI (hand-written glue, no safety on the Rust side).
- **Numbers:** Python `VecEnv(cpu)` with 14 envs x 2,000 commuters: `observe` about 0.05 ms per call; the
  act + step + observe round trip adds about 0.1-0.2 ms on top of the simulation (1.4-2.0 ms per step for all 14 envs).
- **On camera:** "Python calls straight into Rust; the data never gets copied into Python objects."

## 3. The JS simulator is the oracle: bit-exact, not "close enough"

- **Date:** 2026-11-20
- **Decision:** The Rust CPU sim must reproduce the JS sim bit for bit: every per-car field after every step, every
  observation float, every population, route and event. JS `Float32Array` fields are stored as f32 and widened on
  read, JS `Map` iteration order is kept where it is observable, signed zeros and NaN handling follow the JS, and the
  operation order of every expression is the JS one.
- **Why:** It makes the port testable without judgement calls: any difference is a bug, found at the first step and
  field where it appears, instead of a slow statistical drift. It also means behaviour learned on one implementation
  transfers to the other.
- **How it is checked:** `tools/rust/trace.mjs` records a JS run (state of every car every step, observations, actions);
  `trace_check` replays it in Rust and compares every field. `v2_check` does the same for the 70-float observation
  encoder, `tests/population_gen.rs` for generated populations, `jsmath_oracle` for the maths library.
  `rust/tools/make_oracle.sh` regenerates every dump from the JS; with `BAYENV_REQUIRE_ORACLE=1` a missing dump fails
  the tests instead of skipping them.
- **Alternatives:** statistical agreement (mean speeds, crash counts); rejected because it hides real bugs and gives
  no place to start debugging.
- **Numbers:** 61 of 62 scenario x policy runs of the differential matrix bit-exact, plus every saved real-world
  trace (2,000 / 10,000 / 100,000 commuters) and all population runs, serial and parallel. (The 62nd, a random policy
  on the urban scenario with observations, never finished on the JS side.) Every optimisation in this file was
  re-checked against these.
- **On camera:** "The Rust version doesn't just behave like the JavaScript one. It produces the exact same numbers,
  down to the last bit, and we test that on every change."

## 4. Port V8's maths library, including where the CPU fuses multiply and add

- **Date:** 2026-11-20
- **Decision:** `bayenv_world::jsmath` is a statement-by-statement port of V8's fdlibm (`ieee754.cc`): sin, cos,
  tan, atan, atan2, exp, log, tanh, expm1, pow and the rest. It uses a fused multiply-add exactly where clang
  contracts one in V8's arm64 build, and plain multiply then add everywhere else.
- **Why:** `Math.sin` and friends are not exactly specified by JavaScript, and Rust's `f64::sin` calls the platform
  library, which differs in the last bit. One wrong bit in a heading compounds into different trajectories within
  seconds of simulated time.
- **Alternatives:** the system libm (fails bit-exactness); a correctly rounded library such as CORE-MATH (also not
  what V8 computes).
- **Numbers:** 40 million inputs across 19 functions (sim-typical ranges, random bit patterns, special values,
  argument-reduction edges) bit-identical to node 22 on arm64.
- **On camera:** "Even sine and cosine had to be re-implemented exactly the way Chrome's engine computes them,
  including which multiplications the chip fuses."

## 5. Model fixes are flags: on by default, legacy JS behaviour kept for the oracle

- **Date:** 2026-11-20 / 2026-11-21
- **Decision:** When an investigation finds a bug in the JS model, the Rust fix goes behind a flag that defaults to
  on. The flag set to `false` reproduces the JS exactly, and every JS-oracle check runs that way (`SimOpts::js()`,
  `GpuOptions` legacy values). Current fixes:
  - `cpu_connector_join` (GPU): junction connector entry as in the CPU sim (entry 6).
  - `contact_tangent` (GPU): an f32-robust friction tangent in collisions (entry 7).
  - `replan_at_missed_event` (CPU): re-plan a missed turn at the moment it happens (entry 7).
  - `lane_index_snapshot` (CPU): lane-index walks read a car as indexed; fixes an infinite loop (entry 8).
- **Why:** Bit-exactness against the JS (entry 3) and fixing real bugs conflict. Flags keep both: the default
  environment is the corrected model, and the oracle tests still prove the rest of the port exact.
- **Alternatives:** fix the JS too (then all earlier results and the original browser demo change, and there is no
  longer an independent reference); leave the bugs in (the bugs make cars crash into kerbs for no reason).
- **On camera:** "When we found bugs in the original, we fixed them behind a switch, so we can still prove everything
  else matches the original exactly."

## 6. Finding: the GPU sim's cars drifted into kerbs (connector-entry bug)

- **Date:** 2026-11-20
- **Decision:** Make the GPU's junction connector entry use the start-of-step position, as the CPU sim does
  (`cpu_connector_join`, default on).
- **Why:** The WGSL kernel tested the end-of-step position, so above 6 m/s almost every junction entry took a
  re-projection branch meant only for back-to-back junctions. That branch adds a small heading error (up to about
  0.09 rad) that nothing in the dynamics removes, so a car with a straight steering wheel drifts sideways until it
  hits the kerb.
- **Numbers:** 5,000 commuters, 1,200 steps, every car driving straight with constant gas: GPU 1,394 contact rows
  (1,388 of them kerb strikes) against 17 on the CPU. With the fix the two backends agree on crashes and contacts
  (entry 7). Report: `docs/kerb-investigation.md`.
- **On camera:** "One inequality checked the wrong moment in time, and the GPU cars slowly steered themselves into
  the curb."

## 7. Finding: why some cars crashed on only one backend

- **Date:** 2026-11-20
- **Decision:** Two fixes, both flags (entry 5): `contact_tangent` on the GPU and `replan_at_missed_event` on the CPU.
- **Why:** After the kerb fix, 9 agents still crashed on the CPU but not on the GPU. Tracing the first three gave
  two causes, both deterministic:
  - A. The CPU re-planned a missed turn one step late. At the next junction the stale route made the car enter late,
    get re-projected with a 0.2-0.26 rad heading error, and drift into the kerb. The GPU re-plans at the event.
  - B. In a perfectly straight rear-end collision, an f32 subtraction on the GPU produced rounding noise that passed
    as a sideways direction, adding a full friction impulse that spun both wrecks to the kerb. The JS CPU (f64) sees
    no sideways motion.
- **Alternatives:** make the GPU copy the CPU's late re-plan (rejected: it reproduces a bug that causes crashes).
- **Numbers:** 5,000 commuters x 3,000 steps: crashes CPU 76 (6 CPU-only) -> 70 (0 CPU-only, all 70 also on the GPU,
  which has 71); arrivals agree to within 0.00 s of lateness (was 1.75 s). Report: `docs/crash-divergence.md`.
- **On camera:** "The two simulators disagreed about who crashes; each disagreement turned out to be a small bug, and
  after fixing them they agree crash for crash."

## 8. Finding: an infinite loop the JS has too (lane-index snapshot)

- **Date:** 2026-11-21
- **Decision:** `lane_index_snapshot` (default on): the lane-index queries `ahead` / `behind` read a car's edge and
  lanes as they were when the index was built. In addition every lane walk stops after a bounded number of steps.
- **Why:** The observation is computed after the cars have moved but uses the lane index built before. A car that
  had just crossed onto a new edge looked itself up under the new edge, found its own entry, and the junction-yield
  scan asked "who is behind me?" forever. The JS code is the same and would hang on the same state.
- **Numbers:** found by a 28-environment run that hung in one environment at step 460; with the fix it completes.
  The fix changes no simulation state (all traces still bit-exact) and 20 of 3,632 observation rows of the real-map
  reference run.
- **On camera:** "One car on the edge between two roads asked who was behind it, got itself as the answer, and kept
  asking forever. That was in the original code too."

## 9. GPU runs are deterministic by default

- **Date:** 2026-11-20
- **Decision:** `deterministic_contacts`, `deterministic_spawn`, `deterministic_events` and `deterministic_leaders`
  are on by default in the GPU sim: collision priorities come from the pair of cars, lane claims for spawning go
  through bid / commit passes, events are sorted per step, perception reads snapshots. Refuel planning no longer has
  a wall-clock budget by default.
- **Why:** With the original kernels, two runs with the same seed diverged: atomics resolve in whatever order the GPU
  threads arrive. RL experiments need to be repeatable.
- **Numbers:** without the fixes a 10,000-car run first differs at step 333 (one car's speed, last bit) and a
  20,000-commuter run within 20 steps; with them, same-seed runs are bit-identical. Cost: about +8 % GPU time at
  100,000 cars. Report: `docs/determinism.md`.
- **On camera:** "On a graphics card thousands of threads race each other, so we made every race end the same way
  each time."

## 10. Memory-mapped world files

- **Date:** 2026-11-20
- **Decision:** The road network and derived data are stored as binary packs (64-byte aligned sections, xxh3
  checksum) that are memory-mapped and used in place.
- **Why:** The world is large (lane geometry, junctions, a 344 MB GPU world blob). Parsing JSON took seconds, and
  every environment or process would hold its own copy. With mmap the operating system loads pages on demand and
  shares them between processes.
- **Numbers:** `World::load` about 0.06-0.08 s warm; converting it for the CPU sim 0.13 s.
- **On camera:** "The map loads in under a tenth of a second because we never parse it; the file is the data."

## 11. Struct-of-arrays car storage, and a pure physics phase

- **Date:** 2026-11-20
- **Decision:** Cars are stored as one array per field (`VehicleStore`: speed[], lat[], heading[], ...), slots in a
  fixed order. Each step's vehicle physics is a pure function of one car's own fields ("phase A"); the results are
  written back in slot order. Perception that depends on earlier cars runs speculatively in parallel and is re-run
  for a car whose inputs changed.
- **Why:** The JS sim updates cars one after another, and later cars see earlier cars' updates. Running that in
  parallel naively changes results. Splitting out the part that only reads its own car, and committing in the JS
  order, gives the same results on any number of threads.
- **Numbers:** real world, 100,000 commuters: 26.4 steps/s on one thread -> 117-127 steps/s with the parallel phases
  on 14 threads, still bit-exact.
- **On camera:** "Each car's physics only looks at that car, so we can do all of them at once and still apply the
  results in the original order."

## 12. Four cars' physics interleaved on one core

- **Date:** 2026-11-20
- **Decision:** On a single thread the vehicle dynamics of four consecutive cars run interleaved: substep 1 of car A,
  B, C, D, then substep 2 of each, and so on. Each car's arithmetic is unchanged.
- **Why:** Each car's physics is a long chain of dependent operations (10 substeps per step, each with atan, tanh
  and trig calls), so one car leaves most of the core idle waiting for results. Four independent chains keep the
  core busy.
- **Alternatives:** two cars (about the same gain); vectorised maths (entry 16, rejected).
- **Numbers:** per car-step 520 ns -> 400 ns; real 2k single thread about +12 %; 14 envs x 2k about +15 %.
- **On camera:** "One car's physics keeps the processor waiting, so we do four cars at once on the same core."

## 13. Memory per environment: share what the world determines

- **Date:** 2026-11-20
- **Decision:** Everything derived only from the map is built once per world and shared (junction movement tables,
  the router's search graph); the router's scratch state is per thread, not per environment; the lane index only
  allocates storage for roads that have had cars on them.
- **Why:** Many environments per process is how RL throughput scales on a CPU (entry 14), and each environment used
  to carry about 100 MB of copies of map-derived data.
- **Numbers:** memory per environment 95 -> 9.8 MB (2,000 commuters) and 108 -> 24.6 MB (20,000); 14 environments
  2.46 GB -> 1.35 GB in total, of which about 1.2 GB is the shared map.
- **On camera:** "Fourteen copies of the city went down to one copy and fourteen small sets of cars."

## 14. Many independent environments, and how many to run

- **Date:** 2026-11-20 / 2026-11-21
- **Decision:** `VecEnv` runs many independent single-threaded environments on the thread pool. Guidance: run at
  least twice as many environments as threads.
- **Why:** Parallelising inside one environment needs synchronisation many times per step; independent environments
  need none. But an RL loop steps every environment once per call and waits for the slowest one (an efficiency core,
  or a thread the OS paused), so extra environments let fast cores take more of the work.
- **Numbers:** free-running (each environment does all its steps in one task): 14 x 2k 9.2 M car-steps per second,
  28 x 2k 10.0 M, 14 x 20k 5.3 M. Stepped together once per call: 14 x 2k 5.5 M (-40 %), 28 x 2k 8.8 M (-12 %).
  One JS process: about 0.19 M.
- **On camera:** "Stepping fourteen cities in lockstep means always waiting for the slowest; with twenty-eight the
  fast cores just do more of them."

## 15. Population generation: exact, but fast

- **Date:** 2026-11-20
- **Decision:** Generated populations (homes, workplaces, routes, departure times) match the JS generator exactly.
  Workplace snapping uses a k-d tree that returns exactly the node the JS ring search finds (same distance formula,
  same tie-break), and all worker threads share one router graph.
- **Why:** Regional populations spent 85 % of their time in a nearest-node search that scanned the whole bay.
- **Numbers:** San Francisco, 20,000 commuters: JS 377 s; Rust 79 s -> 12 s on one thread, 1.2 s on 14 threads.
  0 mismatches on 320,000 nearest-node test queries; all 38 population checks exact.
- **On camera:** "Building twenty thousand commuters went from six minutes to about a second."

## 16. Rejected: vectorised maths (two-lane NEON fdlibm)

- **Date:** 2026-11-21
- **Decision:** Not used. Bit-exact two-lane NEON versions of atan, tanh and expm1 exist (`bayenv_world::jsmath_x2`,
  verified on 3 million pairs and the V8 oracle), but the simulator keeps the scalar versions.
- **Why:** In isolation the vector atan is 2.1x faster per value (tanh 1.1x). Inside the interleaved physics (entry
  12), which already keeps the core's floating-point units busy, it made things slower or no faster.
- **Numbers:** per car-step 400 ns -> 500 ns (atan and tanh vectorised), 425 ns (atan only), 397 ns (atan with an
  all-vector fast path). The estimated best case had been about 5 % end to end.
- **On camera:** "We built a faster sine for two numbers at a time, and it made the simulator slower, because the
  processor was already busy."

## 17. Rejected: balancing one environment's work across cores

- **Date:** 2026-11-21
- **Decision:** Not used. Each step was split into three pool passes (every environment's first half, the physics of
  all environments as one shared list of 64-car chunks, every environment's second half) so idle cores could help
  slow ones. Results stayed bit-exact.
- **Why rejected:** Each extra barrier waits for its own slowest environment, and the physics results had to move
  between passes.
- **Numbers:** 14 x 2k: 7.8-9.0 M -> 2.0-3.4 M car-steps per second (2-3x slower).
- **On camera:** "We tried letting fast cores help slow ones mid-step; the coordination cost three times more than it
  saved."

## 18. Rejected: other ideas, with their numbers

- **Date:** 2026-11-21
- **Pooled observation encoding** (encode all environments' observations on the shared pool after all have stepped):
  about 8 % slower (1.46 -> 1.60 ms per step for 14 environments).
- **Core pinning** (keep environments on performance cores): macOS has no thread-to-core affinity, only quality-of-
  service classes, and 14 busy threads on 10 performance cores put 4 on efficiency cores regardless. Entry 14 is the
  workaround.
- **Shared sine / cosine argument reduction** (`sincos`, bit-identical): 4 % slower; the angles are mostly small
  enough that there is no reduction to share.
- **Skipping repeated physics substeps** (when a car's state repeats exactly): only 0.8-1.4 % of substeps repeat.
- **Re-ordering cars in memory by road** for cache locality: the slot order is part of the model (the order cars are
  committed and collide in), so results would change.
- **Dropping the lane-key sort** in the lane index: the observation and encoder checks diverged; the layout is
  observable.
- **Caching re-routes** around blocked roads: 512 queries in 3,000 steps of a 20,000-commuter run, none repeated.
- **Allocation-free steps:** 0.35 allocations per car-step, under 1 % of the step time.
- **On camera:** "Most ideas didn't survive measurement, and we kept the numbers to prove it."

## 19. Exactness bugs found by the optimisations themselves

- **Date:** 2026-11-21
- **Decision:** When the parallel or interleaved physics ran ahead of the JS order, a step that might label a car as
  "stuck" falls back to the original order.
- **Why:** The label looks at the cars ahead, which the fast path had already moved; the JS looks at them before
  they move. Only a statistics counter could differ, and only after a car had waited 30 minutes, so none of the saved
  traces hit it. A trace made with a 15-second stuck timeout (5 stuck labels) confirmed the fix in serial, batched
  and parallel modes.
- **On camera:** "Making it faster almost changed a statistic in a case that happens once in thirty minutes, and the
  exact-match tests are what caught it."

## 20. Tests say when they could not check against the JS

- **Date:** 2026-11-21
- **Decision:** The oracle dumps are not in the repository (several GB). Every test that needs them prints
  `SKIPPED <test>: <reason>` and passes, or fails when `BAYENV_REQUIRE_ORACLE=1`. `rust/tools/make_oracle.sh`
  regenerates all of them from the JS with node.
- **Why:** On a fresh clone the equivalence tests used to pass silently without checking anything.
- **On camera:** "A test that can't run now says so out loud, instead of quietly passing."

## 21. Physics model fixes from the audit (one flag each, default on)

- **Date:** 2026-11-21
- **Decision:** The findings of `docs/physics-audit.md` that change outcomes are fixed in both backends. Each fix has
  its own flag: a `SimOpts` field on the CPU, a `GpuOptions` field (a kernel text patch) on the GPU, and a keyword of
  `bayenv.Env`. All are on by default, except `curvature_dynamics` (entry 23). `SimOpts::js()` and the legacy GPU flags turn them off, which gives the JS
  models bit for bit, and every JS-oracle check runs that way. Entries 22–30 cover the fixes one by one;
  `tests/physics_fixes.rs` checks each fix against the JS model and against the physics it restores.
- **Why:** The audit compared the sim with real vehicles and found loopholes an RL agent can exploit (free cornering,
  immovable wrecks, contacts that never count twice). Flags keep the JS model reproducible and let a training run
  switch over in one step.
- **Alternatives:** change the JS too (then the oracle has to be regenerated, and the old runs could no longer be
  reproduced); one master flag (it hides which fix caused a change in a training curve).
- **On camera:** "We audited our physics against real cars, then fixed every bug we found, each behind its own
  switch."
- **Driver check:** with every car driven by a heuristic driver (IDM car following, steering on the heading
  error; 2,000 commuters, 3,000 steps of 0.1 s), crashed vehicles were 4 with the JS model and 7 with these defaults, and 52 cars arrived in both runs.

## 22. Wrecks have mass (`wreck_real_mass`)

- **Date:** 2026-11-21
- **Decision:** In pair contacts a stopped wreck or parked obstacle uses its real mass and moment of inertia. Before,
  the JS gave it infinite mass. Barriers stay immovable.
- **Numbers:** sedan at 50 km/h into a parked sedan: the striker's Δv goes from 49 km/h to 30 km/h (the
  equal-mass value with restitution 0.2 is 30), the wreck moves off at 29 km/h, and momentum along the road is
  conserved within 2 %. A bus at 49 km/h into a parked sedan: the JS stopped it dead; now it carries on at 43 km/h
  and the sedan is thrown at 53 km/h.
- **On camera:** "Every parked car in our city was secretly an immovable wall. Now a bus hitting a sedan pushes it
  out of the way, like it would in real life."

## 23. The road no longer turns the car (`curvature_dynamics`, default off for now)

- **Date:** 2026-11-21
- **Decision:** (Implemented on both backends, **default off** until the lane geometry is smoothed; see
  Consequence.) The car state stays in road coordinates (s, lat, heading relative to the lane), but over a step its
  world heading changes by its own yaw only. After the step, the relative heading is recomputed from the frame at the
  new position: `heading_rel = wrap(frame − (heading_before − yaw))`. This covers curved edges, edge-to-edge hops and
  junction connectors, so the heading jumps at the 2,973 kinked joins (audit finding 8) go away too.
- **Why:** In the JS, the Frenet frame absorbed road curvature: a car with the wheel straight followed every curve.
- **Numbers:** 948 cars held at 108 km/h with steer 0 on empty roads: median peak world lateral acceleration 14.6 g
  → 0. On the 90-degree corner of the `road3` test road at 108 km/h with steer 0, the JS took the turn at a peak of
  95 g; now the car goes straight on. A heading-and-offset tracker takes a 1.7 rad junction turn at 30 km/h with a
  peak of 0.96 g. Rollout scan: 78 heading jumps → 0.
- **Consequence:** drivers must now steer through curves before they reach them. The road polylines have short
  kinks (for example 0.7 rad within 2.5 m), so a driver that only reacts to heading error hits the kerb. The
  heuristic driver used for imitation learning is one such driver. With every car on it (2,000 commuters, 3,000
  steps), crashed vehicles went from 4 (JS model) and 7 (all other fixes) to 706 of 720, and arrivals from 52 to 1.
  The typical crash: a car at 5 m/s meets a lane polyline that turns 0.7 rad within 2.5 m (a radius of about 3.5 m,
  not a real road). It reacts after its reaction time, by which point it has already hit the kerb. Adding a yaw-rate
  feed-forward from the lane-heading change to that driver did not help (698 crashed). So the flag ships off.
  Next: smooth the lane and connector centrelines to realistic minimum radii by road class (done, entry 33), add a
  lane-heading preview to the observation, then turn the flag on once a look-ahead driver drives at JS-level crash
  and arrival rates.
- **Alternatives:** smooth the polylines first (changes the world build and every position); bound the absorbed
  curvature by tyre grip (still free steering below the bound).
- **On camera:** "Our cars were taking freeway-speed right turns at 14 g. The road was secretly turning them. When
  we made the tyres do the work, we found the roads had 3-metre hairpins hiding in them."

## 24. A sliding wreck stops at the end of its road (`wreck_end_stop`)

- **Date:** 2026-11-21
- **Decision:** A crashed car that slides into the end of its edge or connector (where it cannot hop on) now stops
  there with speed 0. Before, it froze in place but kept its speed, which decayed only by tyre friction.
- **Numbers:** a wreck sliding at 25 m/s, 15 m before an edge end: 46 steps pinned at the end with speed in the JS
  (19.5 → 9 m/s at a fixed position), 0 with the fix.
- **On camera:** "A wreck could hit the end of a road and keep 'moving' at 70 km/h without going anywhere."

## 25. Every impact counts, not just the first touch (`contact_episodes`)

- **Date:** 2026-11-21
- **Decision:** A contact episode lasts while a pair (or a car and a barrier) keeps touching. A step is an impact
  if it is the first touch, or if its own Δv is at least `touch_kmh` (1 km/h). Each impact adds its Δv to the
  episode total and reports an event carrying that total. So the disable threshold (10 km/h), the severity and the
  reward all see the true accumulated Δv. Steps with smaller impulses (a resting push) neither add nor report.
- **Why:** The JS reported only the first step of a contact. A car leaning on the kerb could take a 12 km/h strike
  with no event and keep driving.
- **Numbers:** a car leaning on the barrier, then struck at 6 m/s lateral: no event in the JS on the strike step;
  with the fix the strike reports, and the episode total (10.5 km/h) disables the car.
- **Alternatives:** an event on every contact step (floods the log during resting contact); per-step Δv only (a
  long hard scrape never reaches the disable threshold).
- **On camera:** "We found a loophole: if you were already touching the wall, hitting it harder didn't count."

## 26. Junction boxes have walls (`connector_barrier`)

- **Date:** 2026-11-21
- **Decision:** A car on a junction connector meets a wall at its in-edge's kerb lines. The limits are carried in
  the in-edge lateral coordinate that the connector keeps, and the wall normal comes from the connector's tangent at
  the car. The wall uses the same impulse, events and position correction as the edge barrier. It is on by default
  already. It matters most with `curvature_dynamics`: once the frame stops turning the car, a car that misses a turn
  would otherwise wander through the junction box.
- **Numbers:** rollout scan (3,000 commuters, 1,200 steps): teleports of more than 1.5 × speed × dt + 0.5 m go from
  39 (worst 16 m, a car 15 m off its connector snapped back at the exit) to 0.
- **On camera:** "Inside an intersection a car could wander anywhere, then teleport back onto the road."

## 27. Brakes hold a stopped car (`brake_hold`)

- **Date:** 2026-11-21
- **Decision:** Below 0.05 m/s, when the brake force plus the rolling resistance is at least the drive force minus
  the grade force, the car is held at exactly 0 (static friction).
- **Why:** In the JS, below 0.02 m/s the brakes only cancelled the drive, and rolling resistance switched off below
  0.05 m/s. A car could creep under a held brake for ever.
- **Numbers:** on the brake from 0.015 m/s for 60 s: 0.9 m crept in the JS, 0 with the fix. The audit found creep
  in 169–261 of 400 stops per vehicle type, worst 1.2 m per minute.
- **On camera:** "Our parked cars were slowly creeping forward with the brakes on, about a metre a minute."

## 28. Truck and bus brakes calibrated (`heavy_brakes`)

- **Date:** 2026-11-21
- **Decision:** Trucks and buses (mass over 5 t) brake at 4.7 m/s² instead of 6.5 m/s².
- **Numbers:** 100–0 km/h: 59 m → 80 m. Loaded heavy vehicles need about 80 m (FMVSS 121). Sedans and SUVs are
  unchanged (100–0 in 41 m).
- **On camera:** "Our trucks stopped like sports cars. Now a loaded truck needs eighty metres from 100 km/h."

## 29. Barrier contact pushes, it doesn't teleport (`barrier_soft_push`)

- **Date:** 2026-11-21
- **Decision:** The barrier's position correction is at most 0.25 m per step. The JS removed the full penetration
  depth in one step. The wall impulse is unchanged.
- **Numbers:** a car 1.2 m into the barrier: lateral jump in one step 2.2 m in the JS, 0.25 m with the fix.
- **On camera:** "Touching a wall used to teleport you up to two metres sideways."

## 30. Knocked backwards stays backwards (`impact_reverse`)

- **Date:** 2026-11-21
- **Decision:** A crashed car may move backwards after an impact: its speed can go negative, and it slides on locked
  wheels until friction stops it. A driving car still has no reverse gear, so it keeps a backward speed only when the
  same impact disables it. Every "is this wreck still moving" test uses |speed|. A sliding wreck's body-frame
  rotation terms (v·r, −u·r) are applied as an exact rotation. Explicit Euler grew |velocity| by √(1 + (r·h)²) per
  sub-step, so a wreck spinning at 15 rad/s gained speed up to 85 m/s. The JS's clamp of u at ≥ 0 had hidden this.
- **Numbers:** a bus at 50 km/h into a stationary sedan facing it: the sedan slides back at up to 14 m/s with the
  fix; the JS clamped its speed to 0, so it stopped dead on impact.
- **On camera:** "A sedan hit head-on by a bus used to stop dead on the spot. Now it gets shoved backwards."

## 31. Input checks: NaN actions and dt

- **Date:** 2026-11-21
- **Decision:** On the GPU host, NaN action components become 0 before upload, as on the CPU. WGSL `clamp(NaN)` is
  undefined, and Metal returns the lower bound, so a NaN steer became full left lock. `Sim::new`, `GpuSim::new` and
  `bayenv.Env` reject a dt that is not positive and finite.
- **On camera:** "One bad number from the AI used to yank the wheel full left on the GPU."

## 32. Known simplifications we keep

- **Date:** 2026-11-21
- **Decision:** These audit findings are documented but not changed:
  - Trucks do not roll over. Lateral acceleration is limited only by tyre grip, while real trucks tip at about
    0.3–0.4 g.
  - Junction boxes are flat on hills.
  - Kerbs are rigid walls. Real 15 cm kerbs are mountable.
  - Cars have no reverse control: the action space has no reverse gear, so a boxed-in car stays boxed in.
- **Why:** Each one needs either new world data or a change to the action space. None of them let an agent exploit
  the sim the way the fixed findings did.
- **On camera:** "There are still things our sim gets wrong, and we're telling you which ones."

## 33. Smoothed frame geometry for `curvature_dynamics` (`smooth_geometry`, default off)

- **Date:** 2026-11-21
- **Decision:** A second, smoothed copy of the geometry the dynamics follow is derived deterministically at load time
  (`bayenv_world::smooth`, `LoadOptions::smooth_geometry` / `World::smooth_geometry`). It replaces the lane-geometry
  reference polylines (`LaneGeometry` vx / vy / vz / vs / mx / mz) and the junction connector points
  (`JunctionSet.pts`, with `mInfo` firstPt / ptCount). Everything reads them from there: on the CPU `lat_point`,
  `edge_point_dir`, bounds and barriers, `map_lat`, `connector_point`, the connector conflict paths; on the GPU the
  world blob, which is packed from the smoothed world. So positions and frames always agree. The flag is
  `SimOpts::smooth_geometry` / `GpuOptions::smooth_geometry` / `Env(smooth_geometry=True)`. It must match the world
  (`Sim::new` panics, `GpuSim` returns an error) and it needs `curvature_dynamics`. Default off, and `js()` turns it
  off.
  - **Fillets:** every vertex becomes a circular arc tangent to its two segments, sampled every 0.04 rad on edges
    (the lane frame heading is constant along a segment) and 0.1 rad on connectors (`connector_point` blends it).
    Neighbouring fillets split a shared segment max-min fairly. Where the segments are too short, the largest radius
    that fits is used. Runs of short kinks merge into one fillet at the intersection of the outer segments when that
    gives a larger radius. Merging runs in symmetric rounds, so a polyline and its reverse smooth alike.
  - **Joins:** consecutive edges at a pass-through node (no junction box, no other edge bar the twins; 19,763 joins
    in 14,895 chains) are smoothed as one polyline. Both edge ends move to the same arc point and take its normal.
  - **Connectors:** each is re-fitted to the smoothed lanes. Its ends are the smoothed lane points at s_in / s_out,
    their tangents the smoothed lane headings (a 0.5 m lead segment when they are off), and the interior is filleted.
  - **s is preserved:** kept vertices keep their s exactly, and an arc spans the s-range of the polyline it replaces.
    So lengths, s_exit / s_stop, gore points, controls, connector s_in / s_out / lengths / conflict positions and the
    hop maps are unchanged. Inside a fillet the world speed is (arc / replaced polyline) times the s-rate, at most
    about 0.8 on a 90-degree corner, the same kind of distortion the JS lanes already have off the reference line.
- **Radius table** (the target is for the innermost lane centre; the reference line gets the inner lane offset
  added): R = clamp(v² / (g (e + f)), floor, cap), with v the edge's speed limit, f the AASHTO side friction
  (0.35 at 20 km/h, 0.23 at 40, 0.17 at 60, 0.14 at 80, 0.12 at 100, 0.09 at 120) and per class:

  | class | e | floor | cap |
  |---|---|---|---|
  | motorway, trunk | 0.06 | 150 m | 900 m |
  | motorway_link, trunk_link | 0.06 | 30 m | 250 m |
  | primary | 0.04 | 20 m | 150 m |
  | primary_link | 0.04 | 15 m | 80 m |
  | secondary | 0.04 | 15 m | 120 m |
  | secondary_link | 0.04 | 12 m | 60 m |
  | tertiary | 0.02 | 12 m | 60 m |
  | tertiary_link | 0.02 | 12 m | 40 m |
  | unclassified, residential | 0 | 10 m | 15 m |
  | living_street | 0 | 10 m | 12 m |
  | junction connectors | | 12 m | 30 m (min of the in- and out-edge targets) |

  So a 65 mph motorway gets about 480 m, a 35 mph primary about 120 m, and residential streets 15 m. Two caps keep
  the lanes where the roads are. A fillet's apex may move at most 1 m from its vertex (`dev_max`), unless that would
  take the radius below the class floor. It never moves more than 5 m (`dev_hard`), so a hairpin keeps a tight
  radius rather than cutting off its corner. Turns over 2.6 rad (dead-end stubs that turn back) are not filleted.
- **Why (b), load time, and not (a), the world build:** (b) leaves the data files, the manifest, the JS sim and the
  JS oracle untouched. Every JS-oracle check keeps passing as it was, and with the flag off nothing changes, bit for
  bit. It is rebuildable by construction: under a second on the real world, multi-threaded, no cache. (a) would
  change every position in the JS sim and in earlier training runs, needs the 30–60 min oracle regeneration and a
  JS reader for the new data. It also makes "with and without smoothing" a different world rather than a switch.
- **Alternatives:**
  - Clothoid blending: continuous curvature, but the lane frame heading is piecewise constant per segment anyway, and
    an arc gives exact radius guarantees.
  - Laplacian or Chaikin smoothing: moves straight roads and guarantees no radius.
  - Moving the connector mouths (s_in / s_out) to lift junction-turn radii: changes junction data, stop lines and
    conflicts. Rejected, see Consequence.
- **Numbers** (`examples/geom_radius -- ../data [--smooth]`, real world):
  - **Geometry size:** lane vertices 1.93M → 4.59M, connector points 8.68M → 11.75M. 1,051,795 edge fillets, of
    which 34,290 (3.3 %) are fit-limited (largest radius that fits) and 1,383 are not filleted. 2,736,721 connector
    fillets, of which 720,604 (26 %) are fit-limited. Largest apex move on straight-ish roads (fillets turning
    < 0.1 rad): 0.63 m. Largest overall: 5.0 m.
  - **Share of path length tighter than R** (heading change over a 2 m window, every metre; innermost lane centre;
    raw → smoothed):

    | | < 5 m | < 10 m |
    |---|---|---|
    | residential lanes | 0.09 % → 0.02 % | 0.39 % → 0.22 % |
    | motorway_link lanes | 0.05 % → 0.01 % | 0.48 % → 0.04 % |
    | joins, residential | 78.7 % → 0.9 % | 82.8 % → 10.9 % |
    | joins, primary | 5.9 % → 0 | 13.1 % → 0.2 % |
    | connectors, residential | 0.75 % → 0.78 % | 64.9 % → 65.2 % |

    Under 15 m: residential lanes 2.2 % → 1.5 %, motorway 0.27 % → 0. Smoothing trades a metre of 3 m kink for tens of
    metres at the target radius, so the shares between 15 and 60 m grow (residential < 30 m: 3.8 % → 4.3 %).
  - **Tightest point per turning connector** (> 0.3 rad), under 10 m: residential 92.5 % → 92.9 %, primary 82.6 % →
    84.1 %. The vertex census of entry 23, now on the frame geometry: residential lane vertices under 10 m 16.1 % →
    25.2 %. This is not comparable, because the arcs add vertices, and a 15 m arc sampled per vertex counts as
    15 cos(0.02) m; the path-length census above is the measure.
  - **The kink of entry 23** (edge 212045, 1.7 rad within 5.4 m, about 3.2 m): it becomes an arc of about 6 m. It is
    fit-limited by the edge's 5 m dead-end start segment.
  - **Continuity** (`tests/smooth_world.rs`): 42,149 strict lane hops at nodes without a junction box. None has a
    larger lane-point jump than raw; smoothed joins jump at most 7e-7 m. Frame heading steps above 0.1 rad at those
    hops: 16,148 → 3,886 (the rest are merges and diverges, which are not pass-through). Connector entry / exit: at
    most 2.8 mm, and heading 0.094 / 0.056 rad (raw 0.157 / 0.083). s: every edge runs 0 .. length strictly
    increasing, and every connector 0 .. its length.
  - **Rollouts with curvature_dynamics** (`physics_audit sim ../data 3000 1200`, 504 cars spawned), crashed
    vehicles, raw geometry → smoothed:
    - keep policy (curvature off: 30): 419 → 419.
    - pure-pursuit look-ahead driver (`pursuit`, aims 2 m + 0.8 s plus the reaction delay ahead): 313 → 311.
    - Heading jumps over 0.3 rad: 0 in both. Teleports: 0 → 1 (keep, a wreck sliding backwards 7 m off a connector
      centre, 0.6 m) and 2 → 3 (pursuit).
    - S1 (108 km/h, steer 0): 0 g with and without.
  - **cpu_vs_gpu** (curvature on, smoothed): crashed 733 / 733, contacts 1,909 / 1,903, barrier 1,906 / 1,900,
    missed exits 13 / 15, violations 342 / 343. On raw geometry it was 751 / 751.
- **Consequence:** smoothing removes the lane and join kinks: no frame heading steps at joins, and the hairpins hidden
  in the lanes are gone. The crash counts barely move, though, because those kinks were not where these drivers
  crash. About half the crashes are on junction connectors and half in the first metres after one (keep: 208 / 211).
  They happen just after cars spawn at rest 1–5 m before a junction turn and act with their 0.5–1.2 s reaction delay.
  Junction-turn radii (4–9 m) are set by the junction box, not by polyline kinks. For fixed lane points and headings,
  no curve has a smaller maximum curvature than the shorter tangent leg allows (R ≤ leg / tan(turn / 2)). The JS
  builder already fits that arc, so connectors stay fit-limited, and 26 % of their fillets get less than the target.
  Larger turning radii would need the mouths (s_in / s_out) moved back: new junction data. The keep policy's
  ±0.15 rad steering clamp limits it to radii above about 18 m anyway. `curvature_dynamics` still ships off. Turning it
  on needs a driver that slows for junction turns and anticipates its reaction delay.
- **On camera:** "The roads had 3-metre hairpins hiding in them. We rounded every corner to the radius a real road of
  that class would have, and the cars still crashed, at the junctions. Turns that tight are real, and the drivers
  just weren't looking ahead."

## 34. Junction turns a vehicle can make (`junction_radii`), and spawn clearance (`spawn_clearance`), default off

- **Date:** 2026-11-21
- **Decision:** Two companion flags for `curvature_dynamics`, both default off. `SimOpts::js()` leaves them off, so
  every JS-oracle check is unaffected.
  - **`junction_radii`:** `LoadOptions` / `SimOpts` / `GpuOptions` / `Env(junction_radii=True)`; needs
    `smooth_geometry`, must match the world. At load, after the smoothing (`bayenv_world::junction_radii`), every
    turning connector (0.3–2.6 rad) whose arc is below the target is rebuilt as one circular arc with tangent entry
    and exit. Its s_in moves back on the in-edge and its s_out forward on the out-edge until the arc fits.
  - **`spawn_clearance`:** `SimOpts` / `GpuOptions` / `Env(spawn_clearance=True)` (both backends). A car whose first route edge
    leaves less than 18 m (`spawn_clearance_m`) between its spawn point (s_exit) and the junction entry its route
    takes next starts on the next route edge instead, as if it had driven the skipped ones (route position and
    distance set to match). It is its own flag because it changes where cars start on the raw world too.
- **Targets:** by the lower class of the two edges, never below 6 m where it fits.
  - Local streets (residential, unclassified, living_street): 8 m, real corner kerb-return paths of 6–9 m.
  - Arterials (primary to tertiary and their links): 12 m. That is also above a truck's or bus's 11.5 m full-lock
    radius (`examples/turn_feasibility.rs`: sedan 4.3 m, SUV 4.7 m, truck 11.3 m, bus 11.5 m).
  - Freeway system: 15 m.
  - Heavy vehicles get 12 m where they mostly drive. 12 m on every residential corner would move the entries
    another 4–10 m on short blocks and cut far past the kerbs, so local corners keep 8 m (trucks there take them with
    a wider swing, as in reality).
- **Limits on the move:**
  - At most 30 m.
  - Never past another movement's s_in on the same in-lane, or s_out on the same out-lane.
  - Never past the edge's other mouth (s_exit + 1 m / s_stop − 1 m) or its ends.
  - When a limit stops the move, the connector gets the largest radius that fits.
- **Kept consistent:**
  - Rebuilt from the arrays: the movement's s_in / s_out / length (`mF`), its points (s = true metres), and the
    conflict positions. These are recomputed on the new paths with the builder's own `pair_conflict` (754,474), or
    scaled by the length ratio where the paths no longer meet (12,499).
  - Everything that reads those arrays follows: lane index, leaders, yield, controls lookahead, CPU conflict paths,
    the GPU blob.
  - Unchanged: mouths and gores (so edge s_exit / s_stop, stop lines and controls), turn angles, the conflict list,
    hop maps.
  - s_in before the stop line is a state the JS builder already produces: 225,877 movements raw, 324,790 after. The
    sim uses min(s_stop, s_in) in its junction logic, and the controls keep measuring the in-edge s on the connector.
- **Why:** entry 33 showed the junction box bounds a connector's radius at min(tangent leg) / tan(turn / 2), so only
  moving its ends widens the turn. Doing it at load time keeps the data files, the JS and the oracle untouched.
- **Alternatives:**
  - Move the mouths (s_stop / s_exit) instead: shifts stop lines, the controls and every movement of the edge.
  - Compound curves or clothoids within the old ends: they cannot beat the shorter-leg bound.
- **Numbers** (real world, `examples/geom_radius -- ../data --junction-radii`):
  - **Movements:** 394,804 turning connectors.
    - 46,693 already at target.
    - 260,843 rebuilt at target.
    - 69,244 fit-limited: 47,152 by another movement on the same lane, 20,914 by the edge, 1,178 by the 30 m cap.
    - 18,024 not improvable.
    - Largest moves: 30 m back and 30 m forward.
  - **Arc radius (leg fit) per turning connector:** below 6 m 57,960 → 21,852. Below 11.5 m (heavy vehicles)
    365,124 → 280,653, mostly residential corners at their 8 m target.
  - **Tightest point per turning connector** (2 m heading window; < 6 m and < 11.5 m, before → after):

    | class | < 6 m | < 11.5 m |
    |---|---|---|
    | residential | 18.1 % → 3.6 % | 94.2 % → 84.4 % |
    | tertiary | 21.2 % → 8.0 % | 89.8 % → 36.4 % |
    | secondary | 24.6 % → 13.4 % | 87.0 % → 42.9 % |
    | primary | 29.4 % → 16.7 % | 88.0 % → 49.7 % |
    | motorway_link | 24.9 % → 14.9 % | 85.0 % → 38.1 % |

  - **Continuity** (`tests/smooth_world.rs`): 330,087 movements moved, with entry / exit on the lanes within 2.7 mm,
    tangent within 0.017 / 0.015 rad, s 0 .. length. Mouths, gores, turns and the conflict list are unchanged.
  - **Spawn clearance:** 73 of 504 spawns in the rollout start one or more edges further along.
  - **Rollouts** (`physics_audit sim ../data 3000 1200`, curvature on; crashed vehicles of 504):

    | | smoothed | + junction_radii | + spawn_clearance |
    |---|---|---|---|
    | keep policy | 419 | 420 | 415 |
    | pursuit | 311 | 295 | 287 |

    - Pursuit on raw geometry with curvature on: 317. Keep policy, smoothed + spawn_clearance only: 413.
    - Heading jumps: 0. Teleports: 1 (keep) and 6 (pursuit, edge hops after connector exits).
    - Crash sites (pursuit) are now mostly later and faster, on edges after a curve. The car overshoots the end of
      the curve after its 0.5–1.2 s reaction delay and crosses into the far kerb. That is a driver limitation, not
      geometry.
  - **cpu_vs_gpu** (curvature + smooth + junction_radii): crashed 734 / 734, contacts 2,023 / 2,015, barrier
    2,019 / 2,011, missed exits 13 / 15, violations 337 / 337.
- **Heavy vehicles on residential corners:** local corners stay at 8 m, below the truck and bus minimum turning radius
  of about 11.5 m. This is deliberate: real buses and trucks swing wide or crawl around tight corners. In the sim they
  may strike the kerb there.
- **GPU spawn clearance:** `GpuOptions::spawn_clearance` (default off; off = the JS kernels and host unchanged).
  - The host picks the start index while it writes the trip's spawn-queue entry (`host.rs spawn_start`, the CPU's
    `spawn_edge_index` on the same world arrays: f32 s_in / s_exit / s_stop, movements by in-edge in ascending order).
  - It stores the index in the entry's spare word 26 and the skipped route distance (f64 sum, as f32) in word 27.
    `kernels/spawn_clearance.wgsl` makes `spawn.wgsl` (and the `spawn_order.wgsl` claim / commit passes) spawn on that
    route edge at its s_exit, with that route position and distance; the entry lane is chosen against the next route
    edge, as on the CPU.
  - One difference: the CPU runs its synchronous refuel check first and keeps the car on edge 0 when a refuel plan
    replaced the route. GPU refuel plans are asynchronous (made later from the car's current edge), so a GPU car
    always starts on the clearance edge.
  - `cpu_vs_gpu` (curvature + smooth + junction_radii + spawn_clearance, with static_hold / idle_creep / steer_delay):
    all 834 spawns start on the same route position and edge, within 2 m in s; 127 start past route edge 0 on both.
    Crashed 745 / 745, contacts 1,759 / 1,771, missed exits 14 / 18, violations 375 / 376. `Env(backend="gpu", spawn_clearance=True)` works.
- **On camera:** "Our junction corners were tighter than a car can turn. So we moved where each turn starts, until a
  car could follow the curve and a truck could take the big roads."

## 35. A stopped car can pull away; automatics creep (`static_hold`, `idle_creep`)

- **Date:** 2026-11-21
- **Decision:** The first hold (`brake_hold`, entry 27) is replaced and now defaults off. It counted rolling resistance
  as holding force: a car with gas under about 3 % (2 % gas is 112 N of drive against 162 N of rolling resistance for
  a sedan), or with a light gas-plus-brake mix, stayed parked for ever.
  - `static_hold` holds a car below 0.05 m/s only while the brake force alone beats the drive force minus the grade
    force. Rolling resistance holds it only when there is no drive and no brake at all.
  - `idle_creep` gives the drive force a floor at an automatic's idle creep: 4 × the rolling resistance at rest,
    fading to 0 at 2 m/s. With no pedals on the flat a car settles at about 1.5 m/s, and about 7 % brake holds it.
  - Both are on by default on both backends; `SimOpts::js()` and `GpuOptions::js_model()` turn them off. GPU:
    `GpuOptions::static_hold` / `idle_creep` (`kernels/model_integrate.wgsl`, same sub-step as the CPU, so power and
    fuel see the creep force). `tests/pedals.rs` (300 scattered cars, medians): 2 % gas 20.8 m in 20 s, creep
    1.42 m/s, 10 % brake 0.000 m, JS model 0.00 m.
- **Why:** reported by the training side (ENV-REQUESTS #17). With 1,000 commuters, `brake_hold` alone cut arrivals
  from 81.9 % to 69.1 %; 226 of the 264 unfinished cars were still on the road at the end.
- **Numbers:** 20 s from rest with 2 % gas: 0.00 m with the first hold, 23 m now. No pedals: 1.48 m/s creep. 10 %
  brake against the creep: 1 mm. On the brake from 0.015 m/s: still 0 creep (entry 27's test).
- **On camera:** "Our parking brake was so good that cars couldn't drive away. A real automatic creeps forward the
  moment you lift off the brake, so now ours does too."

## 36. Steering has its own, short delay (`steer_delay`)

- **Date:** 2026-11-21
- **Decision:** Commands go through the control ring with each driver's reaction time (0.6–1.8 s). Steering is now
  read from the ring after `steer_delay` (0.15 s, rounded to steps, capped at the reaction delay). The pedals and
  hazard responses keep the full reaction time. A negative `steer_delay` (and `SimOpts::js()`) restores the JS.
- **Why:** following a path is closed-loop control with a neuromuscular lag of about 0.1–0.2 s, not a reaction to
  a surprise. A whole-second steering delay made every curve a crash once the road stopped turning the car
  (`curvature_dynamics`, entry 23). Reported by the training side (ENV-REQUESTS #16).
- **Numbers:** driver with a 1 s reaction time: the first steering response after 0.20 s (dt 0.05; JS 1.05 s), the
  first brake response still after 1.05 s.
- **GPU:** `GpuOptions::steer_delay` (seconds, default 0.15, negative = the JS): the integrate ring read takes the steer
  word round(steer_delay / dt) steps back when that is below the car's delay steps (`kernels/model_integrate.wgsl`).
  `tests/pedals.rs` (median over scattered cars): steer 0.20 s, brake 1.05 s; JS model steer 0.95 s.
- **On camera:** "Our drivers needed a full second to turn the wheel, as if every bend in the road was a surprise."

- **Observation delay compensation follows the steer delay** (bug found with a learned policy, 2026-11-22). obs v2
  inputs 4 / 5 / 41 (lane offset, heading error, steer angle) are predicted by replaying the steering commands not
  applied yet (adjust.js). Both backends replayed the full reaction window, which with `steer_delay` counted the
  already-applied commands twice; the CPU (`obs_v2.rs push_command`, `obs.rs sense_commands`) and the GPU
  (`kernels/model_sense.wgsl`) now replay only the last min(reaction, sds) commands, and v3 input 87 reads the steer at
  the steer delay. The GPU has one more step: its sense runs at the start of a step, before act writes the command
  uploaded for that step, and the action computed from the observation applies a step later; with `steer_delay` the
  replay therefore also appends that in-flight command (`actions[i]`, or the held ring entry), which the CPU encoder
  already has in its window. `steer_delay` −1 keeps both JS-exact. Closed loop through the obs (`tests/closed_loop.rs`,
  a lane keeper on inputs 4 / 5, 1,000 commuters, 150 s), crashed cpu / gpu before → after: 0 s 27 / 156 → 26 / 44,
  0.15 s 55 / 172 → 53 / 50, 0.3 s 23 / 124 → 22 / 32; barrier rows now 50 / 49, 107 / 117, 163 / 157.

## 37. The lane-heading preview on the GPU (`heading_preview`, default off)

- **Date:** 2026-11-21
- **Decision:** `GpuOptions::heading_preview` / `Env(heading_preview=True)` (GPU backend) adds
  `kernels/heading_preview.wgsl`, dispatched after `integrate` in every step. It writes a cap × 4 f32 buffer
  (`hpreview`). Row i is slot i: the road frame's world heading change (rad, wrapped to (−π, π]) between the car's
  position and 5, 10, 20, 40 m further along its planned path, as `bayenv_sim::obs::heading_preview`. Rows of slots
  that are not driving are 0. `GpuSim::heading_preview()` and `Env.heading_preview()` read it back; the GPU returns
  (capacity, 4) float64 and the CPU (n_slots, 4).
- **How:** the kernel walks the same pieces as the CPU, step for step. It follows the current edge or connector, then
  the route: the connector the car's lane takes into the next route edge (any lane as a fallback), or a plain hop.
  The route-position bookkeeping and the 16-hop limit are the same as on the CPU.
  - Connector heading: `connPointJ`. The connector points are f32 in the world data on both backends, so they match.
  - Edge heading: a per-vertex chord angle buffer (`hpdir`), computed on the host in f64 from the same lane-geometry
    vertices the CPU uses. The blob's f32 vertex coordinates (ulp 4–8 mm at 30–60 km from the origin) gave up to
    7e-3 rad of error on short segments; with `hpdir` the error is 2e-6 rad.
- **Layout:** four f32 per slot, distances fixed at `HEADING_PREVIEW_D` = [5, 10, 20, 40] m, kept simple so it can
  become part of the v2 / v3 observation once the feature list is fixed.
- **Numbers** (`tests/heading_preview.rs`: GPU population, then every driving car's edge, connector, s, lane, route
  position and route words copied into a CPU vehicle store and the CPU function evaluated): raw world, 495 cars, max
  |GPU − CPU| 1.3e-6 rad; smoothed + `junction_radii`, 267 cars, 1.4e-6 rad (all under 2.1e-6 in earlier runs).
- **Alternatives:** computing it on the host from a state readback (a cap-sized readback every step); folding it into
  `sense.wgsl` now (it would change the obs layout before the feature list is settled).
## 38. Kerbs can be mounted at walking pace (`mountable_kerbs`)

- **Date:** 2026-11-21
- **Decision:** Barrier contacts were rigid walls everywhere (audit finding 10). Now a contact on a road that is not a
  rigid barrier, with a closing speed under 2 m/s, is a kerb scrape:
  - no rebound, and kerb friction of 0.6;
  - the car may ride up to 0.3 m past the kerb line;
  - one minor contact event per touch, with a Δv capped below the disable threshold, and nothing added to the
    contact episode.
- **What stays rigid:** faster strikes, and every strike on a rigid barrier, behave as before. "Rigid" (`World::rigid_edge`)
  means the freeway system (motorway, trunk and their links, which have barriers or guard rails) and bridges (the
  graph's bridge flag). The world data has no barrier, wall or kerb tags, so road class and the bridge flag stand in
  for them; medians on arterials and walls on city streets are not distinguished. Default on, CPU and GPU;
  `SimOpts::js()` turns it off.
- **Why:** with `curvature_dynamics`, the look-ahead teacher's remaining crashes were almost all low-speed junction kerb
  touches: median 2.5–3.5 m/s with a 0.4–0.5 rad heading error, so about 1–1.5 m/s into the kerb. Each push into a
  rigid kerb is a new impact of 1–2 km/h. With `contact_episodes` the episode total adds them up, so a car steering
  into the kerb crossed the 10 km/h disable threshold after a few steps. These were CRASHED events with an
  accumulated Δv of just over 10 km/h; no single impact came near it.
- **Numbers:** a sedan at 3.5 m/s, 0.45 rad into a residential kerb, steering into it:
  - rigid: 7 contact events with an accumulated Δv rising 2.6 → 11.0 km/h, disabled at step 10;
  - mountable: one minor contact of 2.4 km/h, still driving;
  - JS model: one contact of 2.6 km/h.
- **GPU:** `GpuOptions::mountable_kerbs` (default on; `js_model()` off), in `kernels/model_contacts.wgsl` for edge and
  connector barriers alike. "Rigid" is the edge flags already in the blob: freeway system (bit 64) or bridge (bit 2).
  The scrape uses the same pre-impulse closing speed, restitution / friction, correction, carried episode total and
  capped first-touch Δv. `tests/kerbs.rs` runs one car on a real residential edge on both backends, and they agree
  exactly. At 0.45 rad, rigid gives 2 minor contacts and no disable on both (this edge's geometry stops the grind
  sooner than the road3 fixture); at 0.7 rad, rigid disables after 3 minor contacts on both. Mountable gives 1 minor
  contact, still driving, on both.
- **Follow-up (grinding):** the scrape test first used the body-centre velocity, and every kerb step that wasn't
  a scrape added its Δv to the episode. A car swinging in and out of a kerb could then sum steps of 1–2 km/h, each
  with a centre speed just over 2 m/s, past 10 km/h. Now the closing speed is taken at the contact point (velocity
  plus yaw rate × lever arm, as the impulse solver sees it). On a kerb, a step adds to the episode only when its own
  Δv is at least 2 m/s, and an event fires only on the first touch or on such a strike. In a rollout with a
  deliberately over-steering controller (1,000 commuters, 2,400 steps): 31 barrier crashes before, 3 of them sums of
  small steps; 30 after, none of them sums. All 30 are single impacts at more than 2.5 m/s, 5 of them on rigid roads.
  Contact events dropped from 145 to 58.
- **On camera:** "Touching a kerb at walking pace used to write the car off. Now it just scrapes, like it does in real
  life, unless you hit a freeway barrier."

## 39. Phantom walls: walls on the junction-box parts of edges (`box_barrier`), dropped lanes at diverges (`lane_drop_hop`)

- **Date:** 2026-11-21
- **Finding:** the video's "wall" wrecks in west SF (four cars at 127–147 km/h, delta-v about equal to the speed,
  in-lane on city streets, the chase cam under the terrain 1–2 s before) are not a geometry or elevation fault at
  the crash site. They are the end of an excursion off the road through a junction box. The JS has no lateral limit on
  junction connectors nor on the box parts of edges (s < sExit + 1, s > sStop). A car crossing a box at a large
  heading error (an untrained policy; or after a spin, which the JS's first-touch-only barrier events let a car survive
  without being disabled) drives sideways in the road frame without limit; on a connector with heading_rel past
  ±90° its `s` is pinned at the start and `lat` runs to hundreds or thousands of metres, while its y stays the road's
  (so the camera is under the hills). The first edge-barrier check past the box then meets it at that depth: the wall
  impulse at a near-perpendicular heading removes about the whole speed, and the JS's full-depth correction teleports
  the car back to the kerb line, in its lane. Reproduced in the Rust env (`SimOpts::js()`, 600 SF commuters, seed
  777, 07:00, a noisy constant-steer policy at full gas): 9–10 such contacts in 40 min, depths 24 m to 16 km, e.g. a
  primary at (−27195, −24149) inside the reported box: lat −726 m, delta-v 190 km/h at 195 km/h, the car 75–110 m
  below the 20 m ground grid for the last 20 s. The default model (connector walls since entry 26) still had them on
  the box parts of edges (a car 165 m off, delta-v 92 km/h at 100 km/h).
- **Decision:** `box_barrier` (default on, both backends; `SimOpts::js()` / `GpuOptions::js_model()` off): on the box
  parts of an edge, the edge barrier acts too, with its lines widened by `BOX_MARGIN` = 3.5 m for the corners and the
  cross street's mouth. Same impulse, kerb scrape, soft push and events as the edge barrier.
- **Second class (hops):** at a strict diverge where a lane continues onto no out-edge (129 (edge, lane, out-edge)
  hops map-wide, e.g. a 6-lane motorway into a 4-lane mainline + a 1-lane ramp), the JS keeps the planned edge and
  the strict lat: a car in the far-left lane routed to the right-hand ramp lands 16.6 m past the ramp's barrier line
  (a 57 km/h barrier crash in one rollout). `lane_drop_hop` (default on, both backends) sends it to the strict out-edge
  its lane overshoots least (a missed exit), about one lane out, where the barrier squeezes it in.
- **Numbers:** noisy-policy rollout (600 commuters in and around the box, 40 min, default model): box-part excursions
  past the kerb line by > 20 m 72 → 0, worst 162 m → 6.8 m, deep (> 2 m) high-delta-v contacts 1 → 0. Lane-keeping
  driver (2,000 commuters, 10 min): barrier crashes 56 → 57, arrivals 112 → 111 (no effect on normal driving).
- **Not changed:** the JS oracle (`SimOpts::js()` is bit-exact as before). The world data: road heights are within
  3.3 m of the ground grid everywhere in the box; the only larger misfits map-wide are tunnels and cuttings.
- **On camera:** "The invisible walls weren't in the city. Our cars were leaving the road inside intersections, where
  nothing stopped them, driving off into the hills, and the first wall they met afterwards was back on the road."

## 40. Cars roll back on hills (`hill_rollback`)

- **Date:** 2026-11-22
- **Decision:** a driving car's speed was clamped at ≥ 0 (there is no reverse gear), so a car that couldn't hold a
  grade simply stopped dead. Now, when the grade force beats drive + brake + rolling resistance, a driving car rolls
  backwards under gravity:
  - brakes and rolling resistance oppose the backward motion;
  - the brake (with `static_hold`) can still hold the car;
  - a backward-rolling car that the forces bring to a stop stays stopped, with no reverse drive;
  - a car rolling back into the one behind is an ordinary contact, and contacts keep a driving car's backward speed.

  Default on, CPU and GPU; `SimOpts::js()` turns it off.
- **Why:** the training side's GPU stranding trace. Cars held 0.44–0.55 gas on 20–23 % streets and sat at 0 m/s for
  hours: drive 0.546 × 5.6 kN = 3.06 kN against 3.17 kN of grade plus rolling resistance. That's a real stall, but
  with the clamp the policy never saw the consequence (lost ground), so it had no reason to press more gas. The
  project rule is "physics, not rules".
- **Numbers:** on trip 818's hill (edge 124811, 17–23 %), from rest:
  - gas 0.45 at s 20 (20 %): rolls back 3.4 m, peaking at 0.45 m/s, to where the grade eases. The JS stops dead.
  - gas 0.546: stalls at the balance point, held by rolling resistance.
  - gas 0.65: climbs.
  - stopped at s 25, gas 0: brake 0.6 holds it (3 mm); with no brake it rolls back to 6.3 m/s.
  - full gas from rest climbs the steepest sustained 30 m on the map, 35.0 % (edge 78271). SF's steepest streets
    (Filbert, 22nd St) are about 31 %, so the drive-force model (f0 = 5.6 kN for a sedan, about 0.38 g) is
    sufficient.
- **On camera:** "Our cars used to freeze on San Francisco's hills like they had a handbrake made of magic. Now if
  you don't give it enough gas, it rolls back down."
- **GPU:** `GpuOptions::hill_rollback` (default on; `js_model()` off), in `kernels/model_integrate.wgsl` (brakes forwards
  while rolling back and the backward hold at rest, rolling resistance against backward rolling, the rollback clamp, the
  static_hold window |u|, |un| <= 0.05, speed 0 at s < 0) and `kernels/model_contacts.wgsl` (write_back keeps a driving
  car's backward speed). `tests/hill.rs` runs trip 818's hill on both backends (one sedan, one step of reaction delay):
  gas 0.546 from s 14.72 stalls at s 26.19 on both (peak 27.48); gas 0.45 from s 20 rolls back to 16.65 (CPU) / 16.75
  (GPU), min speed −0.45 m/s on both (JS clamp: stops dead at 20.00 on both); gas 0.65 climbs to 168 m in 40 s; at
  s 25 brake 0.6 holds (25.00), no pedals rolls back to 7.22 on both.

## 41. The GPU observes the state after the step (`obs_after_step`, default on)

- **Date:** 2026-11-22
- **Problem:** the same net scored 8–10 points lower arrival on the GPU than on the CPU. The timelines differed by one
  step.
  - **CPU** (`Sim::step`: spawn, contacts, lane index, leaders, control obs, drive, integrate; bayenv-py / the
    V2Encoder encode after the step): obs(t) shows the state after step t's integrate, with the leaders and control
    inputs of step t. The action computed from it is written into the ring in step t + 1 (drive) and integrated from
    there, after the reaction / steer delay.
  - **GPU, JS order** (tick, spawn, contacts, lists, leaders, junctions, sense, act, integrate): the obs read after
    step t was sensed before step t's act / integrate, so it showed the state after step t − 1; the action computed
    from it is written by act in step t + 1. Every input was one step older than the CPU's. The delay compensation
    (inputs 4 / 5 / 41) hid part of it (entry 36: the in-flight command), the others (speed, gaps, controls, mirrors)
    stayed a step old.
  - The private trainer's GPU lane (`submit(k)`: set_actions, `submit_steps(k)`, `finish`: obs + veh after the batch)
    adds no lag of its own: one decision per call, the actions of call n + 1 computed from the obs of call n.
- **Decision:** `GpuOptions::obs_after_step` (default on; `js_model()` off = the JS order, JS-exact; Python
  `Env(obs_after_step=False)` for legacy GPU checkpoints). The step runs tick, spawn, contacts, lists, leaders,
  junctions, collided, act, integrate, then sense / perceive: the observation of step t is the state after its
  integrate with the leaders / controls of step t, as on the CPU, and the action computed from it is written in step
  t + 1. `collided` (the training collision signal) still runs right before act, which clears the flag.
  `kernels/model_sense.wgsl` shifts the delay-compensation window to ring t − d + 1 .. t (the newest command is already
  in the ring), and the in-flight append of entry 36 is no longer used.
- **Numbers** (lane keeper + pedals on obs v2, 1,000 commuters):
  - `tests/closed_loop.rs` (150 s), crashed cpu / gpu: 27 / 29 (steer delay 0), 55 / 56 (0.15 s), 23 / 24 (0.3 s);
    with the JS order (and the in-flight compensation): 26 / 44, 53 / 50, 22 / 32.
  - `tools/closed_loop.py` (30 min, 318 trips spawned): steer delay 0: arrived cpu 74 / gpu 76 (JS order 62),
    crashed 207 / 206 (225); 0.15 s: arrived 43 / 38 (49), crashed 254 / 257 (243).


## 42. CPU input-version-3 rows, the same as the GPU's (`obs_v3.rs` `V3Encoder`)

- **Date:** 2026-11-22
- **Problem:** the training side runs its teacher and DAgger on the CPU only, but full v3 rows (358 floats) existed only on
  the GPU (`ObsMode::V3`). The CPU's `fill_obs3` is the JS `env.observe({v3: true})` vector: 70..93 and the bodies, with
  0..69 and the leader history 94..101 left at 0 for the policy side.
- **Decision:** `bayenv_sim::obs_v3::V3Encoder` (wraps `V2Encoder`: `record_actions` / `push_command`, `encode`,
  `encode_batch`, `encode_batch_teacher` with `Near` / `TeacherObs`) writes the GPU's row. 0..69 = the V2Encoder vector,
  then the parts where the GPU's v2 sense is defined differently from the JS driver are rewritten the GPU way:
  - 20..32 guidance: the distance to the next maneuver is measured from the car's position on its edge (the JS driver
    uses the route distance driven, which starts at 0 at the spawn point: every spawned car's distance was long by its
    spawn offset, 4–12 m); maneuvers are looked up by route position; nothing within 2 km gives distance 1 and the type
    of the next maneuver; the refuel stop comes from the car's stop position.
  - 8..19 neighbours: no junction-conflict obstacle in the own-ahead slot (adjust.js puts it there, the GPU doesn't), and
    the side lane ends are found from the route position and s (the JS driver went through the route distance, the
    same spawn-offset error).
  - 70..93 and the bodies from `obs.rs` (sense_bodies, sense_controls3, sense_commands), 94..100 a per-trip
    `LeaderHistory` stepped once per encode with the final inputs 8 / 9, 101 = 0.
  Python `Env(backend="cpu", obs="v3")` now returns these rows (encoded after every step, like "v2"); the old vector is
  `obs="v3_perception"`. obs v1 / v2 are unchanged (oracle-exact).
- **Check:** `crates/bayenv-gpu/tests/obs_v3_parity.rs`: the same population on both backends (1,000 and 10,000
  commuters, 07:30, steer_delay 0.15 and −1), open-loop per-commuter commands, rows compared at steps 45, 200, 600 for
  cars whose state and route agree on both backends and with no car out of step within 150 m (319 / 302 / 106 rows at
  1k, 3,160 / 2,973 / 739 at 10k). Bodies max |diff| ≤ 3.6e-4, 70..93 ≤ 5.2e-4, every input within 1e-3 in 97.6–100 %
  of the rows (excluding 62 / 65..69). The rest are sim-state differences between the backends, not the encoder:
  the leaders stage finds a leader on one backend only (8 / 9 and through the history 94..100, ≤ 0.5 % of rows),
  the left-behind lane-list neighbour right after a junction box (10 / 11), the lane-end leader / own lane end once
  (44 / 45), a signal phase edge in f32 time (86).
- **GPU bugs found (not fixed):**
  - 62 and 65..69 (yield required, junction conflict, in box, mouth distance) are written by `jyield.wgsl` in the
    junctions stage, before act / integrate. With `obs_after_step` the rest of the row shows the state after the step,
    these the state before it (checked: the GPU's 65..69 equal the CPU's computed before the step in 100 % of the
    rows). Mouth distance is one step of travel short (|diff| up to 0.01 at 60 m scale, ~45 % of rows over 1e-3) and the
    in-box flag lags a step when entering / leaving a box. The CPU keeps the state after the step.
  - `senseV3` (and the steer_delay patch of input 87) index the ring with `S - dl` in u32: while the step counter is below
    the car's delay (the first ≤ 39 steps of a GPU sim) it wraps and 87..89 read the wrong ring entry (the newest
    command instead of 0).

## 43. GPU guidance inside junction boxes (`guide_in_box`, default on)

- **Date:** 2026-11-22
- **Found by:** the private agent's static_hold trace (88 GPU trips stranded only with the hold on, 1 of them on the
  CPU). The cars stalled inside junction boxes with a light gas + brake mix. Placing trips 610, 1184, 318, 1438 and
  1570 at their stall points on both backends (`examples/obs_diff.rs`: same population, the car moved onto its own route
  and crawled into the box) and diffing the 70 v2 inputs: everything matched except the guidance (inputs 20..32) for
  the cars past the in-edge's end.
- **Cause:** inside a box the car's s (in-edge frame) runs past the in-edge's length. The JS GPU guidance
  (`sense.wgsl`) starts at the current route entry, so it kept reporting the junction being crossed: input 20 negative
  (−0.016 / −0.019, i.e. −32 / −37 m) and that junction's type and side (turn-left / turn-right, lane hint). The CPU
  guidance (`guidance.js at(routeDistance)`) counts a maneuver as passed 1 m after it and reports the next one at a
  distance ≥ 0 (230 m / 459 m away). The policy saw "your turn is behind you" with the wrong side while standing in the
  box.
- **Decision:** `GpuOptions::guide_in_box` (default on, obs v2; `js_model()` off, JS-exact): `kernels/model_sense.wgsl` skips
  the current entry's maneuver once the car is more than 1 m past the in-edge's end and clamps the distance at 0.
  After the fix all 70 inputs agree within 1e-3 at the five stall points; `tests/obs_box.rs` checks cars stopped in
  boxes on both backends.
- **Residual:** the CPU measures guidance distances from the route odometer (`route_dist`) and the GPU from the route
  position and s. They agree except after a connector entry that moves s (trip 1570: 5.7 m, input 20 off by 0.003).
- **obs v3:** the v3 rows keep the JS GPU guidance for now, because bayenv-sim's `V3Encoder` (entry 42) mirrors it; with
  the fix in both, `tests/obs_v3_parity.rs` index 20..32 differed in 1–1.4 % of rows (cars in boxes).

## 44. GPU junction inputs after the step; command-ring index in the first steps (`obs_after_step`, `obs_ring_fix`)

- **Date:** 2026-11-22
- **Found by:** `tests/obs_v3_parity.rs` (entry 42).
- **Junction inputs:** `jyield.wgsl` writes inputs 62 (yield required) and 65..69 (junction conflict distance /
  time to conflict / other stopped, in box, mouth distance) in the junctions stage, before act / integrate; with
  `obs_after_step` the rest of the row is sensed after integrate, so they were one step stale (in 100 % of rows they
  equalled the CPU's values of the state before the step; the mouth distance was off by a step of travel in about
  45 % of rows, the in-box flag lagged a step). Under `obs_after_step`, `junction.yield` (with its leader / gap
  snapshot `jyield.snap` when deterministic) now runs after integrate, before sense, as bayenv-sim evaluates `_yieldJ`
  and the junction obs at observe time. The yield state it leaves in `ctl` is read by the next step's deadlock pass,
  also as on the CPU. The JS order (js_model) is unchanged.
- **Ring index:** senseV3's "now" command index `S - d` (and the steer-delay variant of input 87) is u32; while the
  step counter is below the car's delay (the first ≤ 39 steps) it wrapped, and 2^32 is not a multiple of the
  40-entry ring, so inputs 87..89 read a written entry (gas 0.35 / brake 0.3 at step 2) where the CPU's modular index
  reads an unwritten one (0). `GpuOptions::obs_ring_fix` (default on; js_model off) indexes `(S + 40 − d) % 40`. The
  other ring reads (integrate, act, the delay compensation) already used that form.
- **Numbers:** `tests/obs_v3_parity.rs` now also checks step 5 and holds 62 / 65..69 to the same 1e-3 as the rest: at
  steps 5 / 45 no index is over 1e-3 except one row of 86 at 10,000 commuters; at steps 200 / 600 only 8..11
  (neighbours), 44 / 45 and 94..100 (leader history) of up to 0.5 % of rows, cars near others out of step.


## 45. GPU junction perception at density: conflict obstacle in obs, "waits for me", box standstill (`junction_obstacle`, `waits_prev_step`, `box_standstill`, default on)

- **Date:** 2026-11-22
- **Found by:** the 10,000-commuter density hunt (v2 net: GPU 83.7 % arrived vs CPU 72.6 %; a closed-loop obs-v2
  driver showed CPU-only queues behind cars stopped in junction boxes), then `examples/snap_obs.rs`: the CPU's
  vehicle store transplanted into the GPU (`import_snapshot`), one step on both with the same actions, every
  driving row's 70 inputs diffed. At 20 min, 10,000 commuters, input 8 (own-ahead gap) differed in 32 rows; in the
  biggest cases the CPU saw a gap of 0..2.5 m and the GPU 1.0 (= none), all at busy junction boxes; once that was
  fixed, the rest were cars stopped in boxes where the GPU saw a nearer body than the CPU.
- **junction_obstacle (obs v2 only, like guide_in_box):** bayenv-sim's encoder (obs_v2.rs, adjust.js `junctionObs`)
  puts the junction conflict into the own-ahead slot as a stopped obstacle: gap max(0, conflict distance − 2), rel
  −v/20, when the conflicting body is stopped or reaches the conflict point within the car's own time to it + 2 s
  ((distance + length) / max(v, 1)). The JS GPU wrote only inputs 65..69 (junctionInputs) and never put it, so a
  GPU-driven car at a busy box saw a free lane where the CPU saw something to stop for.
  `kernels/model_jyield.wgsl` stores the gap and its step per slot in a new `jobst` buffer (every ctl word is
  taken); `kernels/model_sense.wgsl` puts it into input 8 / 9 (min with the neighbour) when it is from this step.
- **waits_prev_step (with deterministic_leaders):** the junction perception skips a stopped body that waits for me
  (its leader me, or −3 with me as conflict partner). The CPU runs it in slot order, so for a later slot it reads
  that car's leader as the previous step left it (junction conflicts and path bodies included); the deterministic
  GPU snapshot (ctl 12 / 13) held the leaders-pass value, before junction perception, so a car stopped in a box for
  a conflicting car never "waited" on the GPU and both held. `kernels/model_leaders.wgsl` snapshots the values of
  the start of the pass instead (= the CPU for later slots; for earlier slots the CPU reads this step's final value,
  the same in a standstill).
- **box_standstill:** bayenv-sim's junction_p skips, besides the JS kernel's filters, a driving body behind me on
  my edge and the mutual standstill pair (both on connectors, both stopped > 20 s, the lower slot goes) on the swept
  path and among the conflicting movements (pathBodies already had it). `kernels/model_junction.wgsl`.
- **Tests:** `tests/junction_obstacle.rs`: CPU closed loop, 3,000 commuters, transplants every 2 min from 10 to 30
  min. All on: of 37 rows where the CPU's own-ahead gap is the junction obstacle, the GPU misses none (junction
  obstacle off: 27), no row has a GPU gap below the CPU's (box_standstill off: 5 box rows), no box car follows a
  stopped car that waits for it. waits_prev_step does not occur at 3,000 commuters; at 10,000 / 30 min snap_obs
  shows the pair (slot 440 following 608, which waits for 440). snap_obs at 10,000 / 45 min: input 8 differed in
  17 rows (8 of the 41 cars stopped in boxes), now 10 (1).
- **Numbers (closed-loop obs-v2 driver, `density.py`-style, 10,000 commuters, seed 777, 07:00, dt 0.05, 2 h):**
  arrived / still driving / stuck: CPU 2999 / 2589 / 1776; GPU before 3105 / 2500 / 1684; junction_obstacle +
  waits_prev_step 2972 / 2670 / 1860; all three 3000 / 2664 / 1830 (30 min: CPU 1014, before 1032, after 1005).
  Spawned identical (8099). Crash events / minor contacts stay ~25 % lower on the GPU (14504 / 12814 vs 10183 /
  8559), a separate contact-counting difference not addressed here.

## 46. Cars can go through a bridge rail and fall (`barrier_breach`, default off)

- **Date:** 2026-11-22
- **Decision:** With `SimOpts::barrier_breach` (CPU only; **default off**, also off in `SimOpts::js()`, so training,
  the GPU and the JS oracle are unchanged), a driving car that strikes the outer (right-hand) barrier of a bridge edge
  (the graph's bridge flag, which OSM sets on viaducts and overpasses too) goes through it when the impact severity
  IS = ½ m (v · n)² exceeds the rail's capacity `breach_is_kj`. Then (`src/breach.rs`):
  - the rail absorbs its capacity from the normal motion; rail friction (μ 0.4) takes the matching share of the
    speed along it; at least 1 m/s carries the car over the edge;
  - bookkeeping as a disabling barrier crash: CRASHED event, the trip fails as a crash, a crash record with cause
    `"breach"` that blocks no lane (the car left the road). The car leaves the vehicle store, so it can never arrive
    and no lane, leader or contact sees it;
  - it lives on as a free rigid body in `Sim::falls`: it slides over the deck edge until its centre is past the rail
    line, then falls under gravity (10 ms sub-steps) with a constant tumble (roll toward the outside 0.25 rad/s per
    m/s of normal impact speed, clamped to 0.8–3 rad/s, plus 0.6 rad/s nose-down; visual, not computed from the
    contact). It lands on `Sim::ground`: `breach::DemGround` (the committed 20 m ground grid, `data/dem/compact`; water
    cells are sea level 0) or sea level 0 without one. On land it slides to rest at 0.7 g and settles onto its wheels or
    its roof, whichever is nearer; in the water it sinks to 1.2 m below the surface;
  - `Fall::frame()` is the film replay frame `[x, y, z, heading, speed, state, qx, qy, qz, qw]` (full orientation as
    a quaternion), which `src/film/replayTraffic.js` in the video repo renders.
- **Threshold and source:** AASHTO MASH (2016), Test Level 3, test 3-11 (the strength test of a rail for high-speed
  roads): a 2270 kg pickup at 100 km/h and 25°, IS = ½ · 2270 · (27.78 sin 25°)² = **156 kJ** (MASH tabulates
  115 kip-ft). IS is the same measure NCHRP Report 350 used. A rail certified at TL-3 is only guaranteed to contain
  that impact, so the sim lets it fail above it. Caltrans bridge rails are often TL-4 (a 10 t truck at 90 km/h and
  15°, about 210 kJ), so 156 kJ is on the weak side for the newest rails; `breach_is_kj` is the knob.
- **What it means:** an SUV (2.1 t) at 30 m/s and 25° (169 kJ) goes through; a sedan (1.5 t) at the same speed and
  angle (120 kJ) is contained, as a real TL-3 rail must contain it (MASH also tests a 1100 kg car at 100 km/h, 25°);
  a 5° scrape at 30 m/s is 7 kJ. Trucks and buses breach at shallow angles: a 15 t box truck at 25 m/s needs only
  about 10.5° (TL-3 rails are not built for them).
- **Not modelled:** a fall hits nothing on the way (no lower deck, no cars below; on the Bay Bridge's stacked west
  span an upper-deck breach would really meet the lower deck). The left-hand barrier never breaches: on a one-way edge
  it is usually the median. No GPU port, no Python keyword.
- **Tests:** `tests/barrier_breach.rs`. On "road3" with its motorway flagged as a bridge over flat ground 30 m down:
  the SUV at 30 m/s, 25° breaches (IS 169.4 kJ), lands after 2.90 s (free fall 2.47 s + 0.43 s over the deck edge)
  at 24.2 m/s (√(2gh) = 24.3), comes to rest flat outside the rail; the same run twice is bit-identical. A 5° scrape,
  the sedan at 25°, the left-hand barrier and a non-bridge edge do not breach; a TL-2 rail (76 kJ) lets the sedan
  through. With the flag off the breaching strike is an ordinary contained crash, and every non-breaching run is
  bit-identical with the flag on and off. On the real map: an SUV at 30 m/s, 25° through the Bay Bridge east span's
  rail (edge 17109, deck 37.3 m) hits the bay after 3.19 s at 27.1 m/s.
- **Film:** `tools/film-export breach <data> <out.json> [edge] [type] [steer]` in the video repo. The demo: a box
  truck on the east span swerves (steer −0.6 for 1.2 s) into the outer rail at 10 m/s normal speed (752 kJ), drops
  36 m and hits the water at 26.6 m/s, with nine cars of traffic around it.
- **Alternatives:** a speed-angle table (IS already combines the two the way the crash-test standards do); a
  probabilistic breach (not deterministic, and nothing to cite for the curve); keeping the fallen car in the store
  (every lane and leader pass would see a car "on" the bridge 37 m above it).
- **On camera:** "Bridge rails are crash-tested: a two-tonne pickup at 100 km/h, 25 degrees. That's 156 kilojoules
  sideways. Hit it harder than that, and in our sim you go over the edge."

## 47. Input version 3 gets the junction-box fixes (`guide_in_box`, `junction_obstacle` for ObsMode::V3; CPU `SimOpts::v3_guide_in_box` / `v3_junction_obstacle`, default on)

- **Problem:** DECISIONS.md 43 and 45 fixed two GPU input differences at junction boxes for obs v2 only:
  - guidance inside a box reported the junction being crossed at a negative distance;
  - the junction-conflict obstacle was missing from the own-ahead slot.

  The v3 rows (358 floats, the 16-body view) kept the JS GPU behaviour, and bayenv-sim's V3Encoder mirrored it. So a v3 net was blind to a blocked box ahead in both places. This is the suspected cause of the extra stuck cars (~1,000) that v3-family nets left on the GPU at 10k; not yet re-measured.
- **Decision:**
  - The GPU stops gating both flags on `obs != V3`: `GpuOptions::guide_in_box` and `junction_obstacle` now apply to v2 and v3.
  - The CPU mirrors them in obs_v3.rs:
    - `gpu_guidance`: more than 1 m past the in-edge's end, the maneuver being crossed counts as passed, and the distance is clamped at ≥ 0.
    - `gpu_neighbours`: the junction-conflict gap goes into input 8 / 9 as a stopped obstacle, by the same rule as obs v2 / model_jyield.wgsl.
  - Both are new SimOpts flags, default on. `SimOpts::js()` and `GpuOptions::js_model()` are off, which gives the old v3 rows.
- **Alternatives:**
  - Leave v3 on the JS rows. Rejected: it is the junction blindness that DECISIONS.md 45 measured as the main 10k GPU/CPU gap.
  - Mirror only on the GPU. Rejected: CPU-trained v3 nets (teacher / DAgger) would then see different inputs from the GPU eval.
- **Tests:** `tests/obs_v3_parity.rs` (1k and 10k commuters, steer delay 0.15 and the JS delay, steps 5 / 45 / 200 / 600) passes with both on.
  - Two diagnostics were added to it. `OBS_V3_CPU_JS=1` turns the fixes off on the CPU only and must fail; it does, with input 20 in up to 42 / 2,973 rows and input 8 in extra rows at steps 45 / 200. `OBS_V3_BASE=1` turns them off on both backends.
  - The residual input 8..11 differences are identical with the fixes on and in the base run, so they come from elsewhere (pre-existing).
- **Trainer note:** v3 nets trained before this see a slightly different input distribution at boxes. Retrain or DAgger them on this pin rather than mixing pins.
- **On camera:** "The bigger brain could see sixteen cars around it, but it couldn't see a blocked intersection right in front of it. One line fixed that."

## 48. Contact counts at density; lane-end "into", junction candidate lists, own-behind after a footprint change (`lane_end_into`, `junction_cand_cap`, `sense_list_behind`, default on)

- **Date:** 2026-11-22
- **Question:** at 10,000 commuters (closed-loop obs-v2 driver of entry 45, 2 h) the GPU logged ~25 % fewer crash
  events / minor contacts than the CPU (14504 / 12814 vs 10183 / 8559) with arrivals matched.
- **Where the gap is:** by event kind (examples/density.rs), pair contacts and crashes match (60 min: CONTACT pair
  CPU 2623 / GPU 2458, CRASHED pair 1243 / 1224, crashed vehicles 1311 / 1283); the whole gap is single-car barrier
  (kerb) CONTACT rows, and those come from a handful of trips: at 60 min 64 CPU / 66 GPU trips had a barrier contact,
  but the top 20 of them made 93 % of the rows (one trip up to ~1200 rows an hour). They are cars whose lane keeper
  weaves against a kerb: every re-touch after a step without contact is a new episode and one CONTACT row.
- **Barrier physics is exact:** `examples/contact_diff.rs` (the CPU vehicle store imported into the GPU, both stepped
  with the CPU policy's actions, re-imported each step): every barrier touch, push, speed and lateral velocity
  equal, delta-v equal up to the GPU's 0.1 km/h event packing. Run closed loop from one import, the same cars stay
  equal for 1000+ steps; their divergences, traced to the first differing input, gave the three fixes below.
- **lane_end_into:** sim.js `_laneEnd` (and bayenv-sim) put the lane-end obstacle of a merging car whose footprint
  already reaches the lane it merges toward 30 m past the node (`into && laneGeom ? dEnd + 30 : atNode`); the JS GPU
  kernel had only `atNode`, so such a car braked to the node of its ending lane (input 8: GPU gap 30 m shorter).
  `kernels/model_leaders.wgsl` MF_LANE_END_INTO.
- **sense_list_behind (with obs_after_step):** the row is sensed after integrate, the lane lists (vidx) are from
  before; behindIn indexed vidx with the post-step laneLo, so after a footprint change it read another lane's entry
  (input 10 = 0 for one step where the CPU's index snapshot has no car behind). `kernels/model_sense.wgsl`
  MF_LIST_BEHIND looks the car up in its lane's list.
- **junction_cand_cap:** the swept-path (32) and path-body (48) candidate lists of jperceive / pathBodies hold 128
  (bayenv-sim: unlimited); a candidate dropped for room after the filters is counted in GPU stats 62 / 63. Overflow
  at 10,000 commuters over 2 h: 0 / 0 with the JS sizes and with 128 (the cap is not a factor).
- **Numbers (10,000 commuters, 2 h):** crash events / minor contacts / barrier CONTACT rows / arrived: CPU 14504 /
  12814 / 10699 / 2999; GPU before (same runner, lane_end_into and the cap off) 9330 / 7708 / 5585 / 2972; after 12248 /
  10599 / 8456 / 2986. The rest is run-to-run variance of the grinding trips: perturbing the steering gain by
  0.1 % / 0.2 % moves the 60-min barrier rows CPU 7357 → 5296, GPU 4551 → 3856 / 6396 (pair contacts within 4 %).
  A per-trip residual (GPU mean ~20 % below the CPU over these few runs) is not resolved; the events of one step from
  the same state match.
- **Test:** `tests/junction_obstacle.rs` now also checks every lane-end leader (-2) gap and the own-behind input
  against the CPU after each import (rows on edges where either backend spawned a car in the step are skipped: the
  spawn queue is not imported); the flag-off variants must differ.

## 49. A car that falls into the water ploughs in (`barrier_breach` water entry)

- **Date:** 2026-11-22
- **Bug:** in the first bridge-fall demo (entry 46), a box truck hit the bay at 26.6 m/s and then skimmed on across
  the surface at about 25 m/s. A water landing used a constant 3 m/s² slowdown, as if the car were sliding on ice.
- **Decision:** after a water landing the horizontal speed decays under quadratic drag ½ ρ Cd A v²:
  - ρ = 1025 kg/m³ (sea water) and Cd = 1.0 (a bluff body, end-on or broadside; Hoerner's box and flat-plate values
    are 1.0–1.2);
  - A = body width × body height (sedan 1.45 m, SUV 1.75 m, truck and bus 3.2 m), the frontal area once it is under;
  - a constant 0.5 m/s² ends the creep at the end.
  The sub-step integrates v ← v / (1 + c v h) exactly, with c = ½ ρ Cd A / m. The distance to slow from v0 to v1 is
  ln(v0 / v1) / c: about 4 m for an SUV and 11 m for a 15 t truck. The car still sinks to its resting depth (1.2 m
  at 0.4 m/s). Land landings and everything before water contact are unchanged.
- **Numbers:** on the test road over water 30 m down, an SUV enters the water at 23.9 m/s horizontal and stops 4.0 m on;
  the box truck enters at 28.8 m/s and stops 11.0 m on. The demo truck (Bay Bridge east span) used to slide on at
  about 25 m/s; it now stops within metres of the splash. Its frames up to water contact are unchanged.
- **Tests:** `tests/barrier_breach.rs` `water_landing_ploughs_in_and_stops_within_20_m` (SUV and truck at rest
  within 20 m of water entry, truck further than SUV, sunk to resting depth). The Bay Bridge test also checks the
  20 m bound.
- **Alternatives:** a bigger constant slowdown (wrong at both ends: too soft at 25 m/s, too abrupt at 2 m/s); a full
  buoyancy and splash model (more work, and the camera can't tell the difference).
- **On camera:** "Our first truck hit the bay and water-skied. Water is about eight hundred times denser than air, so now it stops dead."

## 50. Input-parity sweep (CPU state imported into the GPU): guidance at the route odometer, body sectors, control / scene / history import, storage-buffer limit (`guide_odometer` obs v2, `sector_snap` obs v3, default on)

- **Date:** 2026-11-22
- **Tool:** `examples/obs_sweep.rs`: a CPU closed loop (examples/snap_obs.rs driver) to each check time; the CPU's
  vehicle store, control records and active scenes imported into the GPU; one step on both with the same actions;
  every input index compared over the driving cars present at the import whose edge / s / speed agree after the step
  (rows near a car spawned in the step on either backend are skipped: the spawn queue is not imported). Printed: every
  index over 1e-3 in more than 0.1 % of the rows.
- **guide_odometer (model, obs v2 only):** bayenv-sim's v2 encoder (sim.js / driver.js: `guidance.at(obs.routeDistance)`)
  places the car on its route by the route odometer (routeDist: 0 at spawn, + ds), the JS GPU kernel by route
  position + s. The odometer lags the position by the spawn s (about 4 m; 7.6 m after some spawns), so the CPU's
  maneuver distance (input 20) was that much longer in 23..33 % of the rows, its guidance lane ends (inputs 12 / 16)
  in 2..3 %, and for the first metres of an edge it still saw the previous edge's maneuver.
  `kernels/model_sense.wgsl` MF_GUIDE_ODO evaluates the guidance scan and laneEndAhead at the odometer's route
  position (Guidance.edge_pos_at / at). The CPU's v3 rows use the position (obs_v3.rs gpu_guidance), so the flag is
  off for ObsMode::V3.
- **Import (harness):** `import_snapshot` now also writes each slot's control record (ctl words: approach, type,
  state, times, distance, movement | stopped, inside cluster, merge cap, leader2, pass-wreck) from the snapshot's
  bayenv-sim `ctl*` fields when present; before, every imported car was a new occupant of its slot (the control obs
  46..62 lost the CPU's approach / stopped state: 0.1..0.8 % of rows). `GpuSim::import_scenes` replaces the active
  crash / breakdown scenes with the CPU's (their edge blocks: the leaders pass follows a scene at r.s - 3 m; without
  them the gap behind an imported wreck was the body's, ~0.7 m longer: input 8 in ~1 % of rows).
- **sector_snap (model, obs v3, both backends):** a body straight ahead or behind in my lane sits on a sector
  boundary (atan2(left, fwd) = 0 or +-pi); the sign of a ~1e-3 m lateral offset (f32 world coordinates on the GPU,
  f64 on the CPU) filed the same car in different body slots (inputs 102..357 in 3..4.5 % of the rows at 10,000
  commuters) and its mirror clearance (77 / 78) on different sides. Both now count |left| < 1 cm as +0: bayenv-gpu
  `GpuOptions::sector_snap` (kernels/model_perceive.wgsl), bayenv-sim `SimOpts::v3_sector_snap` (obs.rs
  `snap_left`, sense_bodies); js_model / SimOpts::js() off. v3 nets see a car directly ahead / behind in sector 4 / 7
  now (it was either neighbour, by rounding).
- **Import (harness, obs v3):** `GpuSim::import_leader_history` sets the leader-history records (inputs 94..100;
  the CPU encoder's LeaderHistory per trip); without it they started empty after an import (94..99 in ~2 % of rows).
- **Not fixed (rare):** the refuel stop in the guidance. The CPU's v2 guidance has the refuel maneuver only when the
  refuel detour was set after the encoder first saw the trip (brainAdapter's factory ignores the spawn-time stop) and
  drops it once the car stood within 10 m of it; the GPU shows it whenever the car's refuel state is planned. Inputs
  20..32 in 0.1..0.2 % of the rows.
- **Device limit:** with steer_delay >= 0 and obs_after_step the patched sense kernel binds 12 storage buffers
  (`actions`, `jobst`) where the device check required 10. `Gpu::kernel_with` now checks each kernel's storage
  bindings against the adapter's maxStorageBuffersPerShaderStage before pipeline creation and fails with a message
  naming the patches (kernels.rs `check_storage_limit`, unit test `sense_storage_buffers_checked_against_the_limit`).
- **Tests:** `tests/junction_obstacle.rs` also checks inputs 12 / 16 / 20 after each import: all on, 13 of 4565 rows
  differ (refuel guidance); guide_odometer off, 1340. kernels.rs `sector_snap_files_aligned_bodies_alike`.

## 50. v2 guidance refuel stop only for a refuel planned while driving (`guide_stop_spawn`, default on, obs v2)

- **Date:** 2026-11-22
- **Cause:** bayenv-sim's v2 encoder (sim.js / brainAdapter) builds a trip's guidance when it first sees the car,
  without the refuel stop (the guidance factory ignores it), and rebuilds it with the stop only when the sim sets a
  new route afterwards (the refuel detour of a plan requested while driving). A plan made at spawn (sim.js
  `_checkFuel(i, atSpawn)`) is already in the route when the guidance is built, so the CPU never shows its stop. The JS
  GPU kernel showed the stop (maneuver 8 / its distance, the end of the guidance lane-end lookahead) whenever a refuel
  was planned (refuelState 1): inputs 20..32 in 0.1..0.2 % of the rows (entry 49).
- **Fix:** the GPU's LOWFUEL event already says whether the request came at spawn (b = 1); the host remembers the
  slots that asked while driving and sets veh flag GUIDE_STOP (16384, GPU only) with their refuel route;
  `kernels/model_sense.wgsl` MF_GUIDE_STOP shows the stop (and ends the lane-end lookahead there) only with that
  flag. js_model off. The sweep / tests set the flag on import where the CPU guidance has a pending stop.
- **Numbers (examples/obs_sweep.rs, v2, 10,000 commuters, 10 / 30 / 60 min):** inputs 20..32 now differ in 1 / 1 / 2
  rows of 1085 / 1240 / 1474 (before: 2 / 2 / 3). Left: the CPU places its stop where the route first reaches the
  station's node (Guidance.build), the sim's stop index can be a different entry (2 cars, 0.07..0.14 %).
- **Test:** `tests/junction_obstacle.rs` variant without the flag: maneuver rows 12 vs 11 with it (3,000 commuters
  rarely refuel in 30 min); the sweep is the measurement.

## 52. Input version 4: a field of view, the queue at the next junction, and traffic far ahead (`ObsMode::V4`, obs_v4.rs `V4Encoder`)

*(Numbered 52, not 51: another agent is adding entries on the wreck-flow branch at the same time. Renumber on merge if 51 stays free.)*

- **Date:** 2026-11-22
- **Problem:**
  - Input version 3 shows a driver the 16 nearest cars (2 per 45° sector, 100 m). At 30,000–100,000 commuters,
    car-car crashes start the gridlock, and 45 % of them are slow collisions inside junction boxes between movements
    the sim knows conflict.
  - In a queue, the cars on the approach behind and beside a driver fill its slots, and the car crossing the box ahead
    is not in the list.
  - The user: "It should have some kind of field of view and be able to vaguely sense the number of cars in front
    of it… I can keep track of hundreds of cars in my head."
  - Also: "looking in front of me I can see a bunch of cars and I know I need to slow down."
- **Decision:** a new row of 1,886 floats. 0..357 is the v3 row unchanged, so a v3 net's weights carry over. Then
  (rust/docs/obs-v4.md has the index table):
  - **358..385, junction summary** of the next junction on my route: up to 4 conflicting approaches, ordered by
    relative heading. Each has: cars within 60 m of its end (its box included); the nearest conflicting car's time to
    the conflict point; whether one is already on a conflicting connector.
  - **386..445, traffic ahead** along my route: lanes left / own / right; bins 0–50, 50–100, 100–200, 200–350,
    350–500 m. Each bin has density, mean speed, slowest speed and coverage. These come from per-(edge, lane, 25 m)
    integer aggregates built once per step and shared by every car: `traffic4.wgsl` atomics on the GPU,
    `TrafficAgg` on the CPU, identical numbers. Lanes are counted from the left across edges, so a ramp lane added or
    dropped on the right does not move me.
  - **446..1885, bird's-eye grid**: 16 rows × 10 m (40 m behind to 120 m ahead) × 15 columns × 5 m (±37.5 m,
    centred on my lane), rotated to my heading. Six channels: count (min(n / 3, 1)), mean relative forward and lateral
    velocity, mean cos and sin of the heading difference, share stopped or crashed.
    - Field of view: within 100° of my heading, or within 30 m (mirrors). No occlusion.
    - **Same road surface:** my edge (any grade), or an edge within 150 m of road of mine whose graph distance is
      ≤ 1.5 × the straight-line distance + 10 m, or else within 3 m of my road's height at its distance ahead.
      Neighbourhoods are precomputed per edge: 0.1 s, 31 MB for the Bay Area.
- **Alternatives:**
  - raycast lidar: cannot count a queue, stops at the first car;
  - attention over the K nearest, or a larger K: still nearest-first, with fragile top-K ties between backends;
  - a finer grid: 2.5× the row for little gain;
  - a fixed |dy| layer band: v3's 2.5 m misses the leader on a hill;
  - occlusion: O(n²) per car.

  The reasoning is in rust/docs/obs-v4.md.
- **Found on the way:** the first grid had 16 columns of ±40 m, so a column boundary ran down my centre line. A car
  straight ahead in my lane (left ≈ 0 ± 1 mm) fell into column 7 or 8 by f32 vs f64 rounding: 68 of 1,184 rows
  differed in the 10,000-commuter sweep, the same boundary problem entry 50 fixed for the v3 sectors. With 15 columns
  centred on me, it is gone.
- **Tests:**
  - `crates/bayenv-sim/tests/obs_v4_surface.rs` (CPU, real map):
    - the Bay Bridge west span's other deck (edges 50874 over 50756, 3,510 point pairs, 14–19 m apart) is never seen,
      and the same deck 100 m ahead is;
    - overpasses: the other level is seen in 39 of 3,020 crossings (1.3 %), interchanges with short ramps;
    - steep hills: 45,141 cars 60–110 m ahead and ≥ 6 m above or below are all seen (v3's rule: none);
    - on-ramps: 1,494 merging cars, all seen.
  - `crates/bayenv-gpu/tests/obs_v4_parity.rs`: the obs_v3_parity setup, 1,000 and 10,000 commuters.
  - `examples/obs_sweep.rs … v4`: the CPU state imported into the GPU at density.

  - Parity test result: every input within 1e-3 in all but 0–1 rows per index (10,000 commuters, step 200: 2,952 of
    2,973 rows agree everywhere; the rest are v3 inputs 8 / 9 / 94..100, entry 42).
  - Sweep result at 30,000 commuters, 10 min (2,584 rows; 3.1 occupied cells per row; 460 rows with a car on a
    conflicting approach, 298 with one in the box): grid and junction blocks over 1e-3 in 1 row each. Traffic exact in
    the 284 rows with no car spawned in the step within 550 m (the spawn queue is not imported).
- **Cost:**
  - GPU `perceive4` + `traffic4`: 0.73 ms per step at 10,000 cars and 8.85 ms at 100,000 (bench, scattered,
    every car deciding every step). v3's perceive is 0.22 / 3.0 ms; the whole step goes 2.2 → 2.9 ms and
    9.6 → 18.5 ms.
  - CPU (14 threads): the v4 block adds 1.4–2.3 µs per car when sparse. The whole v4 row is 9 µs per car at
    30,000-commuter density.
  - The row is 7.5 KB, against 1.4 KB for v3.
- **Training side** (private trainer, not changed here):
  - `brain/src/net3.rs` calls its 363-float rows (v3 + heading preview + steer delay, `EXTRA4`) "obs v4". That is not
    this row; rename one of them.
  - `make_lane_w` picks `ObsMode::V3` for `w >= OBS3`. It needs `ObsMode::V4` for `w >= OBS4`.
  - The net to add: a small CNN on the 6 × 16 × 15 grid: conv 3×3 6→16, conv 3×3 stride 2 16→32, conv 3×3
    stride 2 32→32, flatten 512 → 64. The 88 junction and traffic floats go straight into the trunk, next to the
    v3 trunk input (raw 102 + pooled bodies), with zero-initialised columns, so a widened v3 net starts out driving
    exactly as before.
  - The grid is already in [−1, 1]. Standardise it per channel, not per input.
  - Read the rows as f16 (`ObsFmt::F16`): 754 MB per decision in f32 at 100,000 cars.
- **On camera:** "It used to see sixteen cars. Now it sees the street: every car in a hundred and twenty metres, which
  way they're going, how many are queued at the next light, and the brake lights half a kilometre down the freeway."
## 51. Traffic flows past wrecks (`wreck_lane_core`, `wreck_side_pass`, `scene_lane_end`, `single_lane_squeeze`, `deadlock_policy`, default on)

- **Date:** 2026-11-22
- **Request:** "Wrecks shouldn't fully block traffic; if there's four lanes, maybe it cuts off two or three of them."
  At 100k commuters the network gridlocked (about 12.5k crashes in 3 h, 95 % of the unfinished cars stopped > 5 min).
- **Audit (CPU, 30k commuters, 07:00, first 10 min, `examples/wreck_flow.rs`):**
  - Severity mix of 6,222 crash events: 4,450 minor (< 10 km/h), 1,260 moderate, 425 severe, 87 very severe.
    A scene opens only when a car's own delta-v is >= 10 km/h (disabled), which forces severity >= moderate: minor
    scrapes never block a lane. Mean block: moderate 14.3 min, severe 43 min, very severe 133 min (clearance kept).
  - Lane mask (1,406 scenes, sampled 30 s after opening): 1-lane roads 97-100 % closed; 2-lane 11-17 % closed; on
    3+ lanes a single wreck closed 2 lanes in 20-35 % of scenes (a car astride a line or spun across a lane: the JS
    blocks every lane its footprint touches, `lane_lo..lane_hi`).
  - The real problem was flow past the wreck: 0.13 cars / min per partial block. Cars in the closed lane stopped
    dead at the wreck (nothing told them the lane was closed), and cars in the next lane stopped behind any wreck whose
    footprint touched their lane. Of the 884 cars stopped > 5 min, 597 waited behind a wreck.
  - `deadlock_break` never acted on policy cars: the CPU `break_deadlocks` skips FLAG_BRAIN, the GPU jdlFind / jdlApply
    skip F_POLICY (both: "built-in drivers only", sim.js), and every external / policy car has the flag.
- **Fixes (each a flag, default on; `SimOpts::js()` / `GpuOptions::js_model()` off):**
  - `wreck_lane_core`: a wreck blocks a lane only where its footprint reaches in further than a lane-centred car
    clears (w / 2 - 0.9 m half width - 0.3 m margin = 0.55 m in a 3.5 m lane); its centre lane if none. A car astride
    the line still closes both lanes (it does physically); a 0.15 m overhang or a spun car's bumpers do not.
    GPU: `kernels/wreck_flow_emit.wgsl` (contacts + integrate emitWreck); it also fixes the JS packing an off-lane
    wreck's lane hi 255 into the type bits (the host blocked every lane for it).
  - `wreck_side_pass`: a wreck is a leader only for a car whose body it overlaps laterally (+ 0.3 m): a car that fits
    past goes past (`kernels/wreck_flow_leaders.wgsl` MF_SIDE_PASS).
  - `scene_lane_end`: a lane closed by an active, non-squeeze scene ahead on the edge (<= 250 m) is a lane end 5 m
    before the scene, side toward the nearest open lane (left first) of the closure (blocks within 60 m): leader -2,
    obs v2 44 / 45. Cars merge out early, and the existing courtesy pass makes the next lane let them in (zipper).
    None when every lane is closed. (`MF_SCENE_END`)
  - `single_lane_squeeze`: a scene closing every lane (any lane count) is squeezed past after
    `full_squeeze_delay` x [1, 2.5] = 2-5 min (drivers use the shoulder / the other lane, police wave them through),
    not 15 min; the delay from a hash of the edge and the opening step (both backends, no rng draw). Partial blocks keep
    the JS schedule (they flow). A tow onto the shoulder is placed behind any wreck already there (1 m apart), never
    onto it (GPU: TOW_SHOULDER a = the host's position, `kernels/wreck_flow_ops.wgsl`).
  - `deadlock_policy`: the breaker also acts for policy cars after `deadlock_break` s standing (default now 30 s; JS
    0 = off, built-in drivers 20 s); a policy car going first sees its conflict / yield blocker 8 m ahead (a body
    blocker at its real gap, <= 3 m), so a pedal policy creeps through instead of holding at 3 m. GPU:
    `kernels/wreck_flow_junction.wgsl` (its own stillness test `stuckDL`; `stuckJ`, also box_standstill's, keeps 20 s).
- **Alternatives rejected:** capping the mask so a lane always stays open (a rule, not physics: the wreck's body would
  still be there); straightening / pushing wrecks into their lane 30 s after the crash (a visible teleport on camera).
  The squeeze still uses the JS instant tow to the shoulder (or haul-away where there is none); a gradual tow (a slow
  slide with contacts, GPU integrate path) is the follow-up flag.
- **Tests:** `bayenv-sim/tests/wreck_flow.rs` (new fixture world `road4`, a 4-lane one-way motorway):
  lane-mask width (7 cases; 0.15 m overhang JS 0110 / core 0010, spun across lane 1 JS 0111 / core 0010); zipper past
  a partial block (JS: 0 / 5 blocked-lane cars past, 51 s standstill; fix: 5 / 5, no standstill, no crash); side pass
  (lane-2 cars past a wreck 0.15 m into their lane: JS 0 / 3, fix 3 / 3); 1-lane squeeze (JS 900 s, fix 163 s; the car
  behind gets past within 7 min only with the fix). `bayenv-gpu/tests/wreck_flow.rs`: CPU vs GPU leaders on blocked
  edges (snapshot + scenes transplanted, 3,000 commuters, every 30 s from 6 to 24 min): with the flags 0 mismatches in
  93 / 189 / 497 rows on 2- / 3- / 4+-lane edges (scene lane ends 64 / 112 / 390); with them off 64 / 148 / 390 rows
  differ; the GPU host's full-closure squeeze timing (full_squeeze_delay with the flag, min(block, 900 s) without).
  `tests/junction_obstacle.rs` now transplants scenes too, skips leaders spawned / released in the compared step, and
  runs with the wreck-flow model off (it tests junction perception).
- **Stress test (not the realistic number):** `examples/wreck_flow.rs` (density driver + lane changes at lane ends +
  junction yielding) disables about 38 % of the cars it spawns, about 6x the RL net's crash rate, so wrecks dominate
  everything and arrival barely moves (CPU 30k at 50 min: arrived 4,209 before / 4,182 after; stopped > 5 min 1,809 /
  1,925). The realistic measurement is the training agent's GPU A/B with its net at 100k, flags on vs off.
- **On camera:** "A wreck closes the lanes it physically blocks; everyone else zips past, and on a one-lane street
  police wave traffic through within minutes."

## 52. Wrecks are towed off the lanes at walking pace (`gradual_tow`, default on)

- **Date:** 2026-11-22
- **Cause:** a squeeze (now after 2-5 min for full closures, entry 51) or a block end moves the wrecks off the lanes with
  the JS `_moveOffLanes`: an instant jump onto the shoulder, or, where the shoulder is narrower than the car + 0.4 m
  (most city streets: 1 m), the wreck vanishes. Both are visible teleports in filmed runs.
- **Fix:** the wreck slides instead, kinematically, laterally at `TOW_SPEED` 0.5 m/s and turning toward the nearer
  lane heading at `TOW_YAW` 0.1 rad/s (a lane in ~7 s; the shoulder from lane 2 of a motorway in ~21 s). Target: the
  shoulder, lat -(hw + 0.3), as the JS; without shoulder room the kerb (its right side at the kerb line, -shoulder +
  hw + 0.05), and it is hauled away `TOW_HAUL` 30 s after the tow started (the tow truck loads it). It stays a body
  throughout: the next step's contacts separate it from anything it meets (a push, < 1 km/h, below the contact event
  threshold), so it never ends inside another car; leaders see it in its current lanes, so traffic waits while it is
  in the way. A wreck on a junction connector still jumps (rare). CPU: contacts.rs `advance_tows` (end of each step);
  GPU: the host flags the wreck TOW / TOW_KERB (veh flags 32768 / 65536, op SET_FLAGS) and keeps the kerb tows' haul
  time; `kernels/wreck_flow_tow.wgsl` moves it in the integrate kernel's crashed branch (after model_integrate).
  Flag off (`SimOpts::js()` / `GpuOptions::js_model()`) = the JS jump.
- **Alternatives:** a velocity-driven slide through the locked-wheel dynamics (friction stops a 0.5 m/s push within a
  step; the tow would depend on the tyre model); an overlap check before each move (the GPU integrate kernel has no
  lane lists bound; the contact pass already guarantees no lasting overlap).
- **Tests:** `bayenv-sim/tests/wreck_flow.rs` `gradual_tow_slides_wrecks_off`: motorway, squeeze after 60 s: the JS
  jumps 10.5 m in a step, the fix moves <= 0.025 m per step and is on the shoulder after 21 s; 1-lane residential road:
  pushed to the kerb, hauled away 30.0 s after the squeeze (the JS: both wrecks vanish at once).
  `bayenv-gpu/tests/wreck_flow.rs` `single_lane_squeeze_on_the_gpu`: TOW wrecks move <= 0.025 m per step, none jumps.
- **On camera:** "Nothing teleports: a tow truck drags the wreck onto the shoulder at walking pace while traffic
  creeps past."

## 55. A stopped car that waits for me is not my junction obstacle (`junction_priority`, default on)

- **Date:** 2026-11-22. (Numbered 55: 53 / 54 are taken in other worktrees.)
- **Cause:** at 100k commuters with collisions off (zero crashes) the GPU still gridlocked: the L06 net 13,322 of
  19,518 driving cars stopped > 5 min after 15 min; the density driver (examples/wreck_flow.rs) 9,072 of 18,209; the
  env's built-in IDM drivers 6,681 of 23,106. Queue heads (the first stopped car whose leader is not a stopped car), density
  driver at 15 min: 52 % of the stopped cars wait behind a head in a junction box with no leader whose own-ahead
  input is the junction-conflict obstacle at ~0 m (conflict distance 0, the conflicting car stopped); 40 % behind a lane
  end (mostly spill-back); the rest at signals / yields. L06's dump (training repo D20-L06.err): 8 of the 10 longest
  queues have such a head. `junction_obs` (sim.js junctionObs; GPU jyield junctionInputs) reports the nearest car on a
  conflicting movement; obs v2 / v3 (entry 45, `junction_obstacle`) put a stopped one into the own-ahead slot. Two cars
  that each have the other ahead of them both stop for ever, and the deadlock breaker (entry 51) cannot see the pair
  (no leader).
- **Fix:** inputs 65..67 stay the nearest conflict (truthful). The junction obstacle (the own-ahead injection) leaves
  out a stopped (driving, < 0.5 m/s) conflicting car that waits for me: I am nearer the conflict point than its front by
  more than 0.5 m, or as near and the lower slot; when it is on the point, only if my front is past the point too and I
  am the lower slot (obs.rs `junction_yields_to_me`; exactly one of a stopped pair goes). Fallback: the deadlock breaker's
  wait chain follows a policy car with no leader to its junction-obstacle car, so loops the rule leaves (3+ cars) are
  broken after `deadlock_break` s. GPU: `kernels/junction_priority.wgsl` (jyield, after model_jyield; `jobst` is now 4
  words per slot, word 2 = the obstacle car + 1) and `kernels/junction_priority_dl.wgsl` (junction waitsJ).
- **Alternatives:** changing inputs 65..67 too (they are what the nets learned; they stay true); a slot-order priority
  for every pair (would let a car far from the point go first).
- **Tests:** `bayenv-sim/tests/junction_flow.rs` (the rule; no geometry lets both of a stopped pair go);
  `bayenv-gpu/tests/wreck_flow.rs` (CPU vs GPU own-ahead input of every car with a junction conflict ahead).
- **Numbers:** see entry 56 (GPU 100k, collisions off, density driver, 15 / 30 / 60 min).

## 56. A 07:00 start does not release every earlier trip at once (`skip_stale_departures`, default on)

- **Date:** 2026-11-22
- **Cause:** the population's departures start at 06:00; a run starting at 07:00 released every trip that departed
  before the start in its first step (GPU host: 15,729 cars at 07:00:00 at 100k commuters, twice the busiest real
  15 min; the CPU the same: 3,152 at 20k commuters), all onto their first edges at once.
- **Fix:** trips departing more than `STALE_DEPART` (5 s) before the start are skipped (`Counters::stale_departures`;
  their commuters stay unfinished: evals that report arrival / commuters should subtract them). CPU `Sim::spawn` on the
  first step; GPU `set_population`. A pre-warm from 06:00 (an extra sim hour per eval) or seeding cars en route along
  their routes (not built) are the alternatives that keep those commuters.
- **Tests:** `bayenv-sim/tests/junction_flow.rs` (20k commuters: 3,152 skipped, 7 released in the first step; the
  JS 3,159); `bayenv-gpu/tests/wreck_flow.rs` (the GPU skips them). The wreck tests keep the burst (their crashes).

## 57. The car that waits for me is out of the conflict inputs too; a car held in the box stays inside its intersection (`junction_priority_inputs`, `control_past_stop`, default on)

- **Date:** 2026-11-22
- **Cause:** entry 55 alone changed nothing measurable (GPU 100k, collisions off, density driver: stopped > 5 min at
  60 min 30,843 before / 30,769 with it). The drivers stop on the conflict inputs themselves: the density driver
  treats a stopped conflicting car (65 < 1, 67 = 1) as an obstacle at 65 x 60 - 2 m, and L06 reads 65..67 too; leaving
  the waiting car out of the own-ahead injection alone did not release the pair. Second: a car that crosses a signal's
  stop line is "inside" that intersection's cluster (its other stop lines, e.g. a divided road's median line, are not
  its control) for 15 s only (sim.js); a car held in the box longer then saw its own intersection's inner stop line,
  red for it, 0-24 m ahead, and stopped for it (the in-box queue heads of the training agent's D20-L06 dump showed a
  red / green stop line 0-24 m ahead).
- **Fix:** `junction_priority_inputs`: with junction_priority, inputs 65..67 also leave out a stopped conflicting car
  that waits for me (the rule of entry 55; exactly one of a stopped pair sees the other). `control_past_stop`: the
  "inside" time refreshes while the car is in a junction box or slower than 2 m/s; the 15 s run once it moves on (CPU
  extra.rs control_obs; GPU `kernels/control_inside.wgsl` in leaders controlObs). Both off in js / js_model.
- **Tests:** `bayenv-sim/tests/junction_flow.rs`: two stopped cars on crossing connectors of a real junction (A 1 m,
  B 4 m from the point): A's input-65 distance 1.0 m in the JS and with entry 55, none with the inputs flag; B keeps A
  as its obstacle in all three; a car held in the box 20 s after a stop line: the JS forgets the cluster (-1), the fix
  keeps it.

## 58. Fixed 0.3 s pedal delay (`fast_reaction`, default on)

- **Why:** a human-realistic reaction time is not required, and the trait delay (0.6 - 1.8 s, median 0.9 s, applied to
  every pedal change) was the largest single source of rear-ends and signal / stop violations (entry 53; a 0.75 s
  clamp: seed 3 crashed vehicles 604 -> 499, rear-ends 292 -> 123, signal violations 4601 -> 1848).
- **Model:** with `fast_reaction` (SimOpts / GpuOptions, default on, SimOpts::js() / GpuOptions::js_model() off) every
  driver's pedal delay is round(0.3 s / dt) ring steps (bayenv-sim FAST_REACTION_S, ModelFlags::pedal_fixed_steps in
  alloc / set_reaction_time; GPU par delaySteps in sim.rs par_words). Steering keeps steer_delay (0.15 s). The
  reaction-time trait is unchanged as an input (lane-change gap margins, the agent profile).
- **Alternatives:** the trait delay (JS); a 0.75 s clamp (entry 53); a two-tier anticipated / surprise delay
  (0.7 - 1.0 / 1.2 - 1.8 s: seed 3 crashed vehicles 615, rear-ends 181, not adopted).
- **Tests:** physics / sample-based tests that measure against the trait delay run with the flag off (physics_fixes,
  hill, pedals, junction_obstacle, wreck_flow, flag_effects, obs_v3_parity). No A/B run for 0.3 s itself.
- **On camera:** "Our drivers react in three tenths of a second: superhuman, on purpose."

## 59. Traffic-aware route choice at departure (`depart_reroute`, default on)

- **Why:** routes are baked into the population at free-flow cost (entry on routing in the 2026-11-22 scale audit), so
  new departures drive straight into existing jams; the live penalty map was used only for cars already stuck
  (stopped > 90 s, once per 300 s). At 100k commuters (L08 policy, seed 777, 06:00, 3 h) only 53.5 % of the trips
  that had time to finish (leg 0, depart + 1.5 x free-flow <= window end) arrived, falling from 90 % under 2 km to
  21 % over 50 km; most failures were still driving, in jams.
- **Diagnosis:** no edge is over capacity under the population routes (busiest 0.78, motorway p99 0.18), so a static
  assignment (MSA / Frank-Wolfe with BPR delays) would not move routes. With collisions off the same run reached only
  57.4 %: the jams are discharge failures (queue heads on freeways are cars stopped at a lane end that never merge),
  not overload and not wrecks. Rerouting cannot fix a stuck head, but it keeps new trips out of the frozen queues.
- **Model:** at departure (bayenv-sim Sim::spawn / Sim::depart_routes; GPU host enqueue_spawns / depart_routes), a
  trip whose population route crosses an edge with a live traffic penalty (the existing reroute EMA, sampled every
  60 s: penalty = len / max(0.5, v) - len / limit on edges below 0.7 x limit) is routed again from its first edge
  with the penalties (A* weight 1.25, no avoid set). It takes the new route only when free-flow time + penalty is at
  least DEPART_REROUTE_GAIN = 60 s lower than the rest of its route (the stuck-car margin). Queries of one spawn pass
  run as one parallel router batch and are applied in order; the result is a pure function of the penalty map, so
  runs stay deterministic. CPU: the route chosen at the first spawn attempt is kept until the trip spawns (like a GPU
  queue entry). Counted in Counters::depart_reroutes. Needs `reroute`. Off in SimOpts::js() / GpuOptions::js_model().
- **Alternatives:** (b) periodic en-route rerouting of every car (more A*, and stuck cars cannot leave a queue
  anyway); (c) iterative static assignment (no edge is congested in a BPR sense, see above); stochastic route
  choice (spreads load but ignores where jams actually are).
- **Numbers (GPU, L08, seed 777, 06:00, 3 h, fair metric, arrived / crashed):** 30k: off 83.9 % / 2.6 %, on 90.1 % /
  2.3 %. 10k: off 96.9 % / 0.7 %, on 97.7 % / 0.7 %. 100k: off 53.5 % / 6.3 %, on 64.8 % / 7.4 % (+11.3 points; > 50 km trips unchanged at ~20 %). Wall time
  +30-55 % (30k 1,922 -> 2,986 s; 100k 5,084 -> 6,584 s), from the A* queries.
- **Tests:** junction_obstacle (a CPU / GPU scenario comparison) runs with the flag off.
- **Policy:** the new route replaces the population route before the car starts, as the stuck reroute already does, so
  route-relative inputs (guidance, traffic ahead) stay consistent; policies trained on static routes see more
  surface-street driving, which a short fine-tune can cover.
- **On camera:** "Before a car leaves, it checks live traffic, like Maps does, and skips the jams it can see."

## 60. Commuters leave for a desired arrival time (`PopConfig::arrival_demand`, default on)

- **Why:** the departure curve (16 x 15-min shares, 06:00-10:00) releases trips by clock time whatever their length,
  so a 60 km commuter leaves at the same times as a 2 km one, and the work start is derived from the departure. Real
  commuters choose when to arrive and leave earlier for longer trips.
- **Model:** with `departures: Curve` and `arrival_demand` (PopConfig, default on; `PopConfig::js()` off for the
  population oracle), the desired arrival is ARRIVE_LATEST (10:00) - min(ARRIVE_SPAN 3.5 h, Gamma(k 3, theta 35 min)):
  left-skewed, mode 08:50, mean 08:15, sd 61 min, ~11 % before 07:00, ~6 % after 09:30, none after 10:00. Departure =
  arrival - DEMAND_CONGESTION (1.3) x free-flow time - a buffer U(0, 10 min). work_start = the desired arrival (the
  time-to-work-start input and the on-time metric use it). The draws come from a separate per-commuter stream
  ("seed:id:arrive"); the main stream takes the same two draws as the curve, so homes, workplaces, routes, vehicles
  and traits are identical with the flag off. GpuPopulation::generate_with takes a full PopConfig.
- **Data:** the ACS "time leaving home" table (B08302) needs an API key from this machine, so the shape is a
  documented reversed Gamma fitted by eye to the target (mode 08:45-09:00, long early tail, sharp drop after 09:30).
  The congestion factor is L08's measured trip time / free-flow (p50 1.30 at 10k, 1.39 at 100k); a per-edge prior-run
  time table is the refinement.
- **Alternatives:** keep the curve and add a work start (no distance dependence); reversed log-normal or skew-normal
  (similar shape, unbounded); per-edge expected times from a prior run (needs a data file per population size).
- **Metrics:** run 04:30-11:30 (the earliest departures are ~04:35), ARRIVED % = outbound trips arrived / all
  commuters with a route (no exclusions), ON-TIME % = arrived within +-10 min of the desired arrival.
- **Numbers (GPU, L08, seed 777, 04:30-11:30, depart_reroute on; curve vs arrival demand):** 10k: ARRIVED 95.5 % vs
  95.8 %, ON-TIME 87.6 % vs 82.1 % (arrivals p50 5 min early: the buffer), crashed 1.1 % vs 1.3 %, mean trip 17.8 vs
  18.1 min. The first version (congestion 1.4, buffer 5-15 min, 05:30 start) left 1 % departing before the window and
  41 % on time (too early); hence 1.3 / 0-10 min / 04:30. 30k: ARRIVED 85.8 % vs 86.3 %, ON-TIME 78.4 % vs 74.3 %,
  crashed 3.6 % vs 4.5 %, mean trip 17.5 vs 18.8 min. 100k (arrival demand): ARRIVED 54.7 %, ON-TIME 46.2 %, crashed
  9.2 %, mean trip 18.1 min (wall 4.6 h); curve: 59.9 % / 51.9 % / 8.6 % / 17.0 min. Arrival demand costs ~4 points
  on time at 30k and ~5 points arrived and on time at 100k (the 0-10 min buffer meets more congestion than the 1.3
  factor assumes; it packs departures closer to the 08:00-09:00 starts). It is kept for realism: a demand change made only
  to raise the metric would be gaming it.
- **Tests:** population_gen (JS oracle) uses `PopConfig::js()`; cpu_vs_gpu, flag_effects and junction_obstacle
  (scenario tests calibrated on the 07:00 curve backlog) use the JS curve population on both backends.
- **On camera:** "Nobody leaves at a random time: each driver knows when they need to be at work and leaves early
  enough, so the long-distance commuters are on the road first."

## 61. Bounded-detour system-optimal nudge at departure (`detour_eps`, default 0.05)

- **Why:** the user's idea, after Google Research's field study ("Urban congestion relief experiments through
  routing-app interventions", Nature Cities 2026). They targeted the most congested segments and nudged only the trips
  that would cross them onto alternatives of similar time and road type. Under 2 % of trips were rerouted, and
  citywide speeds still improved.
- **Model:** this runs after depart_reroute (DECISIONS.md 59), in the same spawn pass on both backends (bayenv-sim
  Sim::depart_routes, GPU host depart_routes).
  - Jam edges: edges whose live EMA speed is below DETOUR_JAM_RATIO = 0.3 x the limit (`detour_jam`).
  - A trip whose chosen route (population route, or its traffic-aware route) crosses a jam edge is routed again on
    MARGINAL costs: free-flow + penalty x (1 + DETOUR_MARGINAL), where DETOUR_MARGINAL = 4 is the BPR power-4
    derivative x dt/dx = 4 (t - t0). This uses one more parallel router batch.
  - The trip takes the alternative only when all three hold:
    - its own expected time (free-flow + penalty) is at most (1 + eps) x the chosen route's;
    - it lowers the marginal cost by at least DEPART_REROUTE_GAIN = 60 s;
    - its main road rank (the HIGHWAY_RANK carrying the most length, `detour_main_rank`) is the same.
  - Counted in Counters::depart_nudges. Deterministic: a pure function of the penalty map, applied in order.
    eps 0 = off (the depart_reroute choice). 0 in SimOpts::js() / GpuOptions::js_model().
- **Alternatives:** iterative system-optimal assignment (every edge is under capacity in a BPR sense, DECISIONS.md 59);
  nudging every trip (not the study's design, and it moves the jams); a stochastic split between routes.
- **Numbers (GPU, L08, seed 777, 04:30-11:30, arrival demand; arrived / on-time / crashed / mean trip of arrivals):**
  - 30k, diverge_giveup off: eps 0 86.3 / 74.3 / 4.5 % / 18.8 min; eps 0.05 85.5 / 74.6 / 4.2 % / 18.5 min, with
    6.8 % of trips nudged (2,044 of 29,996). Neutral within noise.
  - 30k, eps 0.10: 86.5 / 74.8 / 4.0 % / 18.7 min (eps 0: 86.3 / 74.3 / 4.5 %).
  - 100k with diverge_giveup on (entry 62), eps 0 -> 0.05: 58.0 / 48.1 / 9.5 % / 19.5 min -> 58.9 / 49.1 / 9.3 % / 19.4
    min. 11.7 % of trips nudged (11,713 of 99,776).
  - Decision: keep the default 0.05. It is neutral at 30k and slightly positive at 100k (+0.9 arrived, +1.0 on time).
    eps 0.10 at 100k was not run (GPU time went to entry 63).
  - The jams at density are discharge failures (box gridlock and lane ends, DECISIONS.md 62), not route overload, so
    spreading demand has little to work on.
- **On camera:** "Like the Google study: only drivers headed into a jam get offered a route at most 5 % slower that is
  better for everyone."

## 62. A car stuck at the wrong-lane end of a diverge misses its exit (`diverge_giveup`, default on)

- **Why:** at 100k commuters most freeway queues were held by an L08 car stopped 1-17 m before a lane end, for
  40-120 min.
  - The leader-chain dump shows 5 of the 6 top freeway heads are at strict diverges where the car's lane continues
    onto the OTHER branch: it is in the wrong lane for its exit and waits forever for a gap.
  - The lane end is a route lane end, not missing pavement. The lane-end obstacle (leader -2) holds it at the gore.
  - Real drivers who cannot get over take the other branch, and the navigation reroutes them.
- **Model:** a navigation-level fallback only. It does not choose or force lanes and does not assist lane changes:
  getting into the right lane stays a driving skill the policy must learn.
  - Trigger: a driving car stopped > DIVERGE_GIVEUP_WAIT = 30 s, within DIVERGE_GIVEUP_DIST = 30 m of a lane end of
    its route, where the route's next edge is a strict hop its lane does not map onto but another strict out-edge
    takes it.
  - It then gets a missed exit onto that edge while still standing:
    - CPU (Sim::diverge_giveup, after integrate): a vs.missed entry, re-planned at once to [edge, took, path]
      (needs replan_at_missed_event).
    - GPU (kernels/model_integrate.wgsl MF_DIVERGE_GIVEUP): EV_MISSED via the current edge; the host's missed-exit
      reroute SET_ROUTEs [edge, took, path] while the car still stands there.
  - Checked again every 60 s of standing. f32 times on both backends. Off in SimOpts::js() / GpuOptions::js_model().
- **Alternatives:** a courtesy gap or an assisted merge (rejected by the user: lane choice is the AI's skill); a
  fine-tune on lane-end scenes (no training tonight); dropping the lane-end obstacle (the car would drive on into the
  other branch with its old route).
- **Numbers (GPU, L08, seed 777, 100k, 04:30-11:30, arrival demand, depart_reroute on, eps 0):**
  - off: ARRIVED 54.7 %, ON-TIME 46.2 %, crashed 9.2 %, mean trip 18.1 min.
  - on: 58.0 % / 48.1 % / 9.5 % / 19.5 min (+3.3 points arrived), with 17,893 missed exits.
- **Tests:** `bayenv-gpu/tests/diverge_giveup.rs` places a car stopped 10 m before a strict diverge in a lane that
  leads onto the unplanned branch, on both backends.
  - Off: no change.
  - On: nothing at 20 s; by 40 s the CPU route is [e, took, ...] and the GPU has reported one EV_MISSED; the car is
    still standing on e.
- **On camera:** "Stuck in the wrong lane at an exit? Real drivers give up, take the next exit and let the GPS fix it.
  Ours do too, instead of blocking the freeway for an hour."

## 63. A car the deadlock breaker sends first does not see its partner in the junction inputs (`deadlock_inputs`, default on)

- **Date:** 2026-11-25
- **Why:** after entry 62, 34 % of the 42k non-arrivals at 100k (GPU, L08, 04:30-11:30) queued behind about 1,040
  junction heads: stopped > 60 min, leader -3 (a junction yield), input 67 = 1 (the conflicting car stopped).
  - 412 of 1,031 heads in the final snapshot had gap 8.0 m: the deadlock breaker (entry 51, deadlock_policy) had
    chosen them to go first and moved their blocker to 8 m ahead.
  - Their junction inputs still showed the partner they were told to pass: input 65 (conflict distance) < 3 m, 67 = 1,
    and the junction obstacle (entry 45) in the own-ahead slot. L08 held (brake ~0.4, gas 0), the creep expired after
    10 s, the breaker fired again, for ever.
  - The breaker already removed that partner from yieldRequired (input 62, sim.js ctx.yieldRequired); the other
    junction inputs disagreed with it. This is an obs consistency fix: what the AI decides is unchanged.
- **Fix:** while a car's creep record is live (CPU Sim::creep_until > now, partner creep_ignore; GPU ctl 33 / 34
  from jdlApply), a stopped (driving, < 0.5 m/s) partner counts as a car that waits for it (the entry 55 / 57 rule).
  - It leaves the junction obstacle and, with junction_priority_inputs, inputs 65..67.
  - A partner that starts moving or crashes is seen again.
  - Needs junction_priority and deadlock_break > 0. CPU: obs.rs junction_obs. GPU: kernels/junction_priority.wgsl
    MF_DL_IN (jyield).
  - Off in SimOpts::js() / GpuOptions::js_model().
- **Alternatives:** letting the breaker ignore the obs, i.e. forcing pedals (that changes what the AI decides);
  a breaker that moves cars (a teleport); priority to the car already in the box (entries 55 / 57 already do this by
  geometry; the remaining heads are loops the breaker detects).
- **Tests:**
  - `bayenv-sim/tests/junction_flow.rs` deadlock_inputs_hide_the_partner_a_creeping_car_passes: B waits for A, 4 m from
    the point. B sees A; with a creep record past A, inputs 65..67 and the obstacle leave A out; with the flag off
    they keep it.
  - `bayenv-gpu/tests/deadlock_inputs.rs`: the same pair imported into the GPU, with ctl 33 / 34 written for B. B's
    input 65 is 0.079 without the record and with the flag off, and 1.0 with the flag.
- **Numbers (GPU, L08, seed 777, 100k, 04:30-11:30, arrival demand, diverge_giveup on, eps 0):**
  - off (entry 62's run): ARRIVED 58.0 %, ON-TIME 48.1 %, crashed 9.5 %, mean trip 19.5 min.
  - on: 64.8 % / 51.4 % / 11.0 % / 22.1 min (+6.8 points arrived).
  - Junction heads (stopped > 30 min, input 67 = 1) fell from 264 to 52 at 08:00 and from 1,031 to 511 at the end.
    Cars stopped > 5 min at 08:00 fell from 8.8k to 7.2k.
  - Junction crashes rose from 6.0k to 7.2k. Before 08:00 they are about level (2.1k vs 2.2k); the extra crashes come
    from the extra cars moving through the boxes later, and the share driving away at < 2 m/s is the same (43 %).
  - Left over (final snapshot): 329 of the 511 heads' wait chains end at a creeping car whose blocker is a body at
    <= 3 m (cars touching in the box): physical tangles that no priority rule can resolve.
- **On camera:** "The referee had already waved the car through, but its eyes still showed the other car in the way.
  Once we fixed what it sees, half the gridlocks dissolve on their own."

## 64. Input version 5: GPS-style lane guidance (`ObsMode::V5`, opt in)
- **Why:** at 100k with L08, about 5 % of the failures are freeway cars at the wrong-lane end of an exit, and 3.5 %
  are surface lane ends. The v3 / v4 row shows the next maneuver (type, distance, a left / right hint) and the own
  lane's end at <= 450 m, but not which lanes lead on. A three-lane move to an exit needs about 1 km of warning. A
  human driver gets that from the navigation app's lane arrows.
- **What:** `ObsMode::V5` (GPU) / `V4Encoder::new_v5` (CPU) / obs "v5" (Python) = the v4 row (1886) + 16 floats
  (OBS5 = 1902). Code: `bayenv-sim/src/lane_guide.rs` (the definition), `bayenv-gpu/kernels/perceive4.wgsl`
  laneGuideBlock.
  - The route is walked from the car's lane (at most 48 hops, 2 km). Every lane of the current edge is followed by
    lane keeping: strict hops shift, scaled hops scale, junctions use the lane's movement (a preferred one where the
    sim would otherwise divert the car: multi-lane in-edge >= 80 m). The first hop where some lane stops leading on
    is the decision point (a turn, an exit, a lane drop).
  - Revealed gradually and only near it. need = signed lane changes to the nearest valid lane. Freeway (decision
    in-edge limit >= 22 m/s): coarse "keep left / right" + distance from 2 km; the lane set from 500 + 400 m per lane
    change. Surface: coarse from 300 m; lane set from 100 + 75 m per lane change.
  - Block: coarse flag, keep left, keep right, distance / 2000, fine flag, my lane valid, need / 4, metres per
    lane change / 1000, valid flags for my lane -3..+3, freeway flag.
  - Information only. The sim never picks or forces a lane; before the reveal the block is zero and the AI picks
    lanes freely.
- **Alternatives:** a lane assist in the sim (ruled out: the AI must drive); showing the lane set at any distance
  (it would turn every car into an early lane-changer, and real drivers do not know a turn 5 km away); a single
  "target lane" input (hides that several lanes are fine, so every car would pile into one).
- **Tests:** `bayenv-gpu/tests/obs_v5_parity.rs` (the v4 parity test at V5 width; the lane block must be exercised:
  at 10k, ~8 % of rows get the coarse hint and ~2 % the lane set). Lane block max |CPU - GPU| = 2e-6.
- **On camera:** "We gave the AI what your phone gives you: 'keep right, use the two right lanes', a kilometre
  before the exit, and not a moment earlier."
## 65. (was 53 on branch crash-forensics, 7548dda; cherry-picked onto fast-reaction-v4 2026-11-27) Crash forensics: side-lane neighbours past the edge end, ramp cars visible before their gore (`side_lookahead`, `ramp_merge_visible`, default on); `physics::brake_decel`

- **Date:** 2026-11-22
- **Question:** the training side's base heuristic teacher has ~600 crashed vehicles in 25 sim-min at 30k commuters
  (07:00, dt 0.05): is that the environment? Three teacher redesigns only moved the crashes around.
- **Method:** every car on the base teacher, a rolling 5 s per-step history per car (pose, edge / connector / lane,
  speed, accel, commanded and applied pedals and steering, the teacher's inputs: leader id / gap / speed, side
  neighbours, junction control / yield, lane end, guidance), dumped for both cars of every car-car contact. Seed 3,
  07:00-07:25: 1271 crash events (988 car-car), 604 crashed vehicles, 422 scenes. The 988 car-car events are 576
  pair incidents (contact-episode re-reports and chain pushes through queues stopped at 0 m gap). 30 incidents
  sampled after t + 120 s (10 junction box, 10 off-connector non-rear-end, 10 queue rear-ends) and reconstructed.
- **Breakdown (30):** reaction delay 10 (queue creep with the 1.0-1.5 s pedal delay, braking behind a braking
  leader, stop-line overruns), junction-box geometry / perception 9 (adjacent boxes on short edges, converging
  connectors from adjacent lanes, a stopped in-box body seen at 3 m: the known class, fixed elsewhere), converging
  in-edges drawn overlapping before an added-lane merge 2, heavy-vehicle brake mismatch 2, side neighbours on the own
  edge only 1, ramp car hidden until its gore 1, driver (the teacher brakes at most at its trait max_decel, ~4-6
  m/s^2, and late at freeway speed) 5.
- **side_lookahead:** obs v1 / v2 `neighbors` (and the teacher's lane-change gap check that reads them) looked for
  side-lane cars on the own edge only (JS fillNeighbors). On short city edges a stopped car 10 m past the edge end in
  the target lane was invisible (a 20 m/s lane change into it, 29 km/h); a car forced out of an ending lane merged in
  front of a 27 m/s car still on the previous edge. Now a side lane with no car ahead on the own edge takes the first
  car of its continuation on the next route edges (as the own-lane leader look-ahead: junction movement, mapLane, up
  to 3 edges / leader_lookahead) or a zipper candidate of the node ahead entering the continuation before me (a ramp
  car into lane 0 included); with no car behind, the frontmost car of the route's previous edge heading into the lane.
  CPU: leaders.rs `side_ahead_next` / `side_behind_prev`, obs.rs `fill_neighbors`; GPU: kernels/model_sense.wgsl
  MF_SIDE_LOOK (obs v2). obs v3 (body sectors) is unchanged.
- **ramp_merge_visible:** the zipper gives the car closer to the merge node priority, but a ramp car was hidden from
  the mainline until it passed its gore ("the ramp yields"). By distance it does not yield there, so it appeared as
  leader 1-3 m ahead of a mainline car closing at 10 m/s (freeway sideswipes at the 7659 / 48948 merge). The ramp car
  that goes first is now a leader candidate before its gore too. CPU: leaders.rs lead_base; GPU:
  kernels/model_leaders.wgsl MF_RAMP_VISIBLE.
- **physics::brake_decel(p, heavy_brakes):** with `heavy_brakes` the dynamics brake trucks / buses at 4.7 m/s^2,
  VEHICLE_PARAMS keeps the JS 6.5, and a controller mapping a target deceleration to the pedal (the teacher's
  pedalsFor) brakes them 28 % short. The helper returns what the dynamics apply; integrate uses it.
- **Not changed (numbers for the coordinator):** the reaction delay. Same seed with every car's pedal delay clamped
  to 0.75 s (steering unchanged; the teacher's trait reaction time unchanged): car-car rear-end events 292 -> 123
  (-58 %), signal violations 4601 -> 1848, stop violations 1184 -> 328, crashed vehicles 604 -> 499 (-17 %), crash
  events 1271 -> 1124. Seed 4 (with side_lookahead): rear-ends 305 -> 92 (-70 %), crashed vehicles 704 -> 473
  (-33 %), signal violations 4725 -> 1823. A kinematic counterfactual on the recorded rear-ends (the striker's own
  final brake command, applied 0.75 s after it was issued) avoids 107 of 196 rear-end incidents. A human's brake
  reaction to an expected event is ~0.7-1.2 s and following is anticipatory; the population's 0.6-1.8 s applies to
  every pedal change, also to a planned stop behind a car standing still. Whether to shorten it (or separate
  anticipated from surprise braking) is a modelling decision for the coordinator.
  Also not changed: contact-episode re-reports (entry 25; a bus pushing a wreck it hit logged 6 events, Δv summing to
  57 km/h) and the converging-in-edge geometry (2 incidents in 25 min).
- **Effect (seed 3, 25 min):** side_lookahead alone: crash events 1271 -> 1251, crashed vehicles 604 -> 590, car-car
  rear-ends 292 -> 265: correct inputs, small in aggregate (seed 3 vs seed 4 base differ by 15 %). The bulk of the
  crashes is the reaction delay and the junction-box class.
- **Alternatives:** time-to-node priority for ramp merges (the ramp car that arrives later yields at the gore): a
  larger change of the zipper; the side look-ahead through every in-edge of the previous node (ambiguous upstream:
  the route's previous edge is where a car in my target lane comes from).
- **Tests:** `bayenv-sim/tests/crash_forensics.rs`: merge-s1 ramp car 40 m before the node is the mainline car's
  right-ahead neighbour (15.5 m, flag off: none); grid-s1 a car 12 m past the edge end / 10 m before its start is the
  right-ahead / right-behind neighbour (flag off: none); merge-s1 the ramp car 10 m before its gore but closer to the
  node is the mainline car's leader (flag off: hidden); `brake_decel` matches the dynamics. bayenv-gpu kernels.rs
  patch test; obs parity (examples/obs_sweep, 5000 commuters, 3 / 6 min): inputs 12-19 equal on CPU and GPU with the
  flags on; with GPU `side_lookahead=0` they differ in the rows the look-ahead fills.
- **On camera:** "We recorded the last five seconds before every crash. A third of the rear-ends were cars that saw
  the brake lights and pressed the brake in time; our drivers' feet just arrived a second and a half later."
