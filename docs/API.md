# JS API (CPU sim)

## Setup

* Node ≥ 22. No `npm install` needed for the CPU sim.
* GPU sim: a WebGPU browser (Chrome/Edge ≥ 113). Headless tests use the installed Chrome via
  `test/gpu/run.mjs` and the `puppeteer` library (see `src/gpu/README.md`).
* Python 3 only for the OSM → road-pack build tools (`tools/build_*.py`).

```
npm test                 # CPU unit/integration tests (~3-4 min)
npm run smoke            # synthetic world, prints steps/s
npm run smoke:real       # the real Bay Area world (first load ~90 s: junctions built in memory unless data/junctions.bin exists)
node test/gpu/run.mjs test/gpu/actions.html     # GPU: external actions + observations
node test/gpu/run.mjs test/gpu/physics.html     # GPU vs CPU physics
```

## API (CPU, `src/sim/env.js`)

```js
import { createTrainingEnv } from './src/sim/env.js';
const env = await createTrainingEnv({ density: 2000, trafficMode: 'full', seed: 1 });  // real world from data/
for (;;) {
  for (const { slot, agent, obs } of env.observe()) env.act(slot, { steer, gas, brake });
  env.step();                      // dt = 0.1 s
}
```

* **Multi-agent, all cars are agents.** `env.observe()` returns every driving car this step. A car you don't
  command holds `{steer 0, gas 0, brake 0.3}` (`opts.defaultAction`). There is no background traffic model.
* **Action:** `steer` ∈ [−1, 1] = target road-wheel angle as a fraction of `maxSteer` (actuator lag + slew rate
  in the physics), `gas`, `brake` ∈ [0, 1]. Actions pass through each driver's **reaction-time delay**
  (0.6–1.8 s, log-normal, `vs.delaySteps`) before they act.
* **Observation:** a structured object per car (`src/sim/obs.js` header: lane frame, speed, neighbours,
  next traffic control and its state/time-to-change, lane ends, junction conflicts, oncoming traffic, grade,
  vehicle geometry). `env.observe({ v3: true })` adds `obs.v3`, a 358-float vector of ego-frame bodies (16 nearest
  in 8 sectors × 16 features), mirrors/blind spots, control extras and command history (`src/sim/obsLayout.js`).
  The GPU sim also emits a flat 70-float "v2" vector (`src/gpu/README.md`); the CPU has no flat v2 encoder.
  Full per-car state (3-D pose, velocities, dimensions, flags incl. crashed/disabled, applied brake) is in
  `env.sim.vs` (struct of arrays, `src/sim/LAYOUT.md`); signal states via `env.sim.controls`, wrecks /
  incidents via `env.sim.crashes` / `env.sim.activeCrashes`, placed obstacles via `env.sim.obstacles`.
* **Termination (per car):** arrival; crash with own Δv ≥ 10 km/h (disabled); running out of fuel (stranded);
  not arrived by the end of the run (default day 05:00–13:00). Waiting is never a failure. `env.outcomes()`.
* **Worlds:** `trafficMode` `'empty'` (cars don't interact), `'sparse'` (+ stopped wrecks), `'full'`;
  `obstacles`, `staticObstacles`; synthetic worlds in `data/scenarios/` (`src/scenarios/README.md`).
* **Seeding:** population + sim RNG from `seed`; runs are bit-deterministic for the same seed and actions
  (checked: two runs → identical state hash). On dry asphalt the physics is bit-identical to the original project's
  env; road surfaces (below) change the state wherever a car's wheels are on another surface.
* **Headless:** yes; the sim never loads rendering code.

Measured (Apple M-series laptop): CPU real world, 2,000-commuter population at ~06:20: ~3,000 steps/s with
~20–100 cars on the road (≈55k agent-steps/s; cost scales with active cars); synthetic 300 agents ~6,500
steps/s. GPU real world: 10k cars 1.47 ms/step, 100k cars 4.68 ms/step.
