# bayarea-driving-env

A multi-agent driving environment of the San Francisco Bay Area (San Francisco ↔ San Jose, both sides of the bay and
the bridges), built from OpenStreetMap and USGS 3DEP elevation. Every car is driven by actions you supply.

* **Real roads and terrain:** freeways down to local streets, with lanes, ramps, junctions, bridges, tunnels and real grades.
* **Real traffic controls:** signals, stop signs and ramp meters from OSM, merged with San Francisco and San Jose city
  data. Signal timing is synthetic.
* **Physics:** tyres, weight transfer, braking, road surfaces, collisions, wrecks that block lanes, and fuel.
* **Fast:** 10,000 cars in 0.64 ms per step and 100,000 in 3.50 ms on an Apple M4 Max (`rust/BENCHMARKS.md`).
* **Three ways to run it:** Python or Rust (GPU or CPU), Node (CPU), or a WebGPU browser.

## Quickstart (Python)

Needs a Rust toolchain (`rustup`, stable) and Python ≥ 3.9. The world data is already in the repo.

```
cd rust && python3 -m venv .venv && .venv/bin/pip install maturin numpy
(cd crates/bayenv-py && ../../.venv/bin/maturin develop --release)   # builds and installs the `bayenv` module
cd ..
```

Save this as `example.py` in the repo root and run it with `rust/.venv/bin/python example.py`:

```python
import numpy as np, bayenv
venv = bayenv.VecEnv("data", n_envs=4, n_cars=10000, seed=11)    # 4 independent envs on one GPU, one shared world
A = np.zeros((venv.n_envs, venv.n_slots, 3), np.float32); A[..., 1] = 0.3   # [steer, gas, brake] per car
obs = venv.step_observe(A, k=1)       # float32 (n_envs, n_slots, 70) observations
crashed = venv.crash_flags()          # bool (n_envs, n_slots)
```

`bayenv.Env` is the single-env form, and `backend="cpu"` runs the CPU sim. Full API: `rust/README.md`.

## Quickstart (JavaScript)

Needs Node ≥ 22, with no `npm install`. `npm run smoke` runs a small synthetic world.

```js
import { createTrainingEnv } from './src/sim/env.js';
const env = await createTrainingEnv({ density: 2000, trafficMode: 'full', seed: 1 });
for (;;) {
  for (const { slot, agent, obs } of env.observe()) env.act(slot, { steer: 0, gas: 0.3, brake: 0 });
  env.step();                      // dt = 0.1 s
}
```

Actions, observations, when a car's trip ends, and tests: `docs/API.md`.

## Viewing the world

```
npm run build:tiles       # roads (~230 MB, ~30 s)
npm run build:landscape   # optional: terrain, buildings, trees (~110 MB, ~5 min)
npm run serve             # http://127.0.0.1:8000/world.html
```

Camera controls and URL options: `docs/VIEWING.md`.

## Rebuilding the world

You only need this to change the map. `npm run unpack && npm run build:world-derived` rebuilds the derived files, and
`npm run verify:world` checks them. Details: `docs/DATA.md` and `docs/WORLD-BUILD.md`.

## Limitations

There is no weather, and no pedestrians, cyclists or parked cars. Buildings exist only in San Francisco, and traffic
controls outside San Francisco and San Jose come from OSM alone. Full list: `docs/LIMITATIONS.md`.

## More docs

| | |
|---|---|
| Rust layout and design decisions | `rust/ARCHITECTURE.md`, `rust/DECISIONS.md` |
| How the Rust sim differs from the JS one | `docs/MODEL-FIXES.md` |
| Data files, coordinates, road surfaces | `docs/DATA.md`, `docs/SURFACES.md` |
| Traffic control sources and coverage | `docs/CONTROLS.md` |
| Elevation | `docs/ELEVATION.md` |

## Licence

Code: MIT (`LICENSE`). Map data © OpenStreetMap contributors, ODbL 1.0. Elevation: U.S. Geological Survey, 3D Elevation
Program (public domain). See `NOTICE` for the other data sources.
