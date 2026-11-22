# Input version 4: a field of view

Input version 3 shows each driver the 16 nearest cars: 2 per 45° sector, within 100 m. At 30,000–100,000 commuters,
car-car crashes start the gridlock, and 45 % of them are slow collisions inside junction boxes between movements the
sim already knows conflict. In a queue, the cars on the approach behind and beside a driver fill its 16 slots, and a
car crossing the junction ahead is not in the list. The user's brief: "It should have some kind of field of view and
be able to vaguely sense the number of cars in front of it… actually know where cars are. I can keep track of hundreds
of cars in my head." And: "looking in front of me I can see a bunch of cars and I know I need to slow down; it's not
just 12 cars I'm considering when I control my speed."

Version 4 keeps the 358 v3 floats unchanged and appends 1,528 (1,886 in all). A v3 net's weights carry over to the first part.

- CPU: `crates/bayenv-sim/src/obs_v4.rs` (`V4Encoder`; Python `Env(backend="cpu", obs="v4")`).
- GPU: `GpuOptions::obs = ObsMode::V4` (Python `obs="v4"`): `crates/bayenv-gpu/kernels/traffic4.wgsl` and
  `kernels/perceive4.wgsl`, run after the v3 sense / perceive.
- The CPU encoder is the definition. `tests/obs_v4_parity.rs` and `examples/obs_sweep.rs … v4` compare the two.
- DECISIONS.md 52.

## Layout

| inputs | block | content |
|---|---|---|
| 0..357 | v3 | unchanged (obs_v3.rs) |
| 358..361 | junction header | valid; distance to my movement's start / 150 m (0 inside); conflicting approaches / 4; I am in the box |
| 362..385 | 4 approaches × 6 | valid; cos, sin of the approach's end heading relative to mine; cars within 60 m of its end (box included) / 10; nearest conflicting car's time to the conflict point / 10 s (1 = none); a car on a conflicting connector short of the conflict point |
| 386..445 | traffic ahead | 3 lanes [left, own, right] × 5 bins [0–50, 50–100, 100–200, 200–350, 350–500 m] × [density / 150 cars/km, mean speed / 30 m/s, slowest speed / 30 m/s, coverage] |
| 446..1885 | grid | 6 channels × 16 rows × 15 columns, channel-major |

Index of an input:

- approach k (0..3), feature f (0..5): `362 + 6k + f`;
- traffic lane q (0 left, 1 own, 2 right), bin b (0..4), feature f (0..3): `386 + 20q + 4b + f`;
- grid channel c (0..5), row r (0..15), column x (0..14): `446 + 240c + 15r + x`.

### The grid

- Ego frame, rotated to my heading. Rows are 10 m along: row 0 is 40..30 m behind me, row 15 is 110..120 m ahead.
  Columns are 5 m across: column 7 is my lane (2.5 m either side of my centre line), column 0 is 37.5..32.5 m to my
  right, column 14 is 32.5..37.5 m to my left. The columns are centred on me on purpose. The first layout had 16
  columns of ±40 m, so a cell boundary ran down my centre line. A car straight ahead in my lane (left ≈ 0 ± 1 mm) then
  fell left or right of it by f32 / f64 rounding: 68 of 1,184 rows differed between CPU and GPU in the 10,000-commuter
  sweep. This is the boundary problem DECISIONS.md 50 fixed for the v3 sectors.
- A car is binned by its centre. Channels, per cell:
  0. count, min(n / 3, 1);
  1. mean relative forward velocity / 20 m/s (clamped to ±1);
  2. mean relative lateral velocity / 20 m/s (clamped to ±1);
  3. mean cos of the heading difference;
  4. mean sin of the heading difference;
  5. share of the cell's cars that are stopped (< 0.5 m/s) or crashed.

  Empty cells are all 0, and channel 0 tells empty from "a car at my speed".
- Field of view: a car counts if it is within 100° of my heading (fwd ≥ cos(100°) · d), or within 30 m in any
  direction (mirrors). The forward cone covers the whole grid ahead and to the sides, so in practice the blind zone is
  the rear sector more than 30 m behind (parts of rows 0..1).
- No occlusion. A car behind a bus is seen. See "Not done" below.
- Driving and crashed cars count. Refuelling cars (in a station lot) do not.

### Same road surface (elevation)

A fixed height band fails on hills. On a 10 % grade, the leader 100 m ahead on my own road is 10 m higher. v3 uses
|dy| < 2.5 m, so it drops that leader. On the real map that happens at 45,141 places, where a car 60–110 m ahead on my
edge or the next is 6 m or more above or below me. v4 includes a car j on edge f in my grid (me on edge e at s) when
any of these holds:

1. f = e. My own edge, at any grade.
2. f is in e's road-graph neighbourhood, and its graph distance satisfies D(e, f) ≤ 1.5 · d + 10 m, where d is the
   straight-line distance to the car.
   - The neighbourhood holds the edges with an end within 150 m of road of either end of e, undirected. That covers
     the next and previous edges, cross streets and junction connectors at my junction (a car on a connector keeps
     its in-edge), and a ramp merging into my road.
   - D is the road distance between the nearer ends.
   - The distance test rejects a road that is near in space but far by road. An overpass is 5–10 m away in a straight
     line but 150+ m away through its ramps.
3. Fallback, for a car on an edge outside my neighbourhood or one that failed the distance test: |y_j − y_road| < 3 m.
   y_road is my edge's centre-line height at s + fwd (clamped to the edge). This admits a parallel street or frontage
   road at my level, and an opposite carriageway that is not connected near me.

The neighbourhoods are precomputed per edge: one Dijkstra per edge with a 150 m cutoff, in parallel. On the Bay Area
map (291,155 edges) that takes 0.1 s, and gives 7.5 M words (25.9 per edge), 31 MB, uploaded as is to the GPU. The
lookup is a binary search over the ~26 sorted words.

Checked on the real map (`crates/bayenv-sim/tests/obs_v4_surface.rs`, places found by geometry, not by edge id):

| case | found | result |
|---|---|---|
| Bay Bridge west span, upper deck (westbound, edge 50874) over lower deck (eastbound, 50756), about 4 m apart in plan, 14–19 m in height | 3,510 point pairs | the other deck is never seen; the same deck 100 m ahead is |
| all stacked bridge decks of ≥ 4 lanes | 3,886 point pairs | other deck seen 0 times |
| overpass: a bridge edge over a road not on a bridge, ≥ 5 m apart | 3,020 crossings | the other level is seen in 39 (1.3 %): interchanges whose ramps are short enough to be "the same road" by graph distance |
| steep hill: a car 60–110 m ahead on my edge or the next, ≥ 6 m higher or lower | 45,141 | all seen (v3's 2.5 m rule: none) |
| on-ramp: a car 20 m before the end of a ramp, me 40 m before the merge node | 1,494 | all seen |

### Junction summary

- The junction is the one my next movement crosses, within 150 m. Like perceive.js movementAhead, that is my
  connector if I am in the box.
- The approaches are the in-edges of the movements in my movement's conflict list (sim._conflicts: world conflicts
  plus paths within 4.2 m), except my own in-edge.
- Up to 4 approaches, ordered by the relative heading of the approach's end, from −π. With more than 4 (rare), the
  first 4 in that order.
- Per approach, I walk the lane lists of the in-edge, which include its cars in the box:
  - every car within 60 m of the edge's end counts;
  - for a car whose next movement conflicts with mine: time to the conflict point (0 when on it, as junctionObs);
  - "in box" when that car is already on the conflicting connector.
- Not followed upstream: on an approach edge shorter than 60 m, the cars on the edge before it are not counted.

### Traffic ahead ("brake lights far ahead")

- At freeway speed, 120 m is about 4 s, so the grid alone is short-sighted.
- Shared aggregates, once per step: per (edge, lane, 25 m bucket), the car count, the speed sum and the slowest speed,
  in integer cm/s. Crashed cars count at 0 m/s. Bay Area map: 1,984,217 buckets, 24 MB.
- GPU: `traffic4.wgsl` tclear and tcount, atomics on integers, so they are order-free and equal to the CPU's
  `TrafficAgg::build`.
- Each car walks its route: every bucket that starts ahead of it and whose centre is less than 500 m ahead goes into
  its distance bin. That is at most 20 buckets × 3 lanes.
- Lanes are counted from the left edge of the road across edges, so a lane added or dropped on the right (ramps) keeps
  me in my lane.
- Coverage is the share of the bin that has that lane on my route. It is 0 when there is no such lane or the route
  ends.

## Cost

Per car, GPU:

| block | cost |
|---|---|
| grid | one hash scan like v3's perceive: about 8×8 cells of 25 m around a circle of 94.5 m ahead of me. Per candidate in the rectangle: one neighbourhood lookup (5 loads) and 6 read-modify-writes into the car's own row. Plus zeroing and normalising the 1,440 floats. |
| traffic | ≤ 60 bucket reads of 3 words |
| junction | ≤ 4 approaches × their lane lists within 70 m of the end, each car against my conflict list |
| shared | traffic buckets: one clear (2 M × 3 words) and one atomic pass over the cars per step |

Measured (`examples/bench.rs … v4 --profile`, `examples/obs4_bench.rs`; M-series Mac, other jobs running):

| | 10,000 | 100,000 |
|---|---|---|
| GPU, `perceive4` + `traffic4` per step (bench: cars scattered at rest, all policy cars, every car decides every step) | 0.73 ms (perceive4 0.63, bucket clear 0.07, count 0.04) | 8.85 ms (perceive4 8.12, bucket clear 0.63, count 0.11) |
| GPU, v3 `perceive` for comparison | 0.22 ms | 3.0–3.3 ms |
| GPU, whole step, v3 → v4 | 2.2 → 2.9 ms | 9.6 → 18.5 ms |
| CPU, v4 block alone (encode_batch, 14 rayon threads; 07:30, early and sparse: 0.1 / 0.5 occupied cells per row) | 4.5 ms for 3,185 cars (1.4 µs per car) | 66 ms for 28,422 cars (2.3 µs per car) |
| CPU, the whole v4 row against v3 | 12.8 against 8.3 ms | 159 against 93 ms |
| CPU, whole v4 row at density (30,000 commuters at 07:10, 3.1 occupied cells per row, obs_sweep) | 35 ms for 3,896 cars (9 µs per car) | |

The 100,000 bench is the densest case: 98,476 cars driving, scattered at once. There `perceive4` is 2.7× v3's
perceive, and the GPU step doubles. With `decide_every` k, the sense / perceive kernels run only for the cars due a
decision, so the cost drops by about k. The bucket clear (2 M buckets) is a fixed 0.6 ms at 100,000 capacity.
Possible later optimisations:

- accumulate the grid in workgroup memory for a tile of cars instead of read-modify-writes into the row;
- clear only the buckets touched in the last step.

The row is 7.5 KB, against 1.4 KB for v3. At 100,000 cars:

- the `inputs` buffer is 754 MB;
- an f32 readback of every row is 754 MB per decision (f16 halves it).

For the host-side trainer this readback, and the net, cost more than the encoding. See "Training side" in the
DECISIONS entry.

## Alternatives considered

- **Raycast lidar** (e.g. 64 rays: distance, closing speed, type of the first hit):
  - for: small (~200 floats), occlusion for free;
  - against: each ray stops at the first car, so it cannot count a queue or see the car behind the first one
    crossing the box, which is the cue that was missing;
  - against: costs ray × candidate box intersections, which is more than binning;
  - against: the hit order and the near-tangent rays are fragile between f32 and f64, so parity is harder.

  Rejected.
- **Attention / graph over the K nearest cars** (K = 64):
  - still a nearest-first selection, so in a queue the slots fill with the queue;
  - on the GPU, a per-car top-K selection with ties that must match the CPU exactly (DECISIONS.md 50 needed
    `sector_snap` for 16);
  - O(K²) attention in the trainer.

  Rejected for now. The grid is a fixed-size image, so a small CNN is cheaper per car than attention over 64.
- **A larger K in the v3 set** (32 or 64 bodies, 16 floats each, 512–1,024 floats): the same crowding at higher cost,
  no counts. Rejected.
- **A finer grid** (4 m × 4 m over the same area, 40 × 20 cells × 6 = 4,800 floats): 2.5× the row and readback, with
  little gain. The 16 v3 bodies already give the precise near positions; the grid's job is awareness. Rejected.
- **A fixed |dy| band for the layers** (v3, 2.5 m): fails on hills (above). Rejected.
- **Occlusion**: a per-car shadow test of every candidate against every nearer candidate is O(n²) per car. That is
  10⁴–10⁵ operations at density, × 100,000 cars. A cheap version (nearest hit per angular bin, then a second pass)
  doubles the hash scan. Not done. The FOV mask is geometric only.

## Why the grid

- Its cost per car does not depend on how many cars are around. Counts saturate gracefully.
- Its layout matches a junction: the cross street is a band of cells, the box a few cells.
- A convolution shares weights across positions.
- Accumulation is order-free, so CPU / GPU parity does not hinge on selection ties.
- The traffic-ahead block covers the distance the grid cannot, cheaply, through aggregates shared by all cars.
- The junction block gives the conflict-aware count ("how many are coming from the left") that a grid shows only
  implicitly.

## Parity

- `crates/bayenv-gpu/tests/obs_v4_parity.rs` (part of check.sh): the obs_v3_parity setup, 1,000 and 10,000
  commuters from 07:30, steer_delay 0.15, steps 5 / 45 / 200. All 1,886 inputs agree within 1e-3 in all but 0–1
  rows per index: at 10,000, step 200, 2,952 of 2,973 rows agree everywhere, and the rest are v3 inputs 8 / 9 / 94..100
  (entry 42's sim-state differences). The v4 block maxima are about 1e-3 at 10,000 commuters. This setup is sparse,
  though: 0.1 occupied grid cells per row, 16–20 rows with cars on a conflicting approach. So the test also asserts
  that every block occurs.
- `examples/obs_sweep.rs <data> <n> v4 <minutes>`: the CPU closed loop (the v2 driver) to each check time, the
  vehicle store imported into the GPU, one step on both, the v4 block compared.

  | run | rows | grid | junction | traffic | exercised |
  |---|---|---|---|---|---|
  | 10,000, 10 min | 1,103 | 0 rows over 1e-3 | 0 | 10 rows* | 0.8 cells / row, 28 rows with a conflicting car |
  | 10,000, 20 min | 1,191 | 0 | 0 | 1 row* | 1.3 cells / row, 49 rows |
  | 30,000, 10 min | 2,584 | 1 row (1.3e-3) | 1 row (1.0e-3) | 0 of 284 compared (max 1.2e-7) | 3.1 cells / row, 460 rows with a conflicting car, 298 with one in the box |

  \* A car that spawned in the step 150–500 m ahead, on one backend only: the spawn queue is not imported. From the
  30,000 run on, the sweep skips the traffic block within 550 m of a fresh spawn. That leaves 284 rows at 30,000, all
  exact.
- First result of the sweep: the grid had a column boundary on my centre line (see "The grid").
