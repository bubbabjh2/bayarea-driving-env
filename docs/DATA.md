# Data, coordinates, surfaces and rebuilding

## Data and coordinates

`data/roads*.bin` + `*.meta.json` (schema `data/roads.schema.md`), `controls.*`, `stations.*`, `crossings.json`,
`crosswalks.json`, `water.json`, `*.json.gz` (readable copies, `npm run unpack`), `data/dem/compact/`
(20 m ground grid), `data/src/flat/` (pre-elevation road snapshot, input of the elevation build).
Build outputs, not committed: `data/junctions.bin` (junction connectors / conflict matrix; the loader builds it
in memory if absent; `npm run build:junctions`, ~90 s) and `data/lines*.bin` (lane-marking geometry for renderers;
`npm run build:lines`).
Local frame: metres, **x = east, z = south, y = up** (NAVD88 metres, bare-earth), equirectangular about
37.55 N, 122.15 W (`src/proj.js` converts to/from lat/lon). Heading = atan2(dz, dx). Right-hand traffic,
lane 0 = rightmost.

## Road surfaces and friction

Each edge has a pavement surface code and a ground class for each side, in `data/surfaces.bin` (2 bytes per edge;
format, codes and sources in `docs/SURFACES.md`; `npm run build:surfaces`). The pavement comes from the OSM
`surface=*` tag where it is set: 50.2 % of main-tier and 34.9 % of local-tier edges. Elsewhere it defaults to
asphalt, concrete on bridges and tunnels, and steel grating on movable bridges. The ground class is what a wheel
touches past the paved width: curb / sidewalk, grass verge, gravel median, dirt or shore sand. It comes from the road
class, the `sidewalk` tags and the distance to the water polygons.

`src/sim/surface.js` holds the friction table: peak and sliding adhesion, dry and wet, and the rolling resistance per
surface, with sources. The CPU and GPU physics take the surface under the right and left wheel lines each step. They
scale the vehicle's tyre `mu` by `muPeak / muPeak(asphalt)`, scale the locked-wheel sliding friction to match, and
use the surface's rolling resistance. The codes of the last step are in `env.sim.vs.surfR` / `surfL`. Dry asphalt
is the reference, with every factor 1. Full brake from 100 km/h, sedan: asphalt / concrete 41.2 m, paving stones
45.6 m, gravel 56.7 m, steel grate 61.7 m, grass 66.4 m. The wet columns of the table are documentation only:
friction does not change with weather. Embedded rails (cable car, streetcar) are not modelled.

## Rebuilding the world

Everything committed under `data/` can be regenerated and checked against pinned hashes:

* **Elevation** (`docs/ELEVATION.md`): `npm run build:elevation` downloads the 8 pinned USGS 3DEP tiles
  (sha256-checked), builds the DEM mosaics, road heights (from `data/src/flat/`), control/station heights, the
  road-conformed 10 m ground and the compact grid; `npm run verify:elevation` hashes all outputs. Verified
  bit-identical to the original project.
* **Derived world** (`docs/WORLD-BUILD.md`): `npm run unpack && npm run build:world-derived` rebuilds crossings,
  the traffic controls (`npm run build:controls`: authoritative merge, junctions, lane markings) from the committed
  packs and snapshots; `npm run verify:world` checks every file against `tools/osm/world-manifest.json` (rebuilds are
  bit-identical; the original project's OSM-only hashes are kept as `--baseline osm-only`).
* **From OSM** (`npm run build:osm`): pinned Overpass queries with attic dates, sha256 lockfile
  (`tools/osm/osm-lock.json`). water.json and crosswalks.json rebuild bit-identically. The flat road tier
  does **not**: the original was fetched from an Overpass mirror whose database was internally inconsistent
  (no attic date reproduces it; a rebuild differs by ~±2–4 % of edges), so the committed flat snapshot
  `data/src/flat/` is the canonical input and everything downstream of it is reproducible.
* **Synthetic scenarios:** `npm run build:scenarios`.
