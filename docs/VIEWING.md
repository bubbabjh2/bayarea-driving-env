# Viewing the world

```
npm run build:tiles       # streamed road tiles -> data/tiles/ (~230 MB, ~30 s; builds junctions/lines first if missing)
npm run build:landscape   # terrain, land cover, buildings, trees, bridge structures -> data/landscape/ (~110 MB, ~5 min)
npm run serve             # http://127.0.0.1:8000/world.html
```

Both outputs are gitignored and rebuilt from committed data. `build:landscape` downloads OSM land cover (Overpass,
attic date pinned), DataSF building footprints and street trees on first run (`tools/landscape/raw-lock.json` holds the
sha256 of the snapshot used); it uses the 10 m ground from `npm run build:elevation` if present, else the committed 20 m
compact grid. `world.html` works without the landscape (procedural ground, `?landscape=basic`).

What renders (`src/look/README.md`, `src/stream/README.md`): roads streamed in a 7-level quadtree with LOD cross-fades;
pavement by surface (`data/surfaces.bin`: asphalt with wear and patches, concrete slabs, pavers, gravel, dirt, steel
grate, wood), elevated decks in concrete; lane lines, edge and centre lines, stop bars, yield lines and crosswalks
from the same line set the sim uses; curbs, sidewalks, verges and driveways on city streets; signal heads, ramp meters
and STOP/YIELD signs driven by the sim's controller; terrain from USGS 3DEP; OSM land cover; water with a depth
gradient; San Francisco buildings; trees; bridge piers, girders and a Golden Gate model; sky and sun for 05:30-10:00.
All textures are procedural (NOTICE). three.js r160 is vendored in `vendor/three-0.160.0/`.

Camera: drag to orbit, right-drag to pan, wheel to zoom, W/A/S/D/Q/E to fly, keys 1-9 for presets, T for a tour.
URL: `?view=Bay%20Bridge`, `?cam=lat,lon,height,distance,azimuth[,lookAtHeight]`, `?look=off|perf`,
`?sim=gpu&n=100000` (WebGPU sim cars, one constant action for every car; replace with your own via `sim.setActions`).
