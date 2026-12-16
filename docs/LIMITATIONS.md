# Limitations

## Limitations for full perception

What the rendered world does not contain, and what would add it:

* Signal heads, poles, mast arms and signs have one generic shape, not surveyed → survey or per-agency design standards per intersection.
* One signal head per approach, no per-lane heads; the only arrow is the protected-left lamp column → per-lane heads and arrow sections from turn-lane data.
* Signal timing is synthetic (fixed-time plans, `timing: "synthetic"`): the visible light state and phase are plausible, not real → agency timing sheets or observed phase data.
* Traffic controls are OSM-only outside San Francisco and San Jose, with known gaps (see `docs/CONTROLS.md`) → authoritative inventories for the other cities and Caltrans.
* Buildings exist only in San Francisco (DataSF); elsewhere buildings are a roof tint in the land-cover texture → OSM or county footprints with heights (`tools/landscape/fetch_osm.mjs buildings` supports it per area).
* Trees are low-poly clay shapes (DataSF street trees, OSM tree nodes, seeded scatter) → species-specific models.
* No street furniture (street lights, hydrants, poles other than signals, fences, barriers, guard rails, sound walls) → OSM furniture/barrier tags and Caltrans asset data.
* No parked cars, pedestrians or cyclists (parking lanes and sidewalks are geometry only) → parked-vehicle placement and pedestrian/cyclist agents.
* Sign text is only STOP and YIELD; no speed-limit, street-name, freeway guide or warning signs → sign inventory (OSM `traffic_sign`, Caltrans) and a sign renderer.
* Markings are lane lines, edge/centre lines, stop bars, yield lines and crosswalks only; no arrows, text, bike lanes, gore chevrons or parking stalls → marking data (OSM `turn:lanes`, bike-lane tags) and decal geometry.
* Cars are one two-box clay mesh in four type colours, with body tint for braking/crash; no lights, turn signals or model variety → per-type meshes with lamp emitters driven by the sim state.
* Textures are procedural and tile at 8 m / 32 m; land cover is 6.45 m/px; one asphalt style per tier → photographic or scanned material sets and decals.
* LOD changes are dithered cross-fades over 350 ms; buildings dissolve at 2.4-3.2 km, trees beyond ~1.7 km; coarse levels simplify roads to strips/lines → a fixed high-detail radius or higher tile budget for camera work.
* Lighting covers 05:30-10:00 with clear/golden/overcast skies; no shadow maps (only terrain shadows on the golden preset), no night, no headlights → a full-day sun model, shadow maps and night lighting.
* Without `npm run build:elevation`, the terrain comes from the committed 20 m compact grid (RMS 0.57 m, max 45.8 m vs the 10 m ground), so the ground can sit off the roads on steep slopes → run the full elevation build.
* Geometry residuals remain: one 3.7 m lane jump (US-101, node 45147), ~0.6 km of ramp lane centres inside a mainline and ~0.8 km of overlaps with non-joined carriageways (`src/geom/README.md`), lines hidden where drawn carriageways overlap → further carriageway fixes in `src/geom`.
* No sensor models: no lens distortion, noise, motion blur, rolling shutter or auto-exposure; rendering is a clean pinhole camera → a post-process sensor pass.

## Weather

The environment does not model weather:

* Rain, wet roads, standing water / puddles and hydroplaning: friction does not change with weather; the wet columns of the surface table (`src/sim/surface.js`, `docs/SURFACES.md`) are documented, not wired → a weather state that selects the wet columns per wheel, plus water-film depth for hydroplaning.
* Snow and ice: not modelled → snow/ice friction entries and a surface-state field.
* Fog: only a fixed height-scaled distance haze; no fog that limits visibility → a visibility parameter for render and perception range.
* Low sun and glare: the sun position is drawn, but no glare, bloom or lens flare → a glare/bloom pass tied to sun angle.
* Visually there are no wet, rain or snow materials, no rain or snow particles, no reflections on wet pavement → wet/snow material variants and particle effects.
