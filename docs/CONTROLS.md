# Traffic controls

`data/controls.*` holds 39,631 controls: 13,578 signals (3,583 of them mid-block pedestrian signals), 23,218 stops,
2,313 give-ways and 522 ramp meters. They come from OSM, merged with authoritative city data by `npm run build:controls`
(`tools/controls/README.md`). Each record carries:
* `source`: `osm`, `osm+<dataset>` or `<dataset>`.
* `verified`: `true` (matched to an authoritative record), `false` (in the dataset's area but not in it; kept, because
  inventories omit Caltrans signals) or `null` (no authoritative data there).
* `timing: "synthetic"` on every signal and ramp meter.

Only openly licensed data is merged: DataSF (PDDL) and San Jose (CC BY). Five cities publish data with no licence, so
those datasets are only used to measure known gaps.

| city | dataset (role) | signals: confirmed / added / unplaced / OSM-only | stop signs |
|---|---|---|---|
| San Francisco | SFMTA signals + stop signs (merge) | 1,229 / 32 / 50 / 85 | 2,026 OSM stop controls confirmed, 1,823 added, 2,696 approaches added, 135 OSM-only removed |
| San Jose | City Owned Traffic Signals (merge) | 757 / 51 / 163 / 145 | none published |
| Oakland | TrafficSignals (verify only) | 621 / known missing 74 / 35 / 53 | none published |
| South San Francisco | Traffic_Signals_View (verify only) | 109 / known missing 12 / 14 / 27 | none published |
| Emeryville | Traffic_Signals_View (verify only) | 30 / known missing 3 / 3 / 17 | none published |
| Mountain View | Signal poles (verify only) | 116 / known missing 4 / 9 / 54 | none published |
| Cupertino | Signal heads + signs (verify only) | 68 / 0 / 6 / 7 | 171 sign records confirmed, 415 known missing |

What the columns mean:
* *unplaced*: the record has no graph junction within 30 m. Most of San Jose's are east of the map edge (−121.80°).
* *OSM-only*: an OSM signal with no record within 50 m. These are kept and flagged.
* Validation: 23 of 24 sampled intersections match. The one miss is an Oakland signal on the known-missing list
  (`tools/controls/report/validation.txt`).

No authoritative source was found for Palo Alto, Sunnyvale, Santa Clara, Redwood City, San Mateo, Menlo Park,
Burlingame, San Bruno, Millbrae, Daly City, Belmont, San Carlos, Foster City, Los Altos, Milpitas, Fremont, Newark,
Union City, Hayward, San Leandro, Alameda or Berkeley. Caltrans has no state-highway signal or ramp-meter layer. In all
of these places the controls are OSM only.

Signals are assigned per approach edge (all lanes of that edge). The fixed-time plans use two axes, protected lefts
on big arterials, ITE yellow, a 1.5 s all-red and a green wave; ramp meters run 06:00–10:00.

`src/look/signals.js` is an optional three.js helper that draws heads, poles, mast arms and STOP/YIELD plates at
every stop line, driven by the sim's signal states. The env never imports it, and its **shape is generic**: the same
pole/arm/head everywhere, not surveyed. It needs `three` (`npm i three` or an import map; see `tools/controls/README.md`).
