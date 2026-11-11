# Coal mines and offsite forest loss: Earth Engine pipeline

`pipeline.py` carries out the study design, from Tang & Werner polygons to attributable-loss tables. It uses the Earth Engine Python API, the same `.env` file (`EARTH_ENGINE_PROJECT`) and the same `ee.Initialize` as the app. Heavy work runs as Earth Engine batch tasks that write table assets to `projects/<project>/assets/coal_offsite/`. The local stages read those assets back and write CSVs to `research/coal_offsite/outputs/`.

## Run order

```bash
python research/coal_offsite/pipeline.py check              # every dataset + district spelling resolves
python research/coal_offsite/pipeline.py mines --wait       # merged mine envelopes + bare-ground series
python research/coal_offsite/pipeline.py select             # mine rules -> outputs/mines_selected.csv
#   review mines_selected.csv / .geojson; put non-coal or bad mines in mine_overrides.csv; re-run select
python research/coal_offsite/pipeline.py s2mines --wait     # 2023-24 Sentinel-2 mine patches (for A1)
python research/coal_offsite/pipeline.py candidates --wait  # 48 + 48 candidates per mine + all checklist variables
python research/coal_offsite/pipeline.py match              # checklist, ranking, controls, weights, balance
python research/coal_offsite/pipeline.py extract --wait     # loss per unit x zone x year
python research/coal_offsite/pipeline.py collect            # -> outputs/forest_loss_by_zone.csv
python research/coal_offsite/pipeline.py validation         # sample -> Google Drive/coal_offsite (CSV + KML)
python research/coal_offsite/pipeline.py summarize          # answers to the four questions
```

To try the pipeline on one mine first, use `--limit 1`, or `--only M22345_82678` (mine ids come from `select`). Existing assets are skipped unless you pass `--overwrite`. `status` lists recent tasks.

`mine_overrides.csv` (optional):

```
mine_id,action,note
M22345_82678,exclude,limestone quarry not coal
M23100_84950,keep,verified Gevra OCP
```

## What each stage produces

| Stage | Output |
|---|---|
| mines | asset `mine_candidates`: one feature per merged mine ≥1 km², with district, area, annual bare ground 2014–2025, coal-darkness, direct Hansen loss |
| select | `mines_candidates.csv` (all clusters, pass/fail reasons), `mines_selected.csv`, `mines_selected.geojson` |
| s2mines | asset `s2_mine_patches`: Sentinel-2 mine-like patches ≥10 ha (Nov 2023–Apr 2024), using the app's mine-detection rule |
| candidates | asset `cov_<mine>`: the mine plus 96 candidates, with raw sums for A1, A3, A5, B1–B4, B8, B9 and C1 |
| match | `a1_variants.csv`, `selection_log.csv` (generated / failures per criterion / passing / fallback used), `candidates_screened.csv`, `controls_selected.csv` (Mahalanobis, weights, sector), `balance_table.csv` (per mine + pooled SMDs), `mine_covariates.csv` |
| extract | asset `loss_<mine>`: for the mine and each control, zones D, R1–R4 × Hansen loss 2001–2025, NDVI-drop loss 2016–2025, confirmed loss, forest 2000/2015, excluded mining area |
| collect | `forest_loss_by_zone.csv` (one row per unit × zone, with control weights and the mine's expansion year) |
| validation | Drive: `validation_sample_csv.csv` (lon/lat columns; import into Google Earth Pro). Stratified by role × zone × {Hansen loss, NDVI-only loss, stable forest}, with blank columns for `driver_label` etc. |
| summarize | `distance_profile.csv` (strength and reach), `attributable_by_mine_zone.csv`, `offsite_vs_direct.csv` (offsite loss relative to direct forest loss, to envelope area, and to new footprint), `event_time_by_mine.csv`, `event_time_pooled.csv` |

The metric codes are `hl` for Hansen, `nd` for the NDVI-drop algorithm (the rule from `algorithms/deforestation.py`: NDVI falls more than 0.15 inside 2015 forest) and `cf` for an NDVI drop confirmed by Hansen loss within ±1 year.

Suggested labels for `driver_label` in the validation sample: mine expansion / overburden dump, road, settlement / built-up, agriculture, plantation, reservoir / water, fire / degradation, no real loss (commission), other.

## Decisions the design note left open: please confirm before `candidates`

Every value below is a constant in the CONFIG block at the top of `pipeline.py`.

1. **Merging.** The note says "another mine in 2 km^2". I implemented this as polygons less than **2 km apart** belonging to one mine. In Korba, that likely joins Gevra, Dipka and Kusmunda into one envelope.
2. **Envelope.** The envelope is the **convex hull** of the merged Tang & Werner polygons (`ENVELOPE = "union"` is the alternative).
3. **Operational change.** This is measured as new mine footprint: Landsat pixels inside the envelope + 1 km that were not bare in 2014–15 and are bare (NDVI < 0.2, not water, post-monsoon composite) in two consecutive years. Requiring two years filters out fallow fields that flicker. A mine passes if it gained at least **20 ha** of confirmed new footprint over 2016–2024.
4. **Coal.** Tang & Werner has no commodity field, so the pipeline cannot tell coal from other mines. `dark_frac` (the share of very dark pixels) is reported as a review aid. Non-coal mines must be removed by hand through `mine_overrides.csv`.
5. **Annulus.** The 30–50 km distance is measured from the mine envelope edge to the candidate's pseudo-envelope edge. At the minimum, the control's 10 km ring therefore ends 20 km from the mine, as the note intends.
6. **A1, now chosen by rule.** As written ("no mine or quarry within 20 km of the control's rings"), A1 removed 93 % of candidates: the typical candidate zone holds about 14 mapped mining features, so only 3 of 40 mines had 3 or more controls. The rule is now pre-specified as follows. `candidates` records the mapped mining area (Tang & Werner, Maus and 2023–24 Sentinel-2 patches, ignoring the focal mine) within 30, 20 and 10 km of each pseudo-envelope edge. `match` then tries these variants in order, strictest first: 30 km / none, 30 km / ≤50 ha, 20 km / none, 20 km / ≤50 ha, 10 km (the rings only) / none, 10 km / ≤50 ha. It keeps the first variant that leaves **at least 15 mines with 3 or more controls**. This is decided before any loss is extracted, and `a1_variants.csv` records what each variant would have given. Mines that still have fewer than 3 controls are dropped from extraction.
7. **B4 highways.** Earth Engine has no national/state highway layer. GRIP4 road types 1–2 (highway + primary) stand in for it. If you have an NH/SH shapefile, upload it and change `GRIP`, `GRIP_TYPE_FIELD` and `HIGHWAY_TYPES`.
8. **B4 settlements.** A 2015 settlement is a GHSL SMOD cell ≥ 21 (suburban or denser, i.e. towns). Villages (SMOD 13) lie within 1–2 km of almost everywhere, which would make the variable useless.
9. **B4 measure.** Both distances are the mean distance over the 0–5 km zone.
10. **B8.** Protected-area categories: none < 1 %, partial 1–50 %, mostly ≥ 50 %. These use WDPA Designated/Inscribed areas with `STATUS_YR` ≤ 2015 (year 0, unknown, is counted).
11. **B9.** District boundaries come from FAO GAUL 2015 level 2, a stand-in for the 2011 boundaries. For exact 2011 boundaries, upload Census-2011 districts and set `COAL_DISTRICTS_ASSET`, `COAL_DISTRICT_FIELD` and `COAL_STATE_FIELD` in `.env`.
12. **B5–B7.** These are missing from the checklist table. Mahalanobis distance and balance use the five numeric variables B1, B2, B3, B4-highway and B4-settlement. Variables are standardised on the mine's candidate pool, and the distance uses the pool's correlation matrix.
13. **Sectors** are 8 × 45° slices around the mine centroid.
14. **Widening.** If fewer than 3 controls pass, 48 new points are drawn in the 30–60 km annulus and pooled with the first 48. If fewer than 3 still pass, B4 is relaxed to ±75 %. Both steps are logged. A mine that still has fewer than 3 is marked `insufficient_controls`.
15. **Rings exclude all mapped mining land** (Tang & Werner polygons and every mine envelope), so offsite loss never includes another mine's footprint. The focal mine's own expansion beyond its (circa-2019) Tang & Werner envelope will still land in R1. The validation sample's "mine expansion" label measures how much.
16. **NDVI algorithm.** The algorithm runs on Landsat 8/9, because Sentinel-2 has no 2015 baseline over India. It uses a post-monsoon, leaf-on composite (1 Oct–1 Mar). `NDVI_SENSOR = "sentinel2"` switches to Sentinel-2 for 2017 onwards.
17. **Expansion year.** This is the year (2016–2024) in which the most new persistent footprint appeared, counted only if that is at least 10 ha and at least 5 % of the envelope. 2025 is left out because there is no following year to confirm it. The event-time tables run from 2012 to 2025 relative to that year.
18. **Hansen.** Hansen v1.13 is used, with loss through 2025. Forest is defined as **tree cover ≥ 10 %** in 2000. At ≥ 30 %, the median 0–5 km zone around a mine held only 0.6 % forest, so the loss figures would have been near zero.
19. **Districts.** Dhanbad (Jharia) is not in the district list. That matches the note, but it is worth confirming it was left out on purpose.

## Caveats for the analysis

- Mines in the same coalfield have overlapping rings, so they are not independent. Cluster standard errors by coalfield or district.
- Rates are expressed as a percentage of the forest present at the start of the period. This lets a hull envelope be compared with a circular pseudo-envelope even though their ring areas differ.
- `summarize` is descriptive: weighted control means and bootstrap intervals across mines. The formal models are still yours to choose.
