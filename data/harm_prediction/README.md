# India historical-event seed catalogue

`india_historical_event_candidates.csv` is a reproducible, India-only intake set for the harm-prediction feature. It contains 50 candidate records: ten for each existing monitoring workflow.

Each row has a point, analysis radius, baseline window, event window, and outcome window. The values are deliberately not labelled as observed harm yet. A future replay job must calculate the target metric from the cited satellite or public-monitoring source and record its quality checks before the row can enter an analogue search or model-training set.

## What the targets mean

| Workflow | Target metric | Unit |
| --- | --- | --- |
| Deforestation | Post-event tree-cover loss in the AOI | hectares |
| Mine | Change in open-cast mine footprint | hectares |
| Forest fire | Burned area in the AOI | hectares |
| Air quality | Days with a satellite-column anomaly above the local reference | days |
| Water quality | Months with an unusually high chlorophyll-sensitive optical signal | months |

The targets are physical screening outcomes, not claims about legal liability, human illness, pollutant concentration, or cause. `record_status` is intentionally `needs_satellite_replay` for every row. Do not train a prediction model from this file until the replay fills an outcome value, data-coverage fields, and verification status.

## Source families

- Forest loss: Hansen Global Forest Change as used by the app, plus Sentinel-2 replay.
- Mine: Sentinel-2 replay at named, open-cast mining study areas.
- Fire: Forest Survey of India large-fire records and NASA FIRMS replay.
- Air: CPCB reference material and Sentinel-5P NO2 replay. Satellite columns are not ground-level AQI or PM2.5.
- Water: NRSC water-body monitoring concepts and Sentinel-2 NDCI replay. NDCI is not a laboratory concentration.

The seed rows are research candidates with approximate AOI centres. A reviewer must verify the polygon, event timing, and data coverage before use.
