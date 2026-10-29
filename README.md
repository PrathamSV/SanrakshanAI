# SanrakshanAI

## Usage

### 1. Install requirements
```powershell
python -m pip install -r requirements.txt
```

### 2. Setup GEE
Create Google Cloud project using rvce email, enable Earth Engine, and authenticate. Check [this guide](https://developers.google.com/earth-engine/guides/python_install).

In the console for the project, apply for edu quota

Then run:
```powershell
earthengine authenticate
```
& login to the same rvce email

### 3. Setup .env
Create `.env` and copy `.env.example` into it and replace the placeholder project ID with yours.

### 4. Run the application
```powershell
streamlit run app.py
```

## Community Violation Reports

uses `http://localhost:5000/api` by default.
Copy .env.example into .env inside `crowdsourced_violations/`

Replace `MONGO_URI` with a reachable MongoDB connection string.
Configure a long random `JWT_SECRET` and `CLIENT_ORIGIN` for any allowed browser origins.

Install and start the API:
```powershell
    npm install
    npm run dev
```

In the root `.env`, set `VIOLATIONS_API_URL` to the API URL
and set `VIOLATIONS_COOKIE_PASSWORD` to a separate, long random secret


## Project structure

```text
SanrakshanAI/
├── app.py
├── auth.py
├── check.py
├── check_assets.py
├── crowdsourced_client.py
├── geocode.py
├── map_ui.py
├── persistent_auth.py
├── report.py
├── requirements.txt
├── algorithms/
│   ├── air_quality.py
│   ├── common.py
│   ├── deforestation.py
│   ├── fast_detection.py
│   ├── fire_detection.py
│   ├── legality.py
│   ├── mine_detection.py
│   ├── reference.py
│   ├── stats_utils.py
│   └── water_quality.py
├── crowdsourced_violations/
│   ├── src/
│   ├── package.json
│   └── package-lock.json
├── data/
│   └── harm_prediction/
├── tests/
│   ├── test_offline.py
│   ├── test_offline_airwater.py
│   └── test_offline_map.py
├── .env.example
├── .streamlit/
├── LICENSE
└── README.md
```

## Problem Statement

Supports SDG 6 - Clean Water, SDG - 11 Sustainable Communities, SDG 13 - Climate Action.

Sustainable and eco-friendly production, and environment protection are crucial for Social Good.

There is a lack of resources for continuous, historical monitoring of sites for environmental harms,

and for automatic legality checks of construction and mining. We aim to create an all-encompassing
system  that utilizes imaging (SAR, Radar, Optical), Index calculations, rule-based detection,
and AI (Random Forest Classifiers, ANNs, U-Net CNN etc.) to solve these issues.



## Pipeline:

satellite data (sentinel-1,2 etc.) (wavelength bands, height maps, other map overlays) -> different wavelength bands to estimate deforestation \& mining regions over time (glacier ice, industry with pm \& gases) / AI detection + checking false positives etc. -> rule-base legality (proximity to water bodies, protected zones, forests, crops) -> display in web UI, interactive map -> generate report with area of mine, loc, municipality etc. -> crowdsource data to add onto map for illegality/abnormality flagging.



## Factors to monitor:

- Air quality (NO2, SO2, CO, CH4, CH2O) \[Sentinel-5P]
- Water quality (NDCI, Maximum Chlorophyll Index, OC3, SAR backscatter, turbidity) \[Sentinel-2 \& 3]
- Mining (Depth map, U-Net CNN) \[Sentinel-2]
- Green Cover (NDVI)
- Forest Fire (NBR, Thermal data) \[Landsat, Sentinel-2]
- Soil Degradation / Crops (NDVI, Bare soil index, Normalized Difference Moisture Index)
- Waste Dumps, Mangrove/ Coral Reef (CNNs)


## Strategies for better accuracy:
- Cloud masking
- Mosaicking
- Time-series outlier
- Combine Radar/SAR with optical for de-hazing
- geographic masking
- CCDC, Harmonic regression prediction - model seasonal + trend signal


## Elevator Pitch:
All in one platform for continuous environment monitoring, event \& violation detection, and reporting.

## Novelty:
1. continuous and historical monitoring
2. rule-based legality checks
3. accessible for all, NGOs, enforcing agencies, good Samaritans etc.
4. combined approach for broad event and violation detection

## Interactive map

The map supports click-to-select, radius display, submitted place search, drawn
lease boundaries, measurement, and result overlays. Place search uses public
OpenStreetMap Nominatim only after an explicit submit, is rate-limited, and the
app remains usable with direct coordinates when it is unavailable. OSM/CartoDB
attribution remains visible. Esri World Imagery is included for demonstration;
commercial deployments must review the current [Esri Master Agreement and
product-specific terms](https://www.esri.com/en-us/legal/terms/master-agreement)
before use. The checked legal page links the current agreements and describes
the product-specific terms as supplements that define scope and limitations for
online services; this repository does not grant a commercial imagery licence.

Map tiles are not prefetched or stored for offline use. Result overlays use
short-lived Google Earth Engine tile URLs and may need a fresh analysis if they
expire. Configure an optional `GEOCODER_USER_AGENT` in `.env` from
`.env.example`; do not put personal contact details in source control. Public
Nominatim search has a process-wide one-request-per-second limit and a 24-hour
query cache, and is intentionally not autocomplete.
