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

For Streamlit deployment, add the service-account JSON fields under a `[gee_service_account]`
table in Streamlit secrets. The app uses that account when present; otherwise, it uses the
regular Earth Engine authentication configured above. Keep the private key in Streamlit secrets
and never commit it.

### 3. Configure application settings
For local development, create `.env` by copying `.env.example` and replace the placeholder project ID.
When deploying on Streamlit, add other needed settings as top-level entries in Streamlit secrets
(for example, `EARTH_ENGINE_PROJECT = "your-project-id"`). Streamlit secrets take precedence;
settings not provided there fall back to the local `.env` file.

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
