# SanrakshanAI

## Usage
1. Install libraries
`pip install -r requirements.txt`
2. Run App
`streamlit run app.py`

### Problem Statement:

Supports SDG 6 - Clean Water, SDG - 11 Sustainable Communities, SDG 13 - Climate Action.

Sustainable and eco-friendly production, and environment protection are crucial for Social Good.

There is a lack of resources for continuous, historical monitoring of sites for environmental harms,

and for automatic legality checks of construction and mining. We aim to create an all-encompassing
system  that utilizes imaging (SAR, Radar, Optical), Index calculations, rule-based detection,
and AI (Random Forest Classifiers, ANNs, U-Net CNN etc.) to solve these issues.



### Pipeline:

satellite data (sentinel-1,2 etc.) (wavelength bands, height maps, other map overlays) -> different wavelength bands to estimate deforestation \& mining regions over time (glacier ice, industry with pm \& gases) / AI detection + checking false positives etc. -> rule-base legality (proximity to water bodies, protected zones, forests, crops) -> display in web UI, interactive map -> generate report with area of mine, loc, municipality etc. -> crowdsource data to add onto map for illegality/abnormality flagging.



### Factors to monitor:

- Air quality (NO2, SO2, CO, CH4, CH2O) \[Sentinel-5P]
- Water quality (NDCI, Maximum Chlorophyll Index, OC3, SAR backscatter, turbidity) \[Sentinel-2 \& 3]
- Mining (Depth map, U-Net CNN) \[Sentinel-2]
- Green Cover (NDVI)
- Forest Fire (NBR, Thermal data) \[Landsat, Sentinel-2]
- Soil Degradation / Crops (NDVI, Bare soil index, Normalized Difference Moisture Index)
- Waste Dumps, Mangrove/ Coral Reef (CNNs)


### Strategies for better accuracy:
- Cloud masking
- Mosaicking
- Time-series outlier
- Combine Radar/SAR with optical for de-hazing
- geographic masking
- CCDC, Harmonic regression prediction - model seasonal + trend signal


### Elevator Pitch:
All in one platform for continuous environment monitoring, event \& violation detection, and reporting.

### Novelty:
1. continuous and historical monitoring
2. rule-based legality checks
3. accessible for all, NGOs, enforcing agencies, good Samaritans etc.
4. combined approach for broad event and violation detection




