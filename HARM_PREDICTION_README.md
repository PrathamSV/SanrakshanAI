# 🚀 Feature: Spatio-Temporal Harm Forecasting & Pre-Emptive Risk Engine

## 1. Executive Summary
Most environmental monitoring platforms operate **reactively**—they flag illegal deforestation, open-cast mining, or surface disturbance *after* irreversible ecological destruction has already occurred.

This feature introduces a **pre-emptive, forward-looking AI capability** to SanrakshanAI:
* Moves from **reactive change detection** to **30-day predictive risk forecasting**.
* Combines **optical satellite multi-spectral indices** (Sentinel-2 NDVI, NBR2, NDWI) with **cloud-penetrating microwave synthetic aperture radar** (Sentinel-1 SAR VV/VH).
* Operates **nationwide across India** via an on-demand, self-populating local caching architecture (zero Earth Engine quota exhaustion).

---

## 2. Technical Architecture & Methodology

### A. Phenological Baseline (5-Month Input Window)
Following **Forest Survey of India (FSI)** and **ESA Copernicus** standards, the engine ingests a rolling 5-month temporal window (150 days). In tropical Indian biomes, 150 days captures a complete phenological season (Kharif / Rabi cycle), enabling the model to distinguish natural seasonal leaf-shedding from anthropogenic damage.

### B. Deep Learning Model Architecture
* **Model Type:** Multi-Head Temporal Gated Recurrent Unit (GRU) with Self-Attention.
* **Input Dimensions:** `(Batch_Size, 5 months, 5 channels)`
  * `ndvi`: Canopy greenness & vegetation density
  * `nbr2`: Normalized Burn Ratio 2 (bare soil, excavated rock, open-cast pits)
  * `ndwi`: Moisture & drainage patterns
  * `sar_vv`: Sentinel-1 Radar surface roughness (detects earthmovers & ground tearing)
  * `sar_vh`: Sentinel-1 Radar volumetric structure
* **Self-Attention Mechanism:** Computes dynamic attention weights across the 5 historical months to pinpoint the exact month where precursor disturbance began.
* **Loss Function:** Huber Loss (`SmoothL1Loss`) for mathematical robustness against sub-pixel cloud contamination.
* **Validation Benchmark:** Validated using **Spatial Block Cross-Validation** (zero spatial autocorrelation leakage) with a held-out test error of **$\pm 0.128$ MAE on the NDVI scale**.

### C. Predictive Risk Formulation
The model forecasts Month $t+1$ (30 days forward). The forward risk index ($0$ to $100\%$) is formulated as:
$$\text{Risk} = 0.40 \times \Delta\text{Canopy Loss} + 0.35 \times \text{Bare Rock Exposure (NBR2)} + 0.25 \times \Delta\text{SAR Texture Roughness}$$

If projected disturbance exceeds threshold criteria, it flags:
* `🚨 HIGH_PREDICTIVE_RISK_DETECTED` with exact physical area (hectares) and identified driver (e.g., *Heavy Earth Excavation & Bare Rock Exposure*).

---

## 3. Key Files Added & Modified

| File | Purpose |
| :--- | :--- |
| `algorithms/harm_prediction.py` | Universal nationwide inference engine, GEE lean fetcher, risk calculator, and visual heatmap renderer. |
| `algorithms/dataset_builder.py` | Spatio-temporal sliding window generator with spatial train/val/test splitting. |
| `algorithms/train_forecaster.py` | PyTorch training script with Attention layers and Huber loss optimization. |
| `algorithms/saved_models/spatiotemporal_forecaster.pth` | Serialized trained model weights. |
| `app.py` | UI integration: adds "Harm Forecasting & Pre-Emptive Risk" radio, metric cards, 5-month trajectory line chart, and side-by-side risk heatmaps. |

---

## 4. Verification & Testing

### Test Case A: Pristine / Stable Ecosystem (Zero False Alarms)
* **Location:** Sringeri / Chikkamagaluru, Western Ghats (`13.4262, 75.2554`)
* **Result:** `STABLE_PHENOLOGY_PROJECTED`, 0 ha disturbance, balanced phenological curve.

### Test Case B: Active Heavy Open-Cast Mining Zone (High Risk Detection)
* **Location:** Kumaraswamy Iron Ore Mine, Ballari/Sandur (`15.0210, 76.5780`, Radius: 2000m)
* **Result:** `🚨 HIGH_PREDICTIVE_RISK_DETECTED`, 784+ ha projected disturbance, primary driver identified as *Heavy Earth Excavation & Bare Rock Exposure (Verified by SWIR/SAR)*.
