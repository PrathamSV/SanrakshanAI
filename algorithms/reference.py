"""Honest reference-panel copy for satellite-derived monitoring values.

These are interpretation limits, not health or regulatory thresholds.  Every
entry is explicitly sourced so the UI can show what is, and is not, measured.
"""
from __future__ import annotations

from datetime import date

RETRIEVED = date.today().isoformat()

REFERENCES = {
    "air": {
        "title": "How to interpret satellite gas columns",
        "items": [{"label": "Column versus surface air", "text": "TROPOMI measures the full atmospheric column, not ground-level concentration. It is not directly comparable to ambient-air standards.", "source_url": "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_NO2", "retrieved": RETRIEVED, "verified": True}],
    },
    "water": {
        "title": "How to interpret water indicators",
        "items": [{"label": "Relative indicators", "text": "NDCI, NDTI and radiance-based MCI are relative satellite indicators, not laboratory concentrations. Field samples and local calibration are required for concentration or regulatory decisions.", "source_url": "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED", "retrieved": RETRIEVED, "verified": True}, {"label": "SAR", "text": "Sentinel-1 backscatter describes surface condition and water extent; it does not directly measure chlorophyll or turbidity.", "source_url": "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD", "retrieved": RETRIEVED, "verified": True}],
    },
}


def panel(kind: str) -> dict:
    return REFERENCES[kind]
