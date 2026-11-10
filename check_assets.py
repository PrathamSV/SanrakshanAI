"""Verify the Earth Engine assets used by SanrakshanAI.

Run with ``python check_assets.py`` before enabling the optional screening
features.  This intentionally makes real server calls rather than only
constructing lazy Earth Engine objects.
"""

from __future__ import annotations

import os
import sys
import ee
from dotenv import load_dotenv


load_dotenv()
PROJECT = os.getenv("EARTH_ENGINE_PROJECT")
if not PROJECT:
    raise ValueError("EARTH_ENGINE_PROJECT is not set. Add it to your .env file.")


def check(name: str, func) -> bool:
    """Print a clear result for one real Earth Engine request."""
    try:
        value = func()
        print(f"PASS {name}: {value}")
        return True
    except Exception as exc:  # The command is a diagnostic, so continue.
        print(f"FAIL {name}: {exc}")
        return False


def main() -> int:
    ee.Initialize(project=PROJECT)
    print(f"Python executable: {sys.executable}")
    print(f"Connected to Earth Engine project: {PROJECT}")

    checks = [
        check("Sentinel-2 SR Harmonized", lambda: ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").limit(1).size().getInfo()),
        check("Hansen Global Forest Change 2025 v1.13", lambda: ee.Image("UMD/hansen/global_forest_change_2025_v1_13").bandNames().getInfo()),
        check("ESA WorldCover v200 (2021)", lambda: ee.ImageCollection("ESA/WorldCover/v200").first().bandNames().getInfo()),
        check("WDPA polygons", lambda: ee.FeatureCollection("WCMC/WDPA/current/polygons").limit(1).size().getInfo()),
        check("Global Surface Water max_extent", lambda: ee.Image("JRC/GSW1_4/GlobalSurfaceWater").bandNames().getInfo()),
        check("FIRMS", lambda: ee.ImageCollection("FIRMS").limit(1).size().getInfo()),
        check("Cloud Score+", lambda: ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").first().bandNames().getInfo()),
        check("Cloud Score+ linkCollection", lambda: ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").limit(1).linkCollection(ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"), ["cs_cdf"]).first().select("cs_cdf").bandNames().getInfo()),
        check("Sentinel-3 OLCI", lambda: ee.ImageCollection("COPERNICUS/S3/OLCI").first().bandNames().getInfo()),
        check("Sentinel-1 GRD", lambda: ee.ImageCollection("COPERNICUS/S1_GRD").first().bandNames().getInfo()),
        check("India boundary", lambda: ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filter(ee.Filter.eq("country_na", "India")).size().getInfo()),
    ]

    s5p = {
        "NO2": "COPERNICUS/S5P/OFFL/L3_NO2", "CH4": "COPERNICUS/S5P/OFFL/L3_CH4",
        "CO": "COPERNICUS/S5P/OFFL/L3_CO", "HCHO": "COPERNICUS/S5P/OFFL/L3_HCHO",
        "SO2": "COPERNICUS/S5P/OFFL/L3_SO2",
    }
    for label, asset in s5p.items():
        def inspect(asset=asset, label=label):
            collection = ee.ImageCollection(asset)
            first, latest = collection.sort("system:time_start").first(), collection.sort("system:time_start", False).first()
            details = {"bands": first.bandNames().getInfo(), "first": first.date().format("YYYY-MM-dd").getInfo(), "last": latest.date().format("YYYY-MM-dd").getInfo(), "SPATIAL_RESOLUTION": first.get("SPATIAL_RESOLUTION").getInfo()}
            print(f"{label} metadata: {details}")
            return details["bands"]
        checks.append(check(f"Sentinel-5P {label}", inspect))

    def cloud_link_check():
        lake = ee.Geometry.Point([74.044, 19.079]).buffer(3000)
        linked = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(lake).filterDate("2026-01-01", "2026-02-01").linkCollection(ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"), ["cs_cdf"])
        return linked.first().bandNames().getInfo()
    checks.append(check("Cloud Score+ linkCollection", cloud_link_check))

    def olci_metadata():
        image = ee.ImageCollection("COPERNICUS/S3/OLCI").first().getInfo()
        factors = {band["id"]: band.get("scale") for band in image.get("bands", []) if band.get("id") in {"Oa04_radiance", "Oa06_radiance", "Oa08_radiance", "Oa10_radiance", "Oa11_radiance", "Oa12_radiance", "quality_flags"}}
        print("OLCI scale factors from metadata:", factors)
        if any(factors.get(name) is None for name in ("Oa10_radiance", "Oa11_radiance", "Oa12_radiance")):
            print("UNAVAILABLE OLCI MCI: Earth Engine metadata did not expose required per-band scales; MCI remains safely skipped.")
        return factors
    checks.append(check("OLCI quality flags and scales", olci_metadata))

    # Schema inspection deliberately keeps WDPA geometry server-side.
    try:
        wdpa = ee.FeatureCollection("WCMC/WDPA/current/polygons")
        print("WDPA first property names:", wdpa.first().propertyNames().getInfo())
        sample = wdpa.filter(ee.Filter.eq("ISO3", "IND")).limit(500)
        print("WDPA Indian STATUS sample:", sample.aggregate_array("STATUS").distinct().getInfo())
        print("WDPA REALM sample:", wdpa.limit(500).aggregate_array("REALM").distinct().getInfo())
    except Exception as exc:
        print(f"FAIL WDPA schema inspection: {exc}")
        checks.append(False)

    try:
        latest = ee.ImageCollection("FIRMS").sort("system:time_start", False).first()
        print("FIRMS newest image date:", latest.date().format("YYYY-MM-dd").getInfo())
    except Exception as exc:
        print(f"FAIL FIRMS latest-date inspection: {exc}")
        checks.append(False)

    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
