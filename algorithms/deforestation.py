"""Deforestation detection: Sentinel-2 NDVI change + Hansen validation."""

from __future__ import annotations

import ee

from .common import (CLOUD_SCORE_PLUS, CLOUD_SCORE_THRESHOLD, fetch_png, make_aoi,
                     mask_sentinel2_clouds, new_report_meta, thumb_url, make_overlay)
from .legality import run_legality_check

S2 = "COPERNICUS/S2_SR_HARMONIZED"
HANSEN = "UMD/hansen/global_forest_change_2025_v1_13"
SCALE = 20
CLOUD_MAX = 20
NDVI_THRESHOLD = -0.15
BASELINE = ("2018-01-01", "2019-12-31")
MONITOR = ("2023-01-01", "2024-12-31")


def _add_ndvi(img: ee.Image) -> ee.Image:
    return img.addBands(img.normalizedDifference(["B8", "B4"]).rename("NDVI"))


def _composite(aoi: ee.Geometry, start: str, end: str) -> ee.Image:
    col = (
        ee.ImageCollection(S2)
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_MAX))
    )
    if col.size().getInfo() == 0:
        raise ValueError(f"No Sentinel-2 imagery found for {start} to {end} in this area.")
    # Keep the composite un-clipped here: the swipe viewer requests the AOI's
    # bounding box, avoiding transparent corners around the circular AOI.
    return mask_sentinel2_clouds(col).map(lambda img: img.divide(10000)).map(_add_ndvi).median()


def _detect(aoi: ee.Geometry) -> dict:
    baseline = _composite(aoi, *BASELINE)
    monitor = _composite(aoi, *MONITOR)

    ndvi_diff = monitor.select("NDVI").subtract(baseline.select("NDVI"))
    ndvi_loss = ndvi_diff.lt(NDVI_THRESHOLD).unmask(0).clip(aoi).rename("ndvi")

    hansen = ee.Image(HANSEN).clip(aoi)
    loss_year = hansen.select("lossyear")
    forest_2000 = hansen.select("treecover2000").gt(30)
    hansen_loss = loss_year.gte(18).And(loss_year.lte(23)).And(forest_2000).unmask(0).rename("hansen")
    confirmed = ndvi_loss.And(hansen_loss).unmask(0).rename("confirmed")

    areas = (
        ee.Image.cat([ndvi_loss, hansen_loss, confirmed])
        .multiply(ee.Image.pixelArea())
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=aoi,
            scale=SCALE,
            maxPixels=1e9,
            tileScale=4,
        )
        .getInfo()
    )
    ha = lambda k: float(areas.get(k) or 0) / 10000

    rgb = {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.3, "gamma": 1.4}
    baseline_rgb = baseline.visualize(**rgb)
    monitor_rgb = monitor.visualize(**rgb)
    original = monitor_rgb.clip(aoi)
    detection = (
        original
        .blend(ndvi_loss.selfMask().visualize(palette=["orange"], opacity=0.7))
        .blend(hansen_loss.selfMask().visualize(palette=["red"], opacity=0.7))
        .blend(confirmed.selfMask().visualize(palette=["darkred"], opacity=0.9))
    )

    return {
        "confirmed": confirmed, "ndvi_loss": ndvi_loss, "hansen_loss": hansen_loss,
        "baseline_rgb": baseline_rgb, "monitor_rgb": monitor_rgb, "original": original, "detection": detection,
        "stats": {
            "ndvi_loss_area_ha": ha("ndvi"), "hansen_loss_area_ha": ha("hansen"),
            "confirmed_loss_area_ha": ha("confirmed")},
    }


def run_deforestation(latitude: float, longitude: float, radius: int, legality_options: dict | None = None) -> dict:
    aoi = make_aoi(latitude, longitude, radius)
    detected = _detect(aoi)
    original_url, detection_url = thumb_url(detected["original"], aoi), thumb_url(detected["detection"], aoi)
    before_url, after_url = thumb_url(detected["baseline_rgb"], aoi), thumb_url(detected["monitor_rgb"], aoi)
    options = legality_options or {}
    kwargs = {k: options[k] for k in ("water_buffer_m", "lease_geojson", "scale") if k in options}
    legality = run_legality_check(aoi, detected["confirmed"], "deforestation", **kwargs) if options.get("enabled", True) else {"status": "skipped", "error": None, "checks": [], "protected_areas": [], "reasons": [], "verdict": None, "lease": {"provided": False, "outside_ha": None, "warning": None}, "water_buffer_m": options.get("water_buffer_m", 100), "datasets": []}
    return {
        "analysis_type": "Deforestation Detection",
        "inputs": {"latitude": latitude, "longitude": longitude, "radius_meters": radius},
        "stats": detected["stats"],
        "images": {
            "original_url": original_url, "detection_url": detection_url,
            "original_png": fetch_png(original_url), "detection_png": fetch_png(detection_url),
        },
        "temporal_comparison": {
            "before_png": fetch_png(before_url),
            "after_png": fetch_png(after_url),
            "before_label": "Baseline composite (2018-2019)",
            "after_label": "Monitoring composite (2023-2024)",
            "note": "Swipe between cloud-screened Sentinel-2 median composites. Different seasons, residual clouds, and farming cycles can resemble land change.",
        },
        "meta": {**new_report_meta(), "datasets": [{"name": "Sentinel-2 SR Harmonized", "id": S2, "version_or_period": f"baseline {BASELINE}, monitor {MONITOR}", "role": "NDVI composites"}, {"name": "Cloud Score+", "id": CLOUD_SCORE_PLUS, "version_or_period": f"cs_cdf >= {CLOUD_SCORE_THRESHOLD}", "role": "cloud and shadow masking"}, {"name": "Hansen Global Forest Change", "id": HANSEN, "version_or_period": "2025 v1.13", "role": "loss confirmation"}]},
        "legality": legality,
        "overlays": [item for item in [make_overlay(detected["original"], {}, "recent_rgb", "Recent composite (true colour)", native_resolution_m=20), make_overlay(detected["ndvi_loss"].selfMask(), {"palette":["#ff8c00"]}, "ndvi_loss", "NDVI loss", native_resolution_m=20, legend={"title":"Deforestation","items":[{"label":"NDVI loss","color":"#ff8c00"},{"label":"Hansen loss","color":"#ff0000"},{"label":"Confirmed loss","color":"#8b0000"}]}), make_overlay(detected["hansen_loss"].selfMask(), {"palette":["#ff0000"]}, "hansen_loss", "Hansen loss", native_resolution_m=20), make_overlay(detected["confirmed"].selfMask(), {"palette":["#8b0000"]}, "confirmed_loss", "Confirmed loss", native_resolution_m=20)] if item],
        "result_title": "Deforestation (orange: NDVI, red: Hansen, dark red: confirmed)",
    }
