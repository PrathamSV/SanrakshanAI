"""Open-cast mine detection from Sentinel-2 spectral rules (port of mine-detection.js)."""

from __future__ import annotations

import ee

from .common import fetch_png, make_aoi, new_report_meta, thumb_url, make_overlay
from .legality import run_legality_check

S2 = "COPERNICUS/S2_SR_HARMONIZED"
SCALE = 20
CLOUD_MAX = 20
MIN_AREA_HA = 20
RECENT = ("2023-11-01", "2024-03-31")
BASELINE = ("2018-11-01", "2019-03-31")


def _mask(img: ee.Image) -> ee.Image:
    scl = img.select("SCL")
    good = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7)).Or(scl.eq(2))
    return img.updateMask(good)


def _add_bands(img: ee.Image) -> ee.Image:
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = img.normalizedDifference(["B11", "B8"]).rename("NDBI")
    ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
    bsi = img.expression(
        "((SWIR + RED) - (NIR + BLUE)) / ((SWIR + RED) + (NIR + BLUE))",
        {"SWIR": img.select("B11"), "RED": img.select("B4"),
         "NIR": img.select("B8"), "BLUE": img.select("B2")},
    ).rename("BSI")
    swir_red = img.select("B11").divide(img.select("B4")).rename("SWIR_RED")
    return img.addBands([ndvi, ndbi, ndwi, bsi, swir_red])


def _composite(aoi: ee.Geometry, start: str, end: str) -> ee.Image:
    col = (
        ee.ImageCollection(S2)
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_MAX))
    )
    if col.size().getInfo() == 0:
        raise ValueError(f"No Sentinel-2 imagery found for {start} to {end} in this area.")
    # Preserve pixels to the AOI bounding box for the temporal swipe image;
    # detection masks and map layers are clipped explicitly below.
    return col.map(_mask).map(_add_bands).median()


def _detect(aoi: ee.Geometry) -> dict:
    recent = _composite(aoi, *RECENT)
    baseline = _composite(aoi, *BASELINE)

    esa = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map").clip(aoi)
    static_ok = esa.neq(40).And(esa.neq(50)).And(esa.neq(10)).And(esa.neq(80)).And(esa.neq(30))

    strict = (
        recent.select("NDVI").lt(0.15)
        .And(recent.select("BSI").gt(0.05))
        .And(recent.select("NDBI").gt(0.08))
        .And(recent.select("NDWI").lt(0.05))
        .And(recent.select("B12").gt(1400))
        .And(recent.select("SWIR_RED").gt(1.2))
        .And(static_ok)
    )
    # Both tiers (confirmed / likely) pass the 0.5 cut in the JS, so strict is the binary mask.
    binary = strict.unmask(0).reproject(crs="EPSG:4326", scale=SCALE)

    opened = (
        binary.focalMin(radius=2, kernelType="circle", units="pixels")
        .focalMax(radius=2, kernelType="circle", units="pixels")
    )
    closed = (
        opened.focalMax(radius=3, kernelType="circle", units="pixels")
        .focalMin(radius=2, kernelType="circle", units="pixels")
    )

    # Cap the min patch size so small radii can still return results.
    aoi_ha = aoi.area(1).getInfo() / 10000
    min_ha = min(MIN_AREA_HA, aoi_ha * 0.02)
    min_pix = min_ha * 10000 / (SCALE * SCALE)
    conn = closed.selfMask().connectedPixelCount(1024, True)
    mine = closed.updateMask(conn.gte(min_pix)).unmask(0).clip(aoi)

    area = (
        mine.multiply(ee.Image.pixelArea())
        .reduceRegion(
            reducer=ee.Reducer.sum(), geometry=aoi, scale=SCALE,
            maxPixels=1e9, tileScale=4,
        )
        .values().get(0)
    )
    mine_area_ha = float(ee.Number(area).getInfo() or 0) / 10000

    edge = mine.focalMax(1).And(mine.focalMin(1).Not())
    visual = {"bands": ["B4", "B3", "B2"], "min": 200, "max": 2800, "gamma": 1.1}
    baseline_rgb = baseline.visualize(**visual)
    recent_rgb = recent.visualize(**visual)
    original = recent_rgb.clip(aoi)
    detection = (
        original
        .blend(mine.selfMask().visualize(palette=["00BFFF"], opacity=0.5))
        .blend(edge.selfMask().visualize(palette=["00FF44"]))
    )

    return {"mine": mine.rename("detected").unmask(0), "edge": edge, "baseline_rgb": baseline_rgb, "recent_rgb": recent_rgb, "original": original, "detection": detection,
            "stats": {"mine_area_ha": mine_area_ha}}


def run_mine_detection(latitude: float, longitude: float, radius: int, legality_options: dict | None = None) -> dict:
    aoi = make_aoi(latitude, longitude, radius)
    detected = _detect(aoi)
    original_url, detection_url = thumb_url(detected["original"], aoi), thumb_url(detected["detection"], aoi)
    before_url, after_url = thumb_url(detected["baseline_rgb"], aoi), thumb_url(detected["recent_rgb"], aoi)
    options = legality_options or {}
    kwargs = {k: options[k] for k in ("water_buffer_m", "lease_geojson", "scale") if k in options}
    forecast = None
    if options.get("forest_forecast_years"):
        from .forest_forecast import failed, run_forest_forecast
        years = int(options["forest_forecast_years"])
        try:
            forecast = run_forest_forecast(latitude, longitude, aoi, detected["mine"], years)
        except Exception as exc:  # the prediction is optional; never fail the mine analysis because of it
            forecast = failed(years, exc)
    legality = run_legality_check(aoi, detected["mine"], "mining", **kwargs) if options.get("enabled", True) else {"status": "skipped", "error": None, "checks": [], "protected_areas": [], "reasons": [], "verdict": None, "lease": {"provided": False, "outside_ha": None, "warning": None}, "water_buffer_m": options.get("water_buffer_m", 100), "datasets": []}
    datasets = [{"name": "Sentinel-2 SR Harmonized", "id": S2, "version_or_period": f"recent {RECENT}, baseline {BASELINE}", "role": "spectral detection"}, {"name": "ESA WorldCover", "id": "ESA/WorldCover/v100", "version_or_period": "v100", "role": "land-cover exclusions"}]
    if forecast and forecast.get("status") == "ok":
        datasets += forecast["datasets"]
    return {
        "analysis_type": "Mine Detection",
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
            "after_label": "Recent composite (2023-2024)",
            "note": "Swipe between cloud-screened Sentinel-2 median composites. Spectral differences are screening evidence and require visual or field verification.",
        },
        "meta": {**new_report_meta(), "datasets": datasets},
        "forest_forecast": forecast,
        "legality": legality,
        "overlays": [item for item in [make_overlay(detected["original"], {}, "recent_rgb", "Recent composite (true colour)", native_resolution_m=20), make_overlay(detected["mine"].selfMask(), {"palette":["#00BFFF"]}, "mine_fill", "Detected mine area", opacity=.5, native_resolution_m=20, legend={"title":"Mining detection","items":[{"label":"Mine fill","color":"#00BFFF"},{"label":"Mine outline","color":"#00FF44"}]}), make_overlay(detected["edge"].selfMask(), {"palette":["#00FF44"]}, "mine_outline", "Mine outline", native_resolution_m=20)] if item],
        "result_title": "Detected Mine Areas (blue fill, green outline)",
    }
