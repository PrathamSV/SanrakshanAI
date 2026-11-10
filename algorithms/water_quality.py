"""Water-body monitoring from Sentinel-2, Sentinel-3 OLCI and Sentinel-1.

The module intentionally reports relative indicators.  It never converts an
index to a laboratory concentration without a locally validated calibration.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import ee

from .common import (CLOUD_SCORE_BAND, CLOUD_SCORE_PLUS, CLOUD_SCORE_THRESHOLD,
                     clamp_window, make_aoi, make_overlay, mask_sentinel2_clouds,
                     month_starts, new_report_meta, shift_years)
from .stats_utils import anomaly, trend_from_monthly

S2, CLOUD_SCORE, S3, S1, GSW = "COPERNICUS/S2_SR_HARMONIZED", CLOUD_SCORE_PLUS, "COPERNICUS/S3/OLCI", "COPERNICUS/S1_GRD", "JRC/GSW1_4/GlobalSurfaceWater"
CS_THRESHOLD, GLINT_NIR, MIN_WATER_PIXELS_S2, MIN_WATER_PIXELS_S3, MIN_PIXELS_S3 = CLOUD_SCORE_THRESHOLD, 0.06, 50, 25, 15
SAR_WATER_VV_DB = -16


def _s2_collection(aoi: ee.Geometry, start: str, end: str) -> ee.ImageCollection:
    source = ee.ImageCollection(S2).filterBounds(aoi).filterDate(start, end)
    cloud = ee.ImageCollection(CLOUD_SCORE)
    return mask_sentinel2_clouds(source).map(_clean_s2)


def _s2_limits(aoi: ee.Geometry) -> dict[str, str | None]:
    """Availability at the requested site; sorting a small spatial subset only."""
    collection = ee.ImageCollection(S2).filterBounds(aoi)
    try:
        return {"first": collection.sort("system:time_start").first().date().format("YYYY-MM-dd").getInfo(),
                "last": collection.sort("system:time_start", False).first().date().format("YYYY-MM-dd").getInfo()}
    except Exception as exc:
        return {"first": None, "last": None, "error": str(exc)}


def _clean_s2(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    clear = image.select("cs_cdf").gte(CS_THRESHOLD).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    reflectance = image.select(["B1", "B2", "B3", "B4", "B5", "B8", "B11"]).multiply(0.0001)
    return reflectance.addBands(scl).updateMask(clear).copyProperties(image, ["system:time_start"])


def _s2_composite(aoi: ee.Geometry, start: str, end: str) -> tuple[ee.Image | None, int]:
    collection = _s2_collection(aoi, start, end)
    count = int(collection.size().getInfo() or 0)
    return (collection.median().clip(aoi), count) if count else (None, 0)


def _water_mask(composite: ee.Image) -> ee.Image:
    gsw = ee.Image(GSW).select("occurrence").unmask(0).gte(50)
    mndwi = composite.normalizedDifference(["B3", "B11"]).gt(0)
    return composite.select("SCL").eq(6).And(gsw).And(mndwi).focalMin(radius=1, kernelType="square", units="pixels").rename("water")


def _s2_indicators(composite: ee.Image, water: ee.Image, aoi: ee.Geometry) -> dict:
    glint = composite.select("B8").gt(GLINT_NIR)
    usable = water.And(glint.Not())
    ndci = composite.normalizedDifference(["B5", "B4"]).rename("ndci")
    ndti = composite.normalizedDifference(["B4", "B3"]).rename("ndti")
    # This is intentionally a ratio only: OC3 is presented as experimental
    # elsewhere and not used for a bloom / status conclusion.
    ratio = composite.select("B1").max(composite.select("B2")).divide(composite.select("B3")).log10().rename("oc3_ratio")
    stack = ee.Image.cat([ndci, ndti, composite.select("B4").rename("red_reflectance"), ratio]).updateMask(usable)
    reducer = ee.Reducer.median().combine(ee.Reducer.percentile([10, 90]), "", True).combine(ee.Reducer.stdDev(), "", True).combine(ee.Reducer.count(), "", True)
    values = stack.reduceRegion(reducer, aoi, 20, maxPixels=1e9, tileScale=4).getInfo()
    water_pixels = int(water.reduceRegion(ee.Reducer.sum(), aoi, 20, maxPixels=1e9, tileScale=4).get("water").getInfo() or 0)
    glint_pixels = int(glint.And(water).reduceRegion(ee.Reducer.sum(), aoi, 20, maxPixels=1e9, tileScale=4).get("B8").getInfo() or 0)
    return {"n_water_pixels": water_pixels, "glint_fraction_pct": 100 * glint_pixels / water_pixels if water_pixels else None,
            "ndci": values.get("ndci_median"), "ndci_p90": values.get("ndci_p90"), "ndti": values.get("ndti_median"), "red_reflectance": values.get("red_reflectance_median"), "oc3_ratio": values.get("oc3_ratio_median"), "n_valid_pixels": int(values.get("ndci_count") or 0)}


def _s1_metrics(aoi: ee.Geometry, start: str, end: str, optical_water: ee.Image) -> dict:
    base = ee.ImageCollection(S1).filterBounds(aoi).filterDate(start, end).filter(ee.Filter.eq("instrumentMode", "IW")).filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    asc, desc = base.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING")), base.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
    asc_n, desc_n = int(asc.size().getInfo() or 0), int(desc.size().getInfo() or 0)
    chosen, direction = (asc, "ASCENDING") if asc_n >= desc_n else (desc, "DESCENDING")
    count = max(asc_n, desc_n)
    if not count:
        return {"status": "insufficient_data", "n_scenes": 0, "orbit_direction": None, "vv_median_db": None, "vh_median_db": None, "water_area_ha": None, "note": "No Sentinel-1 IW VV/VH scenes in this window."}
    image = chosen.median(); sar_water = image.select("VV").lt(SAR_WATER_VV_DB)
    values = image.updateMask(optical_water).select(["VV", "VH"]).reduceRegion(ee.Reducer.median(), aoi, 20, maxPixels=1e9, tileScale=4).getInfo()
    area = sar_water.multiply(ee.Image.pixelArea()).reduceRegion(ee.Reducer.sum(), aoi, 20, maxPixels=1e9, tileScale=4).get("VV").getInfo()
    return {"status": "ok", "n_scenes": count, "orbit_direction": direction, "vv_median_db": values.get("VV"), "vh_median_db": values.get("VH"), "water_area_ha": float(area or 0) / 10_000, "threshold_db": SAR_WATER_VV_DB, "note": "Fixed -16 dB SAR-water screening threshold; Otsu is intentionally not used unless a clearly bimodal site histogram is verified."}


def _monthly_s2(aoi: ee.Geometry, water: ee.Image, start: date, end: date) -> list[dict]:
    """Compute all monthly optical values in one EE request, preserving gaps."""
    empty = ee.Image.constant([0] * 8).rename(["B1", "B2", "B3", "B4", "B5", "B8", "B11", "SCL"]).updateMask(ee.Image(0))
    features = []
    reducer = ee.Reducer.median().combine(ee.Reducer.count(), "", True)
    for month in month_starts(start, end):
        begin = date.fromisoformat(month + "-01"); finish = (begin.replace(day=28) + timedelta(days=4)).replace(day=1)
        source = _s2_collection(aoi, begin.isoformat(), finish.isoformat()); scenes = source.size()
        image = ee.Image(ee.Algorithms.If(scenes.gt(0), source.median(), empty))
        usable = water.And(image.select("B8").lte(GLINT_NIR))
        stack = ee.Image.cat([image.normalizedDifference(["B5", "B4"]).rename("value"), image.normalizedDifference(["B4", "B3"]).rename("ndti"), image.select("B4").rename("red_reflectance")]).updateMask(usable)
        values = stack.reduceRegion(reducer, aoi, 20, maxPixels=1e9, tileScale=4)
        features.append(ee.Feature(None, {"month": month, "n_scenes": scenes, "value": values.get("value_median"), "ndti": values.get("ndti_median"), "red_reflectance": values.get("red_reflectance_median"), "n_valid_pixels": values.get("value_count")}))
    # Earth Engine rejects a large FeatureCollection of reductions as "too many
    # concurrent aggregations".  Small batches retain gaps without asking the
    # client to make a request for every individual month.
    raw = []
    for offset in range(0, len(features), 3):
        raw.extend(ee.FeatureCollection(features[offset:offset + 3]).getInfo().get("features", []))
    rows = []
    for feature in raw:
        props = feature["properties"]
        enough = int(props.get("n_scenes") or 0) >= 2 and int(props.get("n_valid_pixels") or 0) >= MIN_WATER_PIXELS_S2
        rows.append({"month": props["month"], "value": props.get("value") if enough else None, "ndti": props.get("ndti") if enough else None, "red_reflectance": props.get("red_reflectance") if enough else None, "n_scenes": int(props.get("n_scenes") or 0)})
    return rows


def _mci(aoi: ee.Geometry, start: str, end: str, water: ee.Image, water_pixels: int) -> dict:
    if water_pixels < MIN_WATER_PIXELS_S3:
        return {"status": "skipped", "value": None, "n_scenes": 0, "n_valid_pixels": 0, "error": "water body too small for 300 m sensor"}
    source = ee.ImageCollection(S3).filterBounds(aoi).filterDate(start, end)
    n_scenes = int(source.size().getInfo() or 0)
    if not n_scenes:
        return {"status": "insufficient_data", "value": None, "n_scenes": 0, "n_valid_pixels": 0, "error": "No OLCI scenes in this window."}
    # OLCI Level-1 radiance scales are asset metadata.  If they are unavailable,
    # skip instead of assuming a coefficient or producing a misleading index.
    metadata = source.first().getInfo()
    bands = {item.get("id"): item.get("scale") for item in metadata.get("bands", [])}
    required = ("Oa10_radiance", "Oa11_radiance", "Oa12_radiance")
    if any(bands.get(name) is None for name in required):
        return {"status": "unavailable", "value": None, "n_scenes": n_scenes, "n_valid_pixels": 0, "error": "OLCI per-band radiance scales were not available in asset metadata."}
    def index(image):
        q = image.select("quality_flags")
        clear = q.bitwiseAnd(1 << 25).eq(0).And(q.bitwiseAnd(1 << 22).eq(0)).And(q.bitwiseAnd(1 << 27).eq(0)).And(q.bitwiseAnd(1 << 21).eq(0)).And(q.bitwiseAnd(1 << 31).eq(0))
        l681 = image.select("Oa10_radiance").multiply(bands["Oa10_radiance"]); l709 = image.select("Oa11_radiance").multiply(bands["Oa11_radiance"]); l753 = image.select("Oa12_radiance").multiply(bands["Oa12_radiance"])
        return l709.subtract(l681).subtract(l753.subtract(l681).multiply((708.75 - 681.25) / (753.75 - 681.25))).rename("mci").updateMask(clear)
    image = source.map(index).median().updateMask(water)
    values = image.reduceRegion(ee.Reducer.median().combine(ee.Reducer.count(), "", True), aoi, 300, maxPixels=1e9, tileScale=4).getInfo()
    pixels = int(values.get("mci_count") or 0)
    return {"status": "ok" if pixels >= MIN_PIXELS_S3 else "insufficient_data", "value": values.get("mci_median") if pixels >= MIN_PIXELS_S3 else None, "n_scenes": n_scenes, "n_valid_pixels": pixels, "error": None if pixels >= MIN_PIXELS_S3 else "Too few valid OLCI pixels after approximate quality screening."}


def run_water_quality(latitude: float, longitude: float, radius: int, years_back: int = 5) -> dict:
    if not 250 <= radius <= 10_000:
        raise ValueError("Water-quality radius must be between 250 and 10,000 m.")
    aoi = make_aoi(latitude, longitude, radius)
    limits = _s2_limits(aoi)
    if not limits.get("last"):
        raise RuntimeError(limits.get("error") or "Cannot determine Sentinel-2 availability")
    end = date.fromisoformat(str(limits["last"])) + timedelta(days=1)
    start, end = clamp_window(end - timedelta(days=30), end, limits) or (end, end)
    composite, scene_count = _s2_composite(aoi, start.isoformat(), end.isoformat())
    base = {"analysis_type": "Water Quality Monitoring", "inputs": {"latitude": latitude, "longitude": longitude, "radius_meters": radius}, "meta": {**new_report_meta(), "datasets": [{"name": "Sentinel-2 SR Harmonized", "id": S2, "role": "optical indices"}, {"name": "Cloud Score+", "id": CLOUD_SCORE, "role": "cloud screening"}, {"name": "Sentinel-3 OLCI", "id": S3, "role": "relative MCI"}, {"name": "Sentinel-1 GRD", "id": S1, "role": "surface condition"}], "data_limits": {"S2": limits}, "thresholds": {"CS_THRESHOLD": CS_THRESHOLD, "GLINT_NIR": GLINT_NIR, "SAR_WATER_VV_DB": SAR_WATER_VV_DB}}, "images": {}, "overlays": [], "result_title": "Water quality monitoring"}
    if composite is None:
        return {**base, "water_body": {"status": "no_water", "water_area_ha_optical": None, "n_water_pixels_s2": 0, "n_water_pixels_s3": 0, "warnings": ["No clear Sentinel-2 imagery in the latest 30-day window."]}, "indicators": {}, "error": "No sufficient open water found within this radius; increase the radius (up to 10 km) or move the point onto the water body."}
    water = _water_mask(composite); current = _s2_indicators(composite, water, aoi)
    if current["n_water_pixels"] < MIN_WATER_PIXELS_S2:
        return {**base, "water_body": {"status": "no_water", "water_area_ha_optical": current["n_water_pixels"] * .04, "n_water_pixels_s2": current["n_water_pixels"], "n_water_pixels_s3": 0, "warnings": []}, "indicators": {}, "error": "No sufficient open water found within this radius; increase the radius (up to 10 km) or move the point onto the water body."}
    mci = _mci(aoi, start.isoformat(), end.isoformat(), water, current["n_water_pixels"])
    sar = _s1_metrics(aoi, start.isoformat(), end.isoformat(), water)
    record_start = max(shift_years(end, years_back), date.fromisoformat(str(limits["first"])))
    monthly = _monthly_s2(aoi, water, record_start, end)
    baseline = [row["value"] for row in monthly if row["month"][5:7] == start.strftime("%m") and row["month"][:4] != start.strftime("%Y")]
    ndci_status = anomaly(current["ndci"], baseline)
    bloom = bool(current["ndci"] is not None and ndci_status["percentile"] is not None and current["ndci"] > 0 and ndci_status["percentile"] >= 90)
    ndci = composite.normalizedDifference(["B5", "B4"]).updateMask(water)
    ndti = composite.normalizedDifference(["B4", "B3"]).updateMask(water)
    palette = ["#001a70", "#00c8ff", "#ffff00", "#ff3300"]
    overlays = [
        make_overlay(composite, {"bands": ["B4", "B3", "B2"], "min": 0, "max": .3, "gamma": 1.3}, "recent_rgb", "Recent composite (true colour)", native_resolution_m=20),
        make_overlay(water.focalMax(1).And(water.focalMin(1).Not()).selfMask(), {"palette": ["#00BFFF"]}, "water_outline", "Water mask outline", native_resolution_m=20, legend={"title": "Water quality", "items": [{"label": "Water outline", "color": "#00BFFF"}]}),
        make_overlay(ndci, {"min": -.2, "max": .4, "palette": palette}, "ndci_now", "NDCI current window", native_resolution_m=20, legend={"title": "NDCI", "min": -.2, "max": .4, "unit": "index", "palette": palette}),
        make_overlay(ndti, {"min": -.2, "max": .4, "palette": palette}, "ndti_now", "NDTI current window", shown=False, native_resolution_m=20, legend={"title": "NDTI", "min": -.2, "max": .4, "unit": "index", "palette": palette}),
    ]
    if years_back:
        then = _s2_collection(aoi, shift_years(start, years_back).isoformat(), shift_years(end, years_back).isoformat()).median().clip(aoi)
        overlays.append(make_overlay(then.normalizedDifference(["B5", "B4"]), {"min": -.2, "max": .4, "palette": palette}, "ndci_then", f"NDCI {years_back} year comparison", shown=False, native_resolution_m=20))
    return {**base, "overlays": [item for item in overlays if item], "water_body": {"status": "ok", "water_area_ha_optical": current["n_water_pixels"] * .04, "n_water_pixels_s2": current["n_water_pixels"], "n_water_pixels_s3": current["n_water_pixels"] // 225, "warnings": ["OLCI is uncorrected top-of-atmosphere radiance; its cloud screening is approximate."]}, "indicators": {"NDCI": {"value": current["ndci"], "unit": "index", "bloom_flag": bloom, "baseline": {"median": ndci_status["median"], "sigma": ndci_status["sigma"]}, "z": ndci_status["z"], "percentile_vs_baseline": ndci_status["percentile"], "anomaly_status": ndci_status["status"], "series": monthly, "trend": trend_from_monthly(monthly)}, "NDTI": {"value": current["ndti"], "unit": "index", "series": monthly}, "red_reflectance": {"value": current["red_reflectance"], "unit": "reflectance", "series": monthly}, "OC3_style": {"value": current["oc3_ratio"], "unit": "log10 blue/green ratio", "confidence": "low", "error": "Experimental ratio only; no concentration is reported for potentially turbid inland water."}, "MCI": {**mci, "unit": "W m-2 sr-1 um-1 (relative radiance index)"}, "SAR": sar}, "error": None}
