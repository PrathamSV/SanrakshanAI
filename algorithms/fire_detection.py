"""MODIS FIRMS hotspot screening with optional Sentinel-2 burned-area estimate."""

from __future__ import annotations

import ee

from .common import (CLOUD_SCORE_PLUS, CLOUD_SCORE_THRESHOLD, fetch_png, make_aoi,
                     make_overlay, mask_sentinel2_clouds, new_report_meta, thumb_url)
from .legality import run_legality_check

FIRMS = "FIRMS"
S2 = "COPERNICUS/S2_SR_HARMONIZED"
MIN_CONFIDENCE = 30
DNBR_THRESHOLD = 0.27


def _mask_s2(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    keep = scl.eq(2).Or(scl.eq(4)).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
    return image.updateMask(keep)


def _mask_s2_collection(collection: ee.ImageCollection) -> ee.ImageCollection:
    return mask_sentinel2_clouds(collection).map(_mask_s2)


def _count(mask: ee.Image, area: ee.Geometry) -> float:
    value = mask.unmask(0).reduceRegion(ee.Reducer.sum(), area, 1000, maxPixels=1e9, tileScale=4).values().get(0).getInfo()
    return float(value or 0)


def run_fire_detection(latitude: float, longitude: float, radius: int, window_days: int = 7,
                       legality_options: dict | None = None) -> dict:
    if not 1 <= window_days <= 30:
        raise ValueError("Fire window must be between 1 and 30 days.")
    aoi = make_aoi(latitude, longitude, radius)
    search = ee.Geometry.Point([longitude, latitude]).buffer(max(radius, 5000))
    latest_text = ee.ImageCollection(FIRMS).sort("system:time_start", False).first().date().format("YYYY-MM-dd").getInfo()
    latest = ee.Date(latest_text)
    end, start = latest.advance(1, "day"), latest.advance(-window_days + 1, "day")
    fires = ee.ImageCollection(FIRMS).filterDate(start, end).filterBounds(search).map(lambda i: i.updateMask(i.select("confidence").gte(MIN_CONFIDENCE)))
    fire_count = fires.size().getInfo()
    if fire_count:
        max_image = fires.select(["T21", "confidence"]).max()
        hotspot = max_image.select("confidence").mask().unmask(0).gt(0).rename("hotspot")
        max_brightness = max_image.select("T21").reduceRegion(ee.Reducer.max(), search, 1000, maxPixels=1e9, tileScale=4).get("T21").getInfo()
    else:
        hotspot, max_image, max_brightness = ee.Image(0).rename("hotspot"), ee.Image(0), None
    count_aoi, count_nearby = _count(hotspot, aoi), _count(hotspot, search)
    pre_start = start.advance(-60, "day")
    pre_col = _mask_s2_collection(ee.ImageCollection(S2).filterBounds(search).filterDate(pre_start, start))
    post_col = _mask_s2_collection(ee.ImageCollection(S2).filterBounds(search).filterDate(start, end))
    pre_n, post_n = pre_col.size().getInfo(), post_col.size().getInfo()
    pre_source = None
    burned = None
    burn_status = "insufficient clear imagery"
    if pre_n and post_n:
        pre, post = pre_col.median(), post_col.median()
        pre_source = pre
        dnbr = pre.normalizedDifference(["B8", "B12"]).subtract(post.normalizedDifference(["B8", "B12"]))
        vegetated = pre.normalizedDifference(["B8", "B4"]).gt(0.3)
        not_water = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").neq(80)
        burned = dnbr.gt(DNBR_THRESHOLD).And(vegetated).And(not_water).unmask(0).rename("detected")
        burn_status = "available"
        burned_area = float(burned.multiply(ee.Image.pixelArea()).reduceRegion(ee.Reducer.sum(), aoi, 20, maxPixels=1e9, tileScale=4).get("detected").getInfo() or 0) / 10_000
        original_source = post
    else:
        burned_area = None
        original_source = post_col.median() if post_n else (pre_col.median() if pre_n else None)
    if original_source is None:
        raise ValueError("No Sentinel-2 imagery in this area for the selected period")
    radius_visible = max(int(radius * .03), 150)
    # Sample pixelLonLat rather than vectorising the 1 km raster; this is fast,
    # yields point centres, and intentionally limits the display to 200 points.
    points = max_image.addBands(ee.Image.pixelLonLat()).updateMask(hotspot).sample(
        region=search, scale=1000, numPixels=200, geometries=True
    )
    raw_hotspots = points.getInfo().get("features", [])
    hotspots = []
    for feature in raw_hotspots[:200]:
        coordinates = feature.get("geometry", {}).get("coordinates", [])
        properties = feature.get("properties", {})
        if len(coordinates) >= 2:
            hotspots.append({"lat": float(coordinates[1]), "lon": float(coordinates[0]),
                             "brightness_k": properties.get("T21"),
                             "confidence": properties.get("confidence")})
    circles = ee.Image(0).byte().paint(
        points.map(lambda feature: ee.Feature(feature).buffer(radius_visible)), 1
    ).unmask(0).rename("detected")
    detected = burned if burned is not None else circles
    original = original_source.visualize(bands=["B4", "B3", "B2"], min=0, max=3000, gamma=1.2)
    detection = original.blend(circles.selfMask().visualize(palette=["red"], opacity=.8))
    if burned is not None:
        detection = detection.blend(burned.selfMask().visualize(palette=["orange"], opacity=.65))
    # The wider thumbnail makes nearby (5 km) hotspots visible.
    original_url, detection_url = thumb_url(original, search), thumb_url(detection, search)
    temporal_comparison = None
    if pre_source is not None:
        before_url = thumb_url(pre_source.visualize(bands=["B4", "B3", "B2"], min=0, max=3000, gamma=1.2), search)
        temporal_comparison = {
            "before_png": fetch_png(before_url),
            "after_png": fetch_png(original_url),
            "before_label": "Pre-event composite (60 days before)",
            "after_label": "Current fire-window composite",
            "note": "Swipe between cloud-screened Sentinel-2 composites. Hotspots and possible burned areas are shown separately in the detection overlay.",
        }
    options = legality_options or {}
    kwargs = {k: options[k] for k in ("water_buffer_m", "scale") if k in options}
    legality = run_legality_check(aoi, detected, "fire", **kwargs) if options.get("enabled", True) else {"status": "skipped", "error": None, "checks": [], "protected_areas": [], "reasons": [], "verdict": None, "lease": {"provided": False, "outside_ha": None, "warning": None}, "water_buffer_m": options.get("water_buffer_m", 100), "datasets": []}
    overlays = [make_overlay(original.clip(search), {}, "recent_rgb", "Recent composite (true colour)", native_resolution_m=20)]
    if burned is not None:
        overlays.append(make_overlay(burned.selfMask().clip(aoi), {"palette": ["#ff8c00"]}, "burned_area", "Burned-area estimate", opacity=.65, native_resolution_m=20, legend={"title": "Fire screening", "items": [{"label": "Hotspot", "color": "#ff0000"}, {"label": "Burned estimate", "color": "#ff8c00"}]}))
    return {"analysis_type": "Forest Fire Detection", "inputs": {"latitude": latitude, "longitude": longitude, "radius_meters": radius, "window_days": window_days, "latest_available_firms_date": latest_text},
            "stats": {"hotspot_count_aoi": count_aoi, "hotspot_count_nearby": count_nearby, "burned_area_ha": burned_area, "max_brightness_k": float(max_brightness) if max_brightness is not None else None, "burn_status": burn_status, "latest_detection_date": latest_text},
            "images": {"original_url": original_url, "detection_url": detection_url, "original_png": fetch_png(original_url), "detection_png": fetch_png(detection_url)},
            "temporal_comparison": temporal_comparison,
            "hotspots": hotspots,
            "overlays": [layer for layer in overlays if layer],
            "meta": {**new_report_meta(), "datasets": [{"name": "NASA LANCE FIRMS", "id": FIRMS, "version_or_period": f"{start.format('YYYY-MM-dd').getInfo()} to {end.advance(-1, 'day').format('YYYY-MM-dd').getInfo()}", "role": "1 km MODIS active-fire hotspots"}, {"name": "Sentinel-2 SR Harmonized", "id": S2, "version_or_period": "pre 60 days and selected post window", "role": "optional dNBR burned estimate"}, {"name": "Cloud Score+", "id": CLOUD_SCORE_PLUS, "version_or_period": f"cs_cdf >= {CLOUD_SCORE_THRESHOLD}", "role": "cloud and shadow masking"}, {"name": "ESA WorldCover", "id": "ESA/WorldCover/v200", "version_or_period": "v200 (2021)", "role": "water exclusion"}]},
            "legality": legality, "result_title": f"Fire screening: red hotspots, orange burned estimate. Latest available FIRMS date: {latest_text}"}
