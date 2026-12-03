"""MODIS FIRMS hotspot screening with optional Sentinel-2 burned-area estimate and multi-anchor spatial union."""

from __future__ import annotations

import ee

from .common import fetch_png, make_aoi, make_overlay, new_report_meta, thumb_url
from .legality import run_legality_check

FIRMS = "FIRMS"
S2 = "COPERNICUS/S2_SR_HARMONIZED"
MIN_CONFIDENCE = 30
DNBR_THRESHOLD = 0.27


def _mask_s2(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    keep = scl.eq(2).Or(scl.eq(4)).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
    return image.updateMask(keep)


def _count(mask: ee.Image, area: ee.Geometry) -> float:
    value = mask.unmask(0).reduceRegion(ee.Reducer.sum(), area, 1000, maxPixels=1e9, tileScale=4).values().get(0).getInfo()
    return float(value or 0)


def build_unified_aoi(anchors: list[tuple[float, float]], radius: int, default_lat: float, default_lon: float) -> tuple[ee.Geometry, ee.Geometry]:
    """
    Builds a non-overlapping, dissolved geometric spatial union across multiple anchor coordinates.
    Overlapping sections are merged automatically so every pixel is evaluated exactly once.
    """
    if not anchors:
        aoi = make_aoi(default_lat, default_lon, radius)
        search = ee.Geometry.Point([default_lon, default_lat]).buffer(max(radius, 5000))
        return aoi, search

    circle_geometries = [
        ee.Geometry.Point([lon, lat]).buffer(radius)
        for lat, lon in anchors
    ]
    # Geometric union dissolver
    dissolved = ee.FeatureCollection([ee.Feature(geom) for geom in circle_geometries]).union(maxError=20)
    aoi = ee.Geometry(dissolved.first().geometry())
    
    # Search geometry buffered around the unified AOI for regional context
    search_geometries = [
        ee.Geometry.Point([lon, lat]).buffer(max(radius, 5000))
        for lat, lon in anchors
    ]
    dissolved_search = ee.FeatureCollection([ee.Feature(geom) for geom in search_geometries]).union(maxError=50)
    search = ee.Geometry(dissolved_search.first().geometry())
    
    return aoi, search


def run_fire_detection(latitude: float, longitude: float, radius: int, window_days: int = 7,
                       legality_options: dict | None = None,
                       event_date: str | None = None,
                       anchors: list[tuple[float, float]] | None = None) -> dict:
    if not 1 <= window_days <= 30:
        raise ValueError("Fire window must be between 1 and 30 days.")
    
    # 1. Build Spatial Geometry: Single Point or Dissolved Multi-Circle Union
    valid_anchors = anchors if anchors and len(anchors) > 0 else [(latitude, longitude)]
    is_multi_anchor = len(valid_anchors) > 1
    aoi, search = build_unified_aoi(valid_anchors, radius, latitude, longitude)

    # 2. Date Anchoring: Present-day or Historical Event Audit
    if event_date:
        latest_text = str(event_date).strip()
        latest = ee.Date(latest_text)
    else:
        latest_text = ee.ImageCollection(FIRMS).sort("system:time_start", False).first().date().format("YYYY-MM-dd").getInfo()
        latest = ee.Date(latest_text)
    end, start = latest.advance(1, "day"), latest.advance(-window_days + 1, "day")

    # 3. NASA FIRMS Active Thermal Hotspots
    fires = ee.ImageCollection(FIRMS).filterDate(start, end).filterBounds(search).map(lambda i: i.updateMask(i.select("confidence").gte(MIN_CONFIDENCE)))
    fire_count = fires.size().getInfo()
    if fire_count:
        max_image = fires.select(["T21", "confidence"]).max()
        hotspot = max_image.select("confidence").mask().unmask(0).gt(0).rename("hotspot")
        max_brightness = max_image.select("T21").reduceRegion(ee.Reducer.max(), search, 1000, maxPixels=1e9, tileScale=4).get("T21").getInfo()
    else:
        hotspot, max_image, max_brightness = ee.Image(0).rename("hotspot"), ee.Image(0), None
    count_aoi, count_nearby = _count(hotspot, aoi), _count(hotspot, search)

    # 4. Sentinel-2 Multi-Spectral Burn Analysis (Pre vs. Post Fire)
    pre_start = start.advance(-60, "day")
    pre_col = ee.ImageCollection(S2).filterBounds(search).filterDate(pre_start, start).map(_mask_s2)
    post_col = ee.ImageCollection(S2).filterBounds(search).filterDate(start, end.advance(15, "day") if event_date else end).map(_mask_s2)
    pre_n, post_n = pre_col.size().getInfo(), post_col.size().getInfo()
    pre_source = None
    burned = None
    ai_diagnostics = None
    burn_status = "insufficient clear imagery"
    if pre_n and post_n:
        pre, post = pre_col.median(), post_col.median()
        pre_source = pre
        
        # dNBR Core Baseline (Key & Benson, 2006)
        nbr_pre = pre.normalizedDifference(["B8", "B12"])
        nbr_post = post.normalizedDifference(["B8", "B12"])
        dnbr = nbr_pre.subtract(nbr_post)

        # Vegetation baseline check: must be vegetated land before event
        vegetated_pre = pre.normalizedDifference(["B8", "B4"]).gt(0.25)

        # Water exclusion (ESA WorldCover Map != 80)
        not_water = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map").neq(80)

        # Multi-Severity Burn Consensus:
        burned = (
            dnbr.gt(DNBR_THRESHOLD)
            .And(vegetated_pre)
            .And(not_water)
            .unmask(0)
            .rename("detected")
        )
        burn_status = "available"

        # Thermal-Constrained Invariant Integration:
        # Universal Thermal Gate: If zero active thermal alerts were recorded in or near this area,
        # there is no physical fire event here (eliminating false alarms from tea pruning, autumn leaf shed, or wrong coordinates).
        if count_aoi == 0 and count_nearby == 0:
            burned_area = 0.0
            burned = None
        else:
            thermal_zone = None
            if fire_count > 0 and count_aoi > 0:
                # Constrain optical burn scar calculation to contiguous perimeter of active thermal radiation
                # so expanding the search radius does not incorporate unrelated landscape changes.
                thermal_points = max_image.addBands(ee.Image.pixelLonLat()).updateMask(hotspot).sample(
                    region=aoi, scale=1000, numPixels=300, geometries=True
                )
                buffered_thermal = thermal_points.map(lambda f: ee.Feature(f).buffer(1500))
                thermal_fc = ee.FeatureCollection(buffered_thermal)
                if thermal_fc.size().getInfo() > 0:
                    thermal_zone = thermal_fc.union(maxError=20).geometry()
                    burned = burned.clip(thermal_zone)
            burned_area = float(burned.multiply(ee.Image.pixelArea()).reduceRegion(
                ee.Reducer.sum(), aoi, 20, maxPixels=1e9, tileScale=4
            ).get("detected").getInfo() or 0) / 10_000
            try:
                from .adaptive_fire_ml import compute_adaptive_burn_ml
                ai_diagnostics = compute_adaptive_burn_ml(
                    dnbr, nbr_post, vegetated_pre, not_water, thermal_zone, aoi, DNBR_THRESHOLD
                )
            except Exception as _ai_exc:
                ai_diagnostics = {"status": "error", "error": str(_ai_exc)}
        original_source = post
    else:
        burned_area = None
        original_source = post_col.median() if post_n else (pre_col.median() if pre_n else None)
    if original_source is None:
        raise ValueError("No Sentinel-2 imagery in this area for the selected period")

    radius_visible = max(int(radius * .03), 150)
    # Sample point centers for map markers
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

    original_url, detection_url = thumb_url(original, search), thumb_url(detection, search)
    temporal_comparison = None
    if pre_source is not None:
        before_url = thumb_url(pre_source.visualize(bands=["B4", "B3", "B2"], min=0, max=3000, gamma=1.2), search)
        temporal_comparison = {
            "before_png": fetch_png(before_url),
            "after_png": fetch_png(original_url),
            "before_label": "Pre-event composite (60 days before)",
            "after_label": "Current fire-window composite" if not event_date else f"Fire-window composite ({event_date})",
            "note": "Swipe between cloud-screened Sentinel-2 composites. Hotspots and calibrated burned areas are shown separately in the detection overlay.",
        }
    options = legality_options or {}
    kwargs = {k: options[k] for k in ("water_buffer_m", "scale") if k in options}
    legality = run_legality_check(aoi, detected, "fire", **kwargs) if options.get("enabled", True) else {"status": "skipped", "error": None, "checks": [], "protected_areas": [], "reasons": [], "verdict": None, "lease": {"provided": False, "outside_ha": None, "warning": None}, "water_buffer_m": options.get("water_buffer_m", 100), "datasets": []}
    overlays = [make_overlay(original.clip(search), {}, "recent_rgb", "Recent composite (true colour)", native_resolution_m=20)]
    if burned is not None:
        overlays.append(make_overlay(burned.selfMask().clip(aoi), {"palette": ["#ff8c00"]}, "burned_area", "Burned-area estimate", opacity=.65, native_resolution_m=20, legend={"title": "Fire screening", "items": [{"label": "Hotspot", "color": "#ff0000"}, {"label": "Burned estimate", "color": "#ff8c00"}]}))
    
    total_screened_ha = float(aoi.area(maxError=20).getInfo()) / 10_000
    
    title_detail = f"Fire screening (Multi-Point Union, {len(valid_anchors)} Anchors): {latest_text}" if is_multi_anchor else f"Fire screening: red hotspots, orange burned estimate. Date: {latest_text}"

    return {
        "analysis_type": "Forest Fire Detection",
        "inputs": {
            "latitude": latitude, "longitude": longitude, "radius_meters": radius,
            "window_days": window_days, "latest_available_firms_date": latest_text,
            "custom_event_date": event_date, "anchors": valid_anchors if is_multi_anchor else None,
            "is_multi_anchor": is_multi_anchor, "total_screened_ha": round(total_screened_ha, 2)
        },
        "stats": {
            "hotspot_count_aoi": count_aoi, "hotspot_count_nearby": count_nearby,
            "burned_area_ha": burned_area, "max_brightness_k": float(max_brightness) if max_brightness is not None else None,
            "burn_status": burn_status, "latest_detection_date": latest_text,
            "total_screened_ha": round(total_screened_ha, 2)
        },
        "images": {
            "original_url": original_url, "detection_url": detection_url,
            "original_png": fetch_png(original_url), "detection_png": fetch_png(detection_url)
        },
        "temporal_comparison": temporal_comparison,
        "hotspots": hotspots,
        "overlays": [layer for layer in overlays if layer],
        "meta": {
            **new_report_meta(),
            "datasets": [
                {"name": "NASA LANCE FIRMS", "id": FIRMS, "version_or_period": f"{start.format('YYYY-MM-dd').getInfo()} to {end.advance(-1, 'day').format('YYYY-MM-dd').getInfo()}", "role": "1 km MODIS active-fire hotspots"},
                {"name": "Sentinel-2 SR Harmonized", "id": S2, "version_or_period": "pre 60 days and post window", "role": "calibrated dNBR burned area estimate"},
                {"name": "ESA WorldCover", "id": "ESA/WorldCover/v100", "version_or_period": "v100", "role": "water exclusion"}
            ]
        },
        "ai_model": ai_diagnostics,
        "legality": legality,
        "result_title": title_detail
    }
