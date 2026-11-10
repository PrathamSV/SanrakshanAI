"""Fast, coarse satellite-activity screening for the five monitoring modes.

The fast path trades spatial precision for speed and only produces *activity
hotspots*: a single translucent heat layer with a low -> high colour scale.  It
never draws outlines, boundaries, or confirmed-impact masks; the full analyses
do that.

Why it is fast
--------------
* No catalogue-wide metadata queries: windows are computed from today's date in
  Python, so no request scans the global Sentinel-2 / FIRMS / S5P catalogue.
* Only the bands each screen needs are read, cloud masking uses the single SCL
  band, and spectral indices are computed once on the median composite instead
  of once per scene.
* Everything is evaluated on a fixed coarse grid (``reproject``) before the
  hotspot smoothing, so the smoothing kernel is a few pixels at every map zoom
  instead of thousands of pixels when the map is zoomed in.
* One ``getInfo`` fetches all statistics and scene counts together.  The
  hotspot tiles (``getMapId``) and the two small before/after swipe thumbnails
  are then requested concurrently, so the swipe adds little wall-clock time.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import logging
from math import pi
import time

import ee

from .common import (CLOUD_SCORE_PLUS, CLOUD_SCORE_THRESHOLD, fetch_png, make_aoi,
                     make_overlay, mask_sentinel2_clouds, new_report_meta, shift_years)

LOG = logging.getLogger(__name__)


S2 = "COPERNICUS/S2_SR_HARMONIZED"
FIRMS = "FIRMS"
NO2 = "COPERNICUS/S5P/OFFL/L3_NO2"

# Sentinel-2 screening grid.  The full detectors work at 20 m; 60 m is 9x fewer
# pixels than 20 m (and 4x more than the old 120 m), and still resolves small
# clearings, pits and ponds of a few hectares.
FAST_SCALE_M = 60
FIRE_SCALE_M = 1_000      # native FIRMS grid
AIR_SCALE_M = 2_000       # S5P L3 is ~1.1 km; 2 km is ample for a 10 km+ footprint

LAND_WINDOW_DAYS = 90
AIR_WINDOW_DAYS = 21
FIRE_WINDOW_DAYS = 14
NO2_LAG_DAYS = 7          # OFFL products arrive about a week after sensing
S2_CLOUDY_MAX = 60        # cheap metadata pre-filter; SCL still masks per pixel
FIRE_MIN_SEARCH_M = 2_000 # 1 km alert cells need a search area larger than tiny AOIs
SMOOTH_PIXELS = 2         # hotspot blur radius, in grid pixels
HOTSPOT_MIN = 0.03        # below this the hotspot layer is transparent

# Rough mine-position layer (fast Mine Detection only).  A simplified version of
# the full detector's spectral rule, applied to today's composite on the same
# coarse grid, without its 20 m morphology or lease/legal checks.
MINE_COLOUR = "#38bdf8"
MINE_MIN_PATCH_PX = 8     # ~3 ha at 60 m; drops isolated bare-soil specks
WORLDCOVER = "ESA/WorldCover/v200"

# Low -> high: yellow, amber, orange, red.
HOTSPOT_PALETTE = ["#fde68a", "#fbbf24", "#f97316", "#dc2626"]

SWIPE_YEARS_BACK = 5     # the swipe viewer compares the same calendar window 5 years ago vs today
SWIPE_PIXELS = 512        # before/after thumbnails; smaller than the full path's 900
S2_RGB_VIS = {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000, "gamma": 1.3}
NO2_PALETTE = ["#1e1b4b", "#4338ca", "#06b6d4", "#facc15", "#dc2626"]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

def _grid(scale_m: int) -> ee.Projection:
    return ee.Projection("EPSG:3857").atScale(scale_m)


def _hotspot_layer(score: ee.Image, region: ee.Geometry, layer_id: str, name: str,
                   unit: str, description: str, native_m: int) -> dict | None:
    """Smooth a 0-1 score on its coarse grid into a single translucent heat layer."""
    smooth = score.unmask(0).focalMean(radius=SMOOTH_PIXELS, kernelType="circle", units="pixels")
    hotspot = smooth.updateMask(smooth.gt(HOTSPOT_MIN)).clip(region).rename("activity")
    legend = {"title": name, "min": "low", "max": "high", "unit": unit,
              "palette": HOTSPOT_PALETTE, "description": description}
    return make_overlay(hotspot, {"min": HOTSPOT_MIN, "max": 0.6, "palette": HOTSPOT_PALETTE},
                        layer_id, name, opacity=0.7, native_resolution_m=native_m, legend=legend)


def _thumbnail(image: ee.Image, region: ee.Geometry) -> bytes:
    url = image.getThumbURL({"region": region.bounds(), "dimensions": SWIPE_PIXELS, "format": "png"})
    return fetch_png(url, retries=2, timeout=45)


def _render(overlay_jobs, before: ee.Image, after: ee.Image, region: ee.Geometry,
            before_label: str, after_label: str, note: str) -> tuple[dict | None, dict | None]:
    """Hotspot tiles and both swipe thumbnails are requested concurrently.

    The swipe images are optional context: if either fails the fast result is
    still returned, just without the before/after viewer.
    """
    jobs = overlay_jobs if isinstance(overlay_jobs, list) else [overlay_jobs]
    with ThreadPoolExecutor(max_workers=len(jobs) + 2) as pool:
        overlay_futures = [pool.submit(job) for job in jobs]
        before_future = pool.submit(_thumbnail, before, region)
        after_future = pool.submit(_thumbnail, after, region)
        overlays = [future.result() for future in overlay_futures]
        overlay = overlays if isinstance(overlay_jobs, list) else overlays[0]
        try:
            comparison = {"before_png": before_future.result(), "after_png": after_future.result(),
                          "before_label": before_label, "after_label": after_label, "note": note}
        except Exception as exc:  # thumbnails are context, never a reason to fail
            LOG.warning("Fast swipe comparison unavailable: %s", exc)
            comparison = None
    return overlay, comparison


def _fetch(payload: dict, counts: dict, empty_message: str) -> dict:
    """One round trip for stats + counts; a clear error if a window had no data."""
    try:
        return ee.Dictionary({**payload, **counts}).getInfo()
    except ee.EEException:
        # An empty window produces a band-less median, which fails the stats.
        # Only in that case pay a second, tiny request to explain why.
        sizes = ee.Dictionary(counts).getInfo()
        if any(not value for value in sizes.values()):
            raise ValueError(empty_message.format(**sizes)) from None
        raise


def _window_text(window: tuple[date, date]) -> str:
    return f"{window[0]} to {window[1] - timedelta(days=1)}"


def _years_ago(window: tuple[date, date], years: int = SWIPE_YEARS_BACK) -> tuple[date, date]:
    """The same calendar window N years earlier (same season, no EE calls)."""
    return shift_years(window[0], years), shift_years(window[1], years)


PAST_LABEL = f"{SWIPE_YEARS_BACK} years ago"


def _empty_legality() -> dict:
    return {
        "status": "skipped",
        "error": "Fast detection does not run legal-overlap screening. Run the full analysis before using a finding for follow-up.",
        "checks": [], "protected_areas": [], "reasons": [], "verdict": None,
        "lease": {"provided": False, "outside_ha": None, "warning": None},
    }


def _result(analysis_type: str, latitude: float, longitude: float, radius: int, stats: dict,
            fast: dict, overlay: dict | list | None, datasets: list[dict], started: float, *,
            scale_m: int, footprint_m: int | None = None, comparison: dict | None = None) -> dict:
    inputs = {"latitude": latitude, "longitude": longitude, "radius_meters": radius,
              "fast_scale_m": scale_m, "fast_detection": True}
    if footprint_m:
        inputs["footprint_m"] = footprint_m
    fast["elapsed_s"] = round(time.perf_counter() - started, 1)
    return {
        "analysis_type": analysis_type,
        "fast_detection": True,
        "inputs": inputs,
        "stats": stats,
        "fast": fast,
        "images": {},
        "temporal_comparison": comparison,
        "overlays": [layer for layer in (overlay if isinstance(overlay, list) else [overlay]) if layer],
        "hotspots": [],
        "legality": _empty_legality(),
        "meta": {**new_report_meta(), "datasets": datasets, "notes": [
            "Fast detection is a coarse, recent-change screen. It displays activity hotspots rather than precise boundaries.",
            "A hotspot is not confirmation of a cause, pollutant, legal breach, or on-site harm. Run the full analysis and verify material findings.",
        ]},
        "result_title": "Fast activity hotspots (coarse screening)",
    }


# --------------------------------------------------------------------------- #
# Sentinel-2 (land and water)
# --------------------------------------------------------------------------- #

def _s2_windows(today: date | None = None) -> tuple[tuple[date, date], tuple[date, date]]:
    """Recent 90-day window and the same season one year earlier (no EE calls)."""
    end = (today or date.today()) + timedelta(days=1)
    recent = (end - timedelta(days=LAND_WINDOW_DAYS), end)
    baseline_end = end - timedelta(days=365)
    return recent, (baseline_end - timedelta(days=LAND_WINDOW_DAYS), baseline_end)


def _s2_composite(aoi: ee.Geometry, window: tuple[date, date], bands: list[str]) -> tuple[ee.Image, ee.Number]:
    """Median of requested bands after Cloud Score+ and SCL masking."""
    collection = (
        ee.ImageCollection(S2)
        .filterBounds(aoi)
        .filterDate(window[0].isoformat(), window[1].isoformat())
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", S2_CLOUDY_MAX))
    )

    def clean(image: ee.Image) -> ee.Image:
        scl = image.select("SCL")
        # dark area(2), vegetation(4), bare(5), water(6), unclassified(7)
        clear = scl.eq(2).Or(scl.eq(4)).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
        return image.select(bands).updateMask(clear)

    collection = mask_sentinel2_clouds(collection).map(clean)
    return collection.select(bands).median(), collection.size()


S2_EMPTY = "Not enough clear Sentinel-2 scenes for this area (recent: {recent}, comparison: {comparison}). Try the full analysis."


def _mine_footprint(recent: ee.Image, aoi: ee.Geometry) -> ee.Image:
    """Coarse 0/1 mask of where open-cast mining surfaces likely are *today*.

    Same spectral rule as ``mine_detection`` (bare, bright SWIR, non-vegetated,
    non-water) and the same WorldCover exclusions, but evaluated once at 60 m
    with a one-pixel closing and a tiny patch filter instead of the full
    detector's 20 m opening/closing and 20 ha minimum.
    """
    ndvi = recent.normalizedDifference(["B8", "B4"])
    ndbi = recent.normalizedDifference(["B11", "B8"])
    ndwi = recent.normalizedDifference(["B3", "B8"])
    bsi = recent.expression("((S + R) - (N + B)) / ((S + R) + (N + B))",
                            {"S": recent.select("B11"), "R": recent.select("B4"), "N": recent.select("B8"), "B": recent.select("B2")})
    land = ee.ImageCollection(WORLDCOVER).first().select("Map")
    # exclude trees(10), grassland(30), cropland(40), built-up(50), water(80)
    allowed = land.neq(10).And(land.neq(30)).And(land.neq(40)).And(land.neq(50)).And(land.neq(80))
    raw = (ndvi.lt(0.15).And(bsi.gt(0.05)).And(ndbi.gt(0.08)).And(ndwi.lt(0.05))
           .And(recent.select("B12").gt(1400)).And(recent.select("B11").divide(recent.select("B4")).gt(1.2))
           .And(allowed)).unmask(0).reproject(_grid(FAST_SCALE_M))
    closed = raw.focalMax(1, "square", "pixels").focalMin(1, "square", "pixels")
    patches = closed.selfMask().connectedPixelCount(64, True)
    return closed.updateMask(patches.gte(MINE_MIN_PATCH_PX)).unmask(0).clip(aoi).rename("mine")


def _mine_layer(mine: ee.Image) -> dict | None:
    legend = {"title": "Likely mine area (rough)", "items": [{"label": "Mine surface today, ~60 m", "color": MINE_COLOUR}],
              "description": "Approximate position from a simplified spectral rule; not a boundary. Run the full analysis for outlines."}
    return make_overlay(mine.selfMask(), {"palette": [MINE_COLOUR]}, "fast_mine_position", "Likely mine area (rough)",
                        opacity=0.45, native_resolution_m=FAST_SCALE_M, legend=legend)


def _land_fast(analysis_type: str, latitude: float, longitude: float, radius: int) -> dict:
    started = time.perf_counter()
    aoi = make_aoi(latitude, longitude, radius)
    recent_window, baseline_window = _s2_windows()
    is_mine = analysis_type == "Mine Detection"
    bands = ["B2", "B3", "B4", "B8", "B11"]  # NDVI/NDBI need B4/B8/B11; B2/B3 for the swipe RGB (and mine BSI/NDWI)
    recent, recent_n = _s2_composite(aoi, recent_window, bands + (["B12"] if is_mine else []))
    baseline, baseline_n = _s2_composite(aoi, baseline_window, ["B4", "B8", "B11"])  # change indices only

    def indices(image: ee.Image) -> ee.Image:
        return ee.Image.cat([image.normalizedDifference(["B8", "B4"]), image.normalizedDifference(["B11", "B8"])]).rename(["ndvi", "ndbi"])

    change = indices(recent).subtract(indices(baseline)).reproject(_grid(FAST_SCALE_M))
    ndvi_change, ndbi_change = change.select("ndvi"), change.select("ndbi")
    if analysis_type == "Deforestation Detection":
        active = ndvi_change.lt(-0.10).And(ndbi_change.gt(0.03))
        headline = "Recent vegetation decrease with a built-up/bare-surface increase."
    else:
        active = ndvi_change.lt(-0.08).And(ndbi_change.gt(0.08))
        headline = "Recent vegetation decrease with a stronger built-up/bare-surface increase."
    score = ndvi_change.multiply(-1).max(0).divide(0.25).min(1).add(ndbi_change.max(0).divide(0.20).min(1)).divide(2).updateMask(active)

    # One mean reducer gives everything: the mean of the 0/1 mask is the active
    # fraction, so area = fraction x AOI area without a second reduction.
    mine = _mine_footprint(recent, aoi) if is_mine else None
    stats_bands = [active.unmask(0).rename("active"), change.rename(["ndvi_change", "ndbi_change"])] + ([mine] if is_mine else [])
    reduced = ee.Image.cat(stats_bands).reduceRegion(ee.Reducer.mean(), aoi, FAST_SCALE_M, maxPixels=1e8)
    info = _fetch({"stats": reduced}, {"recent": recent_n, "comparison": baseline_n}, S2_EMPTY)
    stats = info["stats"]
    aoi_ha = pi * radius * radius / 10_000
    area_ha = (stats.get("active") or 0) * aoi_ha

    past_window = _years_ago(recent_window)
    past_rgb, _ = _s2_composite(aoi, past_window, ["B2", "B3", "B4"])  # thumbnail only
    hotspot_job = lambda: _hotspot_layer(score, aoi, "fast_activity", "Fast activity hotspots", "relative change",
                                         "Broad hotspot intensity from recent NDVI/NDBI change; not a boundary.", FAST_SCALE_M)
    # Mine position is drawn first so the change hotspots sit on top of it.
    overlay, comparison = _render(
        ([lambda: _mine_layer(mine)] if is_mine else []) + [hotspot_job],
        past_rgb.visualize(**S2_RGB_VIS), recent.visualize(**S2_RGB_VIS), aoi,
        f"{PAST_LABEL}: {_window_text(past_window)}", f"Today: {_window_text(recent_window)}",
        f"Swipe between same-season Sentinel-2 composites {SWIPE_YEARS_BACK} years apart. Hotspots use the 1-year comparison; season, crop cycles and residual cloud can also change the image.",
    )
    return _result(
        analysis_type, latitude, longitude, radius,
        {**({"likely_mine_area_ha": (stats.get("mine") or 0) * aoi_ha} if is_mine else {}),
         "hotspot_source_area_ha": area_ha, "mean_ndvi_change": stats.get("ndvi_change"), "mean_ndbi_change": stats.get("ndbi_change")},
        {"status": "ok", "method": "Sentinel-2 NDVI/NDBI recent-change screen" + (" + rough mine-surface position" if is_mine else ""),
         "headline": headline + (" Blue shading marks the approximate position of mine surfaces today." if is_mine else ""),
         "recent_window": _window_text(recent_window), "comparison_window": _window_text(baseline_window),
         "scenes": {"recent": info["recent"], "comparison": info["comparison"]},
         "limitations": f"At {FAST_SCALE_M} m, crop cycles, seasonal change, bare soil, and cloud artifacts can create hotspots. They are not mapped land-change boundaries."},
        overlay,
        [{"name": "Sentinel-2 SR Harmonized", "id": S2, "version_or_period": f"recent {_window_text(recent_window)}; comparison {_window_text(baseline_window)}", "role": "coarse NDVI/NDBI change"}, {"name": "Cloud Score+", "id": CLOUD_SCORE_PLUS, "version_or_period": f"cs_cdf >= {CLOUD_SCORE_THRESHOLD}", "role": "cloud and shadow masking"}]
        + ([{"name": "ESA WorldCover", "id": WORLDCOVER, "version_or_period": "v200 (2021)", "role": "land-cover exclusions for rough mine position"}] if is_mine else []),
        started, scale_m=FAST_SCALE_M, comparison=comparison,
    )


def _water_fast(latitude: float, longitude: float, radius: int) -> dict:
    started = time.perf_counter()
    aoi = make_aoi(latitude, longitude, radius)
    recent_window, baseline_window = _s2_windows()
    bands = ["B2", "B3", "B4", "B5", "B11"]  # indices use B3/B4/B5/B11; B2 only for the swipe RGB
    recent, recent_n = _s2_composite(aoi, recent_window, bands)
    baseline, baseline_n = _s2_composite(aoi, baseline_window, bands)

    def indices(image: ee.Image) -> ee.Image:
        return ee.Image.cat([
            image.normalizedDifference(["B3", "B11"]),  # MNDWI (water)
            image.normalizedDifference(["B5", "B4"]),   # NDCI (chlorophyll)
            image.normalizedDifference(["B4", "B3"]),   # NDTI (turbidity)
        ]).rename(["mndwi", "ndci", "ndti"])

    now, then = indices(recent), indices(baseline)
    stack = ee.Image.cat([
        now.select("mndwi").gt(0).Or(then.select("mndwi").gt(0)).rename("water"),
        now.select(["ndci", "ndti"]).subtract(then.select(["ndci", "ndti"])).rename(["ndci_change", "ndti_change"]),
    ]).reproject(_grid(FAST_SCALE_M))
    water, ndci_change, ndti_change = stack.select("water"), stack.select("ndci_change"), stack.select("ndti_change")
    active = water.And(ndci_change.gt(0.06).Or(ndti_change.gt(0.07)))
    score = ndci_change.max(0).divide(0.20).min(1).add(ndti_change.max(0).divide(0.20).min(1)).divide(2).updateMask(active)

    stats_image = ee.Image.cat([active.unmask(0).rename("active"), ndci_change.updateMask(water), ndti_change.updateMask(water)])
    reduced = stats_image.reduceRegion(ee.Reducer.mean(), aoi, FAST_SCALE_M, maxPixels=1e8)
    info = _fetch({"stats": reduced}, {"recent": recent_n, "comparison": baseline_n}, S2_EMPTY)
    stats = info["stats"]
    area_ha = (stats.get("active") or 0) * pi * radius * radius / 10_000

    past_window = _years_ago(recent_window)
    past_rgb, _ = _s2_composite(aoi, past_window, ["B2", "B3", "B4"])  # thumbnail only
    overlay, comparison = _render(
        lambda: _hotspot_layer(score, aoi, "fast_water_activity", "Fast water-change hotspots", "relative optical change",
                               "Broad NDCI/NDTI change over likely water; not a water-quality boundary.", FAST_SCALE_M),
        past_rgb.visualize(**S2_RGB_VIS), recent.visualize(**S2_RGB_VIS), aoi,
        f"{PAST_LABEL}: {_window_text(past_window)}", f"Today: {_window_text(recent_window)}",
        f"Swipe between same-season Sentinel-2 composites {SWIPE_YEARS_BACK} years apart. Hotspots use the 1-year comparison; glint, water level, sediment and residual cloud can also change the image.",
    )
    return _result(
        "Water Quality Monitoring", latitude, longitude, radius,
        {"hotspot_source_area_ha": area_ha, "mean_ndci_change": stats.get("ndci_change"), "mean_ndti_change": stats.get("ndti_change")},
        {"status": "ok", "method": "Sentinel-2 short-window NDCI/NDTI change screen",
         "headline": "Relative optical-water changes are shown as broad activity hotspots.",
         "recent_window": _window_text(recent_window), "comparison_window": _window_text(baseline_window),
         "scenes": {"recent": info["recent"], "comparison": info["comparison"]},
         "limitations": "Cloud, glint, water level, sediment, and season can create optical change. A hotspot is not confirmation of pollution, a bloom, or a discharge."},
        overlay,
        [{"name": "Sentinel-2 SR Harmonized", "id": S2, "version_or_period": f"recent {_window_text(recent_window)}; comparison {_window_text(baseline_window)}", "role": "coarse optical-water change"}, {"name": "Cloud Score+", "id": CLOUD_SCORE_PLUS, "version_or_period": f"cs_cdf >= {CLOUD_SCORE_THRESHOLD}", "role": "cloud and shadow masking"}],
        started, scale_m=FAST_SCALE_M, comparison=comparison,
    )


# --------------------------------------------------------------------------- #
# FIRMS (fire) and Sentinel-5P (air)
# --------------------------------------------------------------------------- #

def _fire_fast(latitude: float, longitude: float, radius: int) -> dict:
    started = time.perf_counter()
    search_m = max(radius, FIRE_MIN_SEARCH_M)
    search = ee.Geometry.Point([longitude, latitude]).buffer(search_m)
    end = date.today() + timedelta(days=1)
    window = (end - timedelta(days=FIRE_WINDOW_DAYS), end)
    past_window = _years_ago(window)
    firms = ee.ImageCollection(FIRMS).filterBounds(search).select("confidence")
    source = firms.filterDate(window[0].isoformat(), window[1].isoformat())

    # Confidence is a pixel band, not an image property, so it is masked per
    # pixel (the old collection-level property filter dropped every image).
    confidence = source.max().reproject(_grid(FIRE_SCALE_M))
    alerts = confidence.updateMask(confidence.gte(30)).rename("conf")
    reduced = alerts.reduceRegion(ee.Reducer.max().combine(ee.Reducer.count(), sharedInputs=True), search, FIRE_SCALE_M, maxPixels=1e8)
    info = _fetch({"stats": reduced}, {"images": source.size()}, "No FIRMS thermal-alert images in this window ({images}).")
    stats = info["stats"]
    cells = int(stats.get("conf_count") or 0)

    def alert_map(collection: ee.ImageCollection) -> ee.Image:
        # Dark backdrop + search-circle outline for orientation, alerts on top.
        conf = collection.max().unmask(0).reproject(_grid(FIRE_SCALE_M))
        backdrop = ee.Image.constant(0).visualize(palette=["#1f2937"])
        ring = ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(search)]), 1, 2).visualize(palette=["#e5e7eb"])
        return backdrop.blend(conf.updateMask(conf.gte(30)).visualize(min=30, max=100, palette=HOTSPOT_PALETTE)).blend(ring)

    past = firms.filterDate(past_window[0].isoformat(), past_window[1].isoformat())
    overlay, comparison = _render(
        (lambda: _hotspot_layer(alerts.divide(100), search, "fast_fire_activity", "Fast thermal-activity hotspots", "relative thermal alert",
                                f"Broad aggregation of FIRMS alerts within {search_m / 1000:g} km; not a fire boundary.", FIRE_SCALE_M)) if cells else (lambda: None),
        alert_map(past), alert_map(source), search,
        f"{PAST_LABEL}: {_window_text(past_window)}", f"Today: {_window_text(window)}",
        f"Swipe between FIRMS thermal alerts (1 km cells, confidence 30%+) for the same {FIRE_WINDOW_DAYS} days, {SWIPE_YEARS_BACK} years apart. The circle is the {search_m / 1000:g} km search area.",
    )
    return _result(
        "Forest Fire Detection", latitude, longitude, radius,
        {"thermal_alert_cells": cells, "max_alert_confidence": stats.get("conf_max")},
        {"status": "ok", "method": "FIRMS recent thermal-alert aggregation",
         "headline": "Recent thermal activity is shown as broad alert hotspots." if cells else "No FIRMS thermal alerts (confidence 30%+) in the search area for this window.",
         "recent_window": _window_text(window), "comparison_window": "Not used: fast fire screening prioritises recent thermal alerts.",
         "scenes": {"daily_alert_images": info["images"], "search_radius_km": search_m / 1000},
         "limitations": "A FIRMS thermal alert can be fire, agricultural burning, a gas flare, or another heat source. Hotspots are not a fire perimeter."},
        overlay,
        [{"name": "NASA LANCE FIRMS", "id": FIRMS, "version_or_period": _window_text(window), "role": "coarse thermal activity"}],
        started, scale_m=FIRE_SCALE_M, comparison=comparison,
    )


def _air_fast(latitude: float, longitude: float, radius: int) -> dict:
    started = time.perf_counter()
    footprint_m = max(radius, 10_000)
    footprint = ee.Geometry.Point([longitude, latitude]).buffer(footprint_m)
    end = date.today() - timedelta(days=NO2_LAG_DAYS - 1)
    current_window = (end - timedelta(days=AIR_WINDOW_DAYS), end)
    previous_window = (end - timedelta(days=AIR_WINDOW_DAYS * 2), current_window[0])
    source = ee.ImageCollection(NO2).filterBounds(footprint).select("tropospheric_NO2_column_number_density")
    current_col = source.filterDate(current_window[0].isoformat(), current_window[1].isoformat())
    previous_col = source.filterDate(previous_window[0].isoformat(), previous_window[1].isoformat())

    columns = ee.Image.cat([current_col.median(), previous_col.median()]).multiply(1e6).rename(["now", "before"]).reproject(_grid(AIR_SCALE_M))
    change = columns.select("now").subtract(columns.select("before")).rename("no2_change")
    reduced = ee.Image.cat([columns.select("now"), change]).reduceRegion(ee.Reducer.mean(), footprint, AIR_SCALE_M, maxPixels=1e8)
    info = _fetch({"stats": reduced}, {"current": current_col.size(), "previous": previous_col.size()},
                  "Not enough Sentinel-5P NO2 products (current: {current}, previous: {previous}).")
    stats = info["stats"]

    no2_vis = {"min": 0, "max": 150, "palette": NO2_PALETTE}
    past_window = _years_ago(current_window)
    past_no2 = source.filterDate(past_window[0].isoformat(), past_window[1].isoformat()).median().multiply(1e6).reproject(_grid(AIR_SCALE_M))
    overlay, comparison = _render(
        lambda: _hotspot_layer(change.max(0).divide(50).min(1), footprint, "fast_air_activity", "Fast NO2-change hotspots", "relative positive change",
                               "Broad Sentinel-5P NO2-column change; not AQI or a source boundary.", AIR_SCALE_M),
        past_no2.visualize(**no2_vis).clip(footprint), columns.select("now").visualize(**no2_vis).clip(footprint), footprint,
        f"{PAST_LABEL}: {_window_text(past_window)}", f"Today: {_window_text(current_window)}",
        f"Swipe between median tropospheric NO2 columns (0-150 umol/m2, dark to red) for the same {AIR_WINDOW_DAYS} days, {SWIPE_YEARS_BACK} years apart. Hotspots use the previous {AIR_WINDOW_DAYS} days; weather strongly affects NO2.",
    )
    return _result(
        "Air Quality Monitoring", latitude, longitude, radius,
        {"mean_no2_column_umol_m2": stats.get("now"), "mean_no2_change_umol_m2": stats.get("no2_change")},
        {"status": "ok", "method": f"Sentinel-5P NO2 {AIR_WINDOW_DAYS}-day change screen",
         "headline": "Positive recent NO2-column change is shown as broad activity hotspots.",
         "recent_window": _window_text(current_window), "comparison_window": _window_text(previous_window),
         "scenes": {"current": info["current"], "previous": info["previous"]},
         "limitations": "Sentinel-5P measures atmospheric columns at kilometre-scale resolution. This is not ground-level AQI, a pollution-source map, or a health-risk estimate."},
        overlay,
        [{"name": "Sentinel-5P NO2", "id": NO2, "version_or_period": f"recent {_window_text(current_window)}; comparison {_window_text(previous_window)}", "role": "short-window atmospheric-column change"}],
        started, scale_m=AIR_SCALE_M, footprint_m=footprint_m, comparison=comparison,
    )


def run_fast_detection(analysis_type: str, latitude: float, longitude: float, radius: int) -> dict:
    """Run the appropriate deliberately coarse fast-screening algorithm."""
    if analysis_type == "Deforestation Detection" or analysis_type == "Mine Detection":
        return _land_fast(analysis_type, latitude, longitude, radius)
    if analysis_type == "Forest Fire Detection":
        return _fire_fast(latitude, longitude, radius)
    if analysis_type == "Air Quality Monitoring":
        return _air_fast(latitude, longitude, radius)
    if analysis_type == "Water Quality Monitoring":
        return _water_fast(latitude, longitude, radius)
    raise ValueError(f"Unknown analysis type: {analysis_type}")
