"""Sentinel-5P column monitoring with site-relative, seasonal interpretation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from typing import Any

import ee

from .common import clamp_window, collection_limits, make_aoi, make_overlay, month_starts, new_report_meta, shift_years, thumb_url, fetch_png
from .stats_utils import anomaly, trend_from_monthly

MIN_DAYS_7D, MIN_DAYS_30D, MIN_DAYS_90D = 3, 8, 15
MIN_COVERAGE = 30
SCALE = 1113.2

GASES: dict[str, dict[str, Any]] = {
    "NO2": {"collection": "COPERNICUS/S5P/OFFL/L3_NO2", "band": "tropospheric_NO2_column_number_density", "unit": "umol/m2", "factor": 1e6, "window": 30, "footprint": 10_000, "note": "A short-lived local-source tracer, but wind and mixing affect columns."},
    "SO2": {"collection": "COPERNICUS/S5P/OFFL/L3_SO2", "band": "SO2_column_number_density", "unit": "DU", "factor": 1 / 4.4615e-4, "window": 90, "footprint": 10_000, "note": "A noisy column; negative retrievals are expected in clean areas."},
    "CO": {"collection": "COPERNICUS/S5P/OFFL/L3_CO", "band": "CO_column_number_density", "unit": "mmol/m2", "factor": 1e3, "window": 30, "footprint": 25_000, "note": "A regional, long-lived gas; use the ring difference for local context."},
    "CH4": {"collection": "COPERNICUS/S5P/OFFL/L3_CH4", "band": "CH4_column_volume_mixing_ratio_dry_air_bias_corrected", "fallback_band": "CH4_column_volume_mixing_ratio_dry_air", "unit": "ppb", "factor": 1, "window": 90, "footprint": 25_000, "note": "Raw methane changes include the global rise; local interpretation uses ring enhancement."},
    "HCHO": {"collection": "COPERNICUS/S5P/OFFL/L3_HCHO", "band": "tropospheric_HCHO_column_number_density", "unit": "umol/m2", "factor": 1e6, "window": 30, "footprint": 10_000, "note": "Compare only with the same season because vegetation and temperature matter."},
}
DISPLAY_LIMITS = {"NO2": (0.0, 500.0), "SO2": (0.0, 1.2), "CO": (0.0, 50.0), "CH4": (1650.0, 1950.0), "HCHO": (0.0, 10.0)}
# Blue denotes lower retrieved satellite columns and red denotes higher ones.
# The colours are deliberately not an AQI scale: Sentinel-5P measures columns,
# rather than the ground-level concentrations used by public-health standards.
PALETTE = ["#001a70", "#00a6ff", "#31c48d", "#facc15", "#fb923c", "#dc2626"]
AIR_LAYER_OPACITY = 0.52


def _geometry(latitude: float, longitude: float, radius: int, config: dict) -> tuple[ee.Geometry, ee.Geometry]:
    point = ee.Geometry.Point([longitude, latitude])
    footprint = point.buffer(max(radius, config["footprint"]))
    ring = point.buffer(60_000).difference(point.buffer(30_000), 1)
    return footprint, ring


def _available_band(config: dict) -> str:
    bands = ee.ImageCollection(config["collection"]).first().bandNames().getInfo()
    if config["band"] in bands:
        return config["band"]
    fallback = config.get("fallback_band")
    if fallback in bands:
        return fallback
    raise ValueError(f"Neither expected Sentinel-5P band exists: {config['band']}")


def _clean(image: ee.Image, band: str, gas: str) -> ee.Image:
    source = image.select(band)
    # Only physically implausible negative columns are discarded.  Retrieval
    # noise around zero is deliberately retained.
    if gas != "CH4":
        source = source.updateMask(source.gte(-0.001))
    else:
        source = source.updateMask(source.gte(1600).And(source.lte(2100)))
    return source.rename("value").copyProperties(image, ["system:time_start"])


def _window_feature(collection: ee.ImageCollection, start: str, end: str, footprint: ee.Geometry, ring: ee.Geometry, minimum: int) -> ee.Feature:
    selected = collection.filterDate(start, end)
    image = selected.median()
    reducer = ee.Reducer.median().combine(ee.Reducer.mean(), "", True).combine(ee.Reducer.stdDev(), "", True).combine(ee.Reducer.percentile([10, 90]), "", True).combine(ee.Reducer.count(), "", True)
    foot = image.reduceRegion(reducer, footprint, SCALE, maxPixels=1e9, tileScale=2)
    background = image.reduceRegion(reducer, ring, SCALE, maxPixels=1e9, tileScale=2)
    # S5P usually has one L3 image per day.  Distinct dates prevent overlapping
    # orbit images from being double-counted in the observation count.
    days = selected.aggregate_array("system:time_start").map(lambda ms: ee.Date(ms).format("YYYY-MM-dd")).distinct().size()
    count = ee.Number(foot.get("value_count"))
    coverage = ee.Number(ee.Algorithms.If(count, count.divide(footprint.area(1).divide(SCALE * SCALE)).multiply(100), 0))
    enough = days.gte(minimum).And(coverage.gte(MIN_COVERAGE))
    value = ee.Algorithms.If(enough, foot.get("value_median"), None)
    return ee.Feature(None, {"value": value, "ring": ee.Algorithms.If(enough, background.get("value_median"), None),
                             "enhancement": ee.Algorithms.If(enough, ee.Number(foot.get("value_median")).subtract(ee.Number(background.get("value_median"))), None),
                             "n_days": days, "coverage_pct": coverage, "raw_count": count, "minimum": minimum})


def _monthly_series(collection: ee.ImageCollection, start: date, end: date, footprint: ee.Geometry, ring: ee.Geometry, minimum: int) -> list[dict]:
    months = month_starts(start, end)
    features = []
    for month in months:
        begin = date.fromisoformat(month + "-01")
        finish = (begin.replace(day=28) + timedelta(days=4)).replace(day=1)
        features.append(_window_feature(collection, begin.isoformat(), finish.isoformat(), footprint, ring, minimum).set("month", month))
    raw = ee.FeatureCollection(features).getInfo().get("features", [])
    return [{"month": feature["properties"]["month"], "value": feature["properties"].get("value"), "ring": feature["properties"].get("ring"), "enhancement": feature["properties"].get("enhancement"), "n_days": int(feature["properties"].get("n_days") or 0), "coverage_pct": feature["properties"].get("coverage_pct")} for feature in raw]


def _one_gas(gas: str, latitude: float, longitude: float, radius: int, years_back: int) -> dict:
    config = GASES[gas]
    try:
        limits = collection_limits(config["collection"])
        if not limits.get("last"):
            raise RuntimeError(limits.get("error") or "collection has no available dates")
        band = _available_band(config)
        footprint, ring = _geometry(latitude, longitude, radius, config)
        source = ee.ImageCollection(config["collection"]).select(band).map(lambda image: _clean(image, band, gas))
        end = date.fromisoformat(str(limits["last"])) + timedelta(days=1)
        begin = end - timedelta(days=config["window"])
        clamped = clamp_window(begin, end, limits)
        if not clamped:
            raise RuntimeError("No data overlaps the headline window")
        begin, end = clamped
        minimum = MIN_DAYS_90D if config["window"] == 90 else MIN_DAYS_30D
        headline = _window_feature(source, begin.isoformat(), end.isoformat(), footprint, ring, minimum).getInfo()["properties"]
        weekly_start = max(begin, end - timedelta(days=7))
        weekly = _window_feature(source, weekly_start.isoformat(), end.isoformat(), footprint, ring, MIN_DAYS_7D).getInfo()["properties"]
        record_start = max(shift_years(end, years_back), date.fromisoformat(str(limits["first"])))
        series = _monthly_series(source, record_start, end, footprint, ring, minimum)
        target = "enhancement" if gas in {"CH4", "CO"} else "value"
        # Same calendar month across prior complete years is the seasonal normal.
        baseline = [row.get(target) for row in series if row["month"][5:7] == begin.strftime("%m") and row["month"][:4] != begin.strftime("%Y")]
        value = headline.get("value")
        factor = config["factor"]
        def converted(item): return None if item is None else float(item) * factor
        base = anomaly(converted(headline.get(target)), [converted(item) for item in baseline])
        trend = trend_from_monthly([{**row, target: converted(row.get(target))} for row in series], target)
        reason = None
        if value is None:
            reason = f"{int(headline.get('n_days') or 0)} valid days (needs {minimum}); likely cloud cover or retrieval gap"
        vis_min, vis_max = DISPLAY_LIMITS[gas]
        legend = {
            "title": f"{gas} satellite column",
            "min": vis_min,
            "max": vis_max,
            "unit": config["unit"],
            "palette": PALETTE,
            "description": "Blue = lower column • red = higher column. This is not a ground-level AQI scale.",
        }
        # Lazy, clipped tile recipes: these don't alter the already-calculated metrics.
        current = source.filterDate(begin.isoformat(), end.isoformat()).median().multiply(factor).clip(footprint)
        overlays = [make_overlay(current, {"min": vis_min, "max": vis_max, "palette": PALETTE}, f"{gas.lower()}_now", f"{gas} current window", opacity=AIR_LAYER_OPACITY, shown=False, native_resolution_m=1113, legend=legend)]
        if years_back:
            then_end, then_begin = shift_years(end, years_back), shift_years(begin, years_back)
            then = source.filterDate(then_begin.isoformat(), then_end.isoformat()).median().multiply(factor).clip(footprint)
            overlays.append(make_overlay(then, {"min": vis_min, "max": vis_max, "palette": PALETTE}, f"{gas.lower()}_then", f"{gas} {years_back} year comparison", opacity=AIR_LAYER_OPACITY, shown=False, native_resolution_m=1113))
        return {"status": "ok" if value is not None else "insufficient_data", "unit": config["unit"], "source_band": band,
                "headline_window": f"{begin.isoformat()} to {(end - timedelta(days=1)).isoformat()}", "value": converted(value), "value_7d": converted(weekly.get("value")), "ring_value": converted(headline.get("ring")), "enhancement": converted(headline.get("enhancement")), "n_valid_days": int(headline.get("n_days") or 0), "coverage_pct": headline.get("coverage_pct"), "baseline": {"median": base["median"], "sigma": base["sigma"], "years_used": sorted({row["month"][:4] for row in series if row["month"][5:7] == begin.strftime("%m") and row.get(target) is not None})}, "z": base["z"], "percentile_vs_baseline": base["percentile"], "national_percentile": None, "anomaly_status": base["status"], "trend": trend, "series": [{**row, "value": converted(row.get("value")), "ring": converted(row.get("ring")), "enhancement": converted(row.get("enhancement"))} for row in series], "overlays": [item for item in overlays if item], "error": reason, "note": config["note"]}
    except Exception as exc:
        return {"status": "unavailable", "unit": config["unit"], "value": None, "value_7d": None, "ring_value": None, "enhancement": None, "n_valid_days": 0, "coverage_pct": None, "baseline": {"median": None, "sigma": None, "years_used": []}, "z": None, "percentile_vs_baseline": None, "national_percentile": None, "anomaly_status": "insufficient_history", "trend": None, "series": [], "overlays": [], "error": str(exc), "note": config["note"]}


def run_air_quality(latitude: float, longitude: float, radius: int, gases: tuple[str, ...] = ("NO2", "SO2", "CO", "CH4", "HCHO"), years_back: int = 5) -> dict:
    if not 0 <= years_back <= 5:
        raise ValueError("years_back must be between 0 and 5")
    unknown = set(gases) - set(GASES)
    if unknown:
        raise ValueError(f"Unknown gases: {', '.join(sorted(unknown))}")
    make_aoi(latitude, longitude, radius)
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=min(5, len(gases))) as pool:
        jobs = {pool.submit(_one_gas, gas, latitude, longitude, radius, years_back): gas for gas in gases}
        for job in as_completed(jobs):
            results[jobs[job]] = job.result()
    limits = {gas: collection_limits(GASES[gas]["collection"]) for gas in gases}
    ordered_results = {gas: results[gas] for gas in gases}
    overlays = [layer for details in ordered_results.values() for layer in details.get("overlays", [])]
    return {"analysis_type": "Air Quality Monitoring", "inputs": {"latitude": latitude, "longitude": longitude, "radius_meters": radius, "footprint_m": {gas: GASES[gas]["footprint"] for gas in gases}}, "meta": {**new_report_meta(), "datasets": [{"name": f"Sentinel-5P {gas}", "id": GASES[gas]["collection"], "role": "atmospheric column"} for gas in gases], "data_limits": limits, "notes": ["Air quality is measured at about 3.5 to 7 km resolution; values describe the surrounding area, not the exact point.", "Satellite columns are not directly comparable to ground-level air standards."]}, "gases": ordered_results, "images": {}, "overlays": overlays, "result_title": "Air quality monitoring"}


def render_air_comparison(latitude: float, longitude: float, radius: int, gas: str, years_back: int) -> dict:
    """Explicit, on-demand thumbnail rendering; analysis/slider state stays EE-free."""
    config, limits = GASES[gas], collection_limits(GASES[gas]["collection"])
    band = _available_band(config); end = date.fromisoformat(str(limits["last"])) + timedelta(days=1)
    start = end - timedelta(days=config["window"]); old_end = shift_years(end, years_back); old_start = old_end - timedelta(days=config["window"])
    footprint, _ = _geometry(latitude, longitude, radius, config)
    def visual(start_date, end_date):
        image = ee.ImageCollection(config["collection"]).filterDate(start_date.isoformat(), end_date.isoformat()).select(band).median()
        return image.visualize(min=0 if gas != "CH4" else 1600, max=0.0005 if gas != "CH4" else 2100, palette=["001a70", "00c8ff", "ffff00", "ff3300"])
    now, then = visual(start, end), visual(old_start, old_end)
    delta = ee.ImageCollection(config["collection"]).filterDate(start.isoformat(), end.isoformat()).select(band).median().subtract(ee.ImageCollection(config["collection"]).filterDate(old_start.isoformat(), old_end.isoformat()).select(band).median())
    images = []
    for image in (then, now, delta.visualize(min=-0.0002, max=0.0002, palette=["0000ff", "ffffff", "ff0000"])):
        url = thumb_url(image, footprint); images.append((url, fetch_png(url)))
    return {"then_window": f"{old_start} to {old_end - timedelta(days=1)}", "now_window": f"{start} to {end - timedelta(days=1)}", "then_url": images[0][0], "then_png": images[0][1], "now_url": images[1][0], "now_png": images[1][1], "difference_url": images[2][0], "difference_png": images[2][1]}
