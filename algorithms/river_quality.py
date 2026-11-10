"""River monitoring at a fixed 10 m scale (Sentinel-2).

A river is usually too narrow for the 20 m water-body workflow, so this module
works only on a 10 m grid (``RIVER_SCALE_M``); no other workflow uses it.

How it works
------------
1. The user gives a search rectangle, anchor points along the river, or both.
2. For the same 60-day season now and in each earlier year, a cloud-screened
   Sentinel-2 composite is built and water is mapped on its own (NDWI on the
   10 m green/NIR bands, with an MNDWI guard). Every detected water pixel is retained. Because
   every period is re-mapped, a river that has shifted inside the window is
   still found.
3. The river is cut into short segments (slices of the window, or pieces of a
   corridor along the anchor line). Each segment is compared with the other
   segments now, and with itself in earlier years.
4. Turbidity (NDTI), chlorophyll (NDCI) and a suspended-sediment proxy (red
   reflectance) are averaged over each segment's water pixels only.
5. All segment and anchor sums for all periods come back in ONE request; map
   layers and the then/now swipe images are requested in parallel.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import time

import ee

from .common import (CLOUD_SCORE_PLUS, CLOUD_SCORE_THRESHOLD, fetch_png,
                     make_overlay, new_report_meta)
from .river_core import build_layout, river_periods, summarize

LOG = logging.getLogger(__name__)

S2 = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE = CLOUD_SCORE_PLUS
RIVER_SCALE_M = 10                       # the ONLY scale used by river mode
GRID = {"crs": "EPSG:4326", "scale": RIVER_SCALE_M}
BANDS = ["B2", "B3", "B4", "B5", "B8", "B11"]
WINDOW_DAYS = 60
CS_THRESHOLD = CLOUD_SCORE_THRESHOLD
SCENE_CLOUDY_MAX = 80
NDWI_WATER = 0.0                         # McFeeters NDWI (B3, B8), both native 10 m
MNDWI_GUARD = -0.2                       # B11 is 20 m, so it only vetoes clear non-water
ANCHOR_PROBE_M = 100
SWIPE_PIXELS = 640
RGB_VIS = {"bands": ["B4", "B3", "B2"], "min": 0, "max": 0.3, "gamma": 1.3}
TURBIDITY_PALETTE = ["#1e3a8a", "#22d3ee", "#facc15", "#b45309"]
CHANGE_PALETTE = ["#2166ac", "#f7f7f7", "#b2182b"]


def _index(image: ee.Image, first: str, second: str) -> ee.Image:
    """Preserve negative corrected reflectance; mask only undefined ratios."""
    a, b = image.select(first), image.select(second)
    denominator = a.add(b)
    return a.subtract(b).divide(denominator).updateMask(denominator.neq(0))


def _indicators(image: ee.Image) -> dict[str, ee.Image]:
    return {"t": _index(image, "B4", "B3"), "c": _index(image, "B5", "B4"), "r": image.select("B4")}


def _clean(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    clear = image.select("cs_cdf").gte(CS_THRESHOLD).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    return image.select(BANDS).multiply(0.0001).updateMask(clear).copyProperties(image, ["system:time_start"])


def _composite(region: ee.Geometry, period: dict) -> tuple[ee.Image, ee.Number]:
    collection = (
        ee.ImageCollection(S2).filterBounds(region)
        .filterDate(period["start"], period["end_exclusive"])
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", SCENE_CLOUDY_MAX))
        .linkCollection(ee.ImageCollection(CLOUD_SCORE), ["cs_cdf"])
        .map(_clean)
    )
    empty = ee.Image.constant([0] * len(BANDS)).rename(BANDS).updateMask(ee.Image(0))
    image = ee.Image(ee.Algorithms.If(collection.size().gt(0), collection.median(), empty))
    return image.reproject(**GRID), collection.size()


def _water(composite: ee.Image, region: ee.Geometry) -> ee.Image:
    ndwi = _index(composite, "B3", "B8")
    mndwi = _index(composite, "B3", "B11")
    raw = ndwi.gt(NDWI_WATER).And(mndwi.gt(MNDWI_GUARD)).unmask(0).reproject(**GRID)
    return raw.clip(region).rename("water").reproject(**GRID)


def _segments(layout: dict) -> tuple[ee.FeatureCollection, ee.Geometry, ee.Geometry | None]:
    window = layout["window"]
    window_rect = ee.Geometry.Rectangle([window["west"], window["south"], window["east"], window["north"]]) if window else None
    features = []
    if layout["pieces"]:
        covered = None
        for piece in layout["pieces"]:
            corridor = ee.Geometry.LineString(piece["line"]).buffer(layout["corridor_m"] / 2, 1)
            if window_rect is not None:
                corridor = corridor.intersection(window_rect, ee.ErrorMargin(1))
            # Rounded buffer ends overlap the previous piece: cut that overlap
            # off so no pixel is counted in two segments.
            part = corridor if covered is None else corridor.difference(covered, ee.ErrorMargin(1))
            covered = corridor if covered is None else covered.union(corridor, ee.ErrorMargin(1))
            features.append(ee.Feature(part, {"id": piece["id"], "start_km": piece["start_km"], "end_km": piece["end_km"]}))
        search = window_rect if window_rect is not None else covered
    else:
        for strip in layout["strips"]:
            b = strip["bounds"]
            features.append(ee.Feature(ee.Geometry.Rectangle([b["west"], b["south"], b["east"], b["north"]]),
                                       {"id": strip["id"], "start_km": strip["start_km"], "end_km": strip["end_km"]}))
        search = window_rect
    return ee.FeatureCollection(features), search, window_rect


def _thumbnail(image: ee.Image, region: ee.Geometry) -> bytes:
    url = image.getThumbURL({"region": region.bounds(1), "dimensions": SWIPE_PIXELS, "format": "png"})
    return fetch_png(url, retries=2, timeout=60)


def _feature_records(collection: ee.FeatureCollection) -> ee.List:
    """Materialise measured properties inside a dictionary payload.

    computeValue on a dictionary containing a FeatureCollection returns its
    metadata, without its features. Explicit lists of primitive dictionaries
    preserve the measured segment properties in our single batched request.
    Keep geometry on the server: clipped/differenced segments can be nested or
    empty GeometryCollections, which have no single coordinate list.
    """
    def record(item):
        feature = ee.Feature(item)
        return ee.Dictionary({"properties": feature.toDictionary()})
    return collection.toList(collection.size()).map(record)


def _segment_layer(features: ee.FeatureCollection, rows: list[dict], water: ee.Image,
                   metric: str = "turbidity") -> dict | None:
    """Show signed segment change over current water, without a change cutoff."""
    try:
        values = {str(row["id"]): row[f"{metric}_change"] for row in rows if row.get(f"{metric}_change") is not None}
        image = ee.Image().byte().paint(features, 1, 2).visualize(palette=["1f2937"])
        if values:
            lookup = ee.Dictionary(values)
            valued = features.map(lambda feature: feature.set(
                "change", lookup.get(ee.Number(feature.get("id")).format("%d"))
            )).filter(ee.Filter.notNull(["change"]))
            fill = ee.Image().float().paint(valued, "change")
            extent = max(abs(value) for value in values.values()) or 0.001
            image = fill.updateMask(water).visualize(min=-extent, max=extent, palette=CHANGE_PALETTE).blend(image)
        else:
            extent = 0.001
        label = {"turbidity": "NDTI", "chlorophyll": "NDCI", "sediment": "red reflectance"}[metric]
        legend = {"title": f"{label} change (now minus then)", "min": -extent, "max": extent, "unit": "relative signal",
                  "palette": CHANGE_PALETTE, "description": "Segment-average change; blue = decrease, red = increase. Scale adapts to this reach; tiny changes may be noise. Grey outline = no comparison value."}
        return make_overlay(image, {}, f"river_{metric}_change", f"River quality change: {label}", opacity=0.6, shown=metric == "turbidity", native_resolution_m=RIVER_SCALE_M, legend=legend)
    except Exception as exc:  # map context only; never fail the analysis
        LOG.warning("River segment layer unavailable: %s", exc)
        return None


def run_river_quality(anchors: list | None, window: dict | None, corridor_m: int = 600,
                      segment_m: int = 500, years_back: int = 5) -> dict:
    started = time.perf_counter()
    layout = build_layout(anchors, window, corridor_m, segment_m)
    periods = river_periods(years_back, WINDOW_DAYS)
    segments_fc, search, _ = _segments(layout)

    composites, waters, sizes = [], [], []
    for period in periods:
        composite, size = _composite(search, period)
        composites.append(composite)
        waters.append(_water(composite, search))
        sizes.append(size)

    area = ee.Image.pixelArea()
    bands = [area.rename("a")]
    for p, (composite, water) in enumerate(zip(composites, waters)):
        valid = composite.select("B3").mask().gt(0).unmask(0)
        bands += [
            water.multiply(area).rename(f"w{p}"),
            valid.multiply(area).rename(f"v{p}"),
        ]
        for prefix, indicator in _indicators(composite).items():
            measured = indicator.updateMask(water)
            bands += [measured.multiply(area).unmask(0).rename(f"{prefix}{p}"),
                      measured.mask().unmask(0).multiply(area).rename(f"{prefix}a{p}")]
    last = len(periods) - 1
    both_valid = composites[0].select("B3").mask().gt(0).And(composites[last].select("B3").mask().gt(0)).unmask(0)
    gained = waters[0].And(waters[last].Not()).And(both_valid)
    lost = waters[last].And(waters[0].Not()).And(both_valid)
    stable = waters[0].And(waters[last]).And(both_valid)
    bands += [gained.multiply(area).rename("gain"), lost.multiply(area).rename("loss"), stable.multiply(area).rename("stable")]
    for group, mask in (("new", gained), ("stable", stable)):
        for prefix, indicator in _indicators(composites[0]).items():
            measured = indicator.updateMask(mask)
            bands += [measured.multiply(area).unmask(0).rename(f"{group}_{prefix}"),
                      measured.mask().unmask(0).multiply(area).rename(f"{group}_{prefix}_area")]
    stack = ee.Image.cat(bands)

    reduce = {"reducer": ee.Reducer.sum(), "scale": RIVER_SCALE_M, "crs": "EPSG:4326", "tileScale": 4}
    segment_sums = stack.reduceRegions(collection=segments_fc, **reduce)
    payload = {"segments": _feature_records(segment_sums), "sizes": ee.List(sizes)}
    if layout["anchors"]:
        anchor_fc = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([lon, lat]).buffer(ANCHOR_PROBE_M), {"id": i + 1, "lat": lat, "lon": lon})
            for i, (lat, lon) in enumerate(layout["anchors"])
        ])
        anchor_sums = stack.reduceRegions(collection=anchor_fc, **reduce)
        payload["anchors"] = anchor_sums.toList(anchor_sums.size()).map(lambda f: ee.Feature(f).toDictionary())
    info = ee.Dictionary(payload).getInfo()

    scene_counts = [int(value or 0) for value in info.get("sizes", [])]
    for period, count in zip(periods, scene_counts):
        period["scenes"] = count
    if not scene_counts or not scene_counts[0]:
        raise ValueError(f"No usable Sentinel-2 scenes over this river from {periods[0]['start']} to {periods[0]['end']}.")

    segment_features = info.get("segments", [])
    anchor_props = info.get("anchors", []) if layout["anchors"] else []
    summary = summarize([f.get("properties", {}) for f in segment_features], anchor_props, periods)
    stats = {**summary["stats"], "river_length_km": layout["length_m"] / 1000}
    if not any(row["usable_now"] for row in summary["segments"]) and not stats["water_area_now_ha"]:
        status = "no_water"
    else:
        status = "ok"

    then = periods[last]
    region_bounds = search.bounds(1)
    water_legend = {"title": "River water (10 m)", "items": [
        {"label": "Water now", "color": "#1d4ed8"}, {"label": f"Water {then['label']}", "color": "#a855f7"},
        {"label": "Became water", "color": "#16a34a"}, {"label": "No longer water", "color": "#dc2626"}],
        "description": "Water is re-mapped for each period, so a shifted channel is still found."}
    change = ee.Image(0).where(gained, 1).where(lost, 2).selfMask()
    jobs = [
        lambda: _segment_layer(segments_fc, summary["segments"], waters[0], "turbidity"),
        lambda: _segment_layer(segments_fc, summary["segments"], waters[0], "chlorophyll"),
        lambda: _segment_layer(segments_fc, summary["segments"], waters[0], "sediment"),
        lambda: make_overlay(waters[0].selfMask(), {"palette": ["#1d4ed8"]}, "river_water_now", "River water now", opacity=0.5, shown=False, native_resolution_m=RIVER_SCALE_M, legend=water_legend),
        lambda: make_overlay(waters[last].selfMask(), {"palette": ["#a855f7"]}, "river_water_then", f"River water {then['label']}", opacity=0.7, shown=False, native_resolution_m=RIVER_SCALE_M),
        lambda: make_overlay(change, {"min": 1, "max": 2, "palette": ["#16a34a", "#dc2626"]}, "river_change", "Channel change (now vs then)", opacity=0.65, shown=False, native_resolution_m=RIVER_SCALE_M, legend=water_legend),
    ]

    def swipe(index: int) -> ee.Image:
        return composites[index].visualize(**RGB_VIS).blend(waters[index].selfMask().visualize(palette=["00e5ff"], opacity=0.45)).clip(region_bounds)

    with ThreadPoolExecutor(max_workers=len(jobs) + 2) as pool:
        overlay_futures = [pool.submit(job) for job in jobs]
        then_future = pool.submit(_thumbnail, swipe(last), search)
        now_future = pool.submit(_thumbnail, swipe(0), search)
        overlays = [future.result() for future in overlay_futures]
        try:
            comparison = {"before_png": then_future.result(), "after_png": now_future.result(),
                          "before_label": f"{then['label'].capitalize()}: {then['start']} to {then['end']}",
                          "after_label": f"Now: {periods[0]['start']} to {periods[0]['end']}",
                          "note": "Same season, true colour; cyan marks the water mapped in each period. The river is re-detected in each image, so a moved channel shows in its new place."}
        except Exception as exc:
            LOG.warning("River swipe images unavailable: %s", exc)
            comparison = None

    lat, lon = layout["center"]
    return {
        "analysis_type": "Water Quality Monitoring",
        "river": True,
        "inputs": {
            "latitude": lat, "longitude": lon, "radius_meters": int(layout["extent_m"] / 2),
            "river_mode": layout["mode"], "anchors": [list(point) for point in layout["anchors"]], "window": layout["window"],
            "corridor_m": corridor_m, "segment_m": segment_m, "years_back": years_back, "scale_m": RIVER_SCALE_M,
        },
        "water_body": {"status": status},
        "stats": stats,
        "segments": summary["segments"],
        "anchor_readings": summary["anchors"],
        "series": summary["series"],
        "periods": periods,
        "overlays": [layer for layer in overlays if layer],
        "temporal_comparison": comparison,
        "images": {},
        "elapsed_s": round(time.perf_counter() - started, 1),
        "meta": {**new_report_meta(), "datasets": [
            {"name": "Sentinel-2 SR Harmonized", "id": S2, "version_or_period": "; ".join(f"{p['label']}: {p['start']} to {p['end']} ({p.get('scenes', 0)} scenes)" for p in periods), "role": "10 m water mapping and river indicators"},
            {"name": "Cloud Score+", "id": CLOUD_SCORE, "version_or_period": f"cs_cdf >= {CS_THRESHOLD}", "role": "cloud and shadow masking"},
        ], "thresholds": {"scale_m": RIVER_SCALE_M, "ndwi_water": NDWI_WATER, "mndwi_guard": MNDWI_GUARD, "min_connected_pixels": 1, "anchor_probe_m": ANCHOR_PROBE_M},
            "notes": ["NDTI, NDCI and red reflectance are relative satellite indicators, not laboratory turbidity, chlorophyll or sediment concentrations.",
                      "Water is mapped separately for each period; segment comparisons follow the river wherever it is inside the search area.",
                      "All measured changes are returned, regardless of size or cloud-free fraction. Confidence guides interpretation only. No value is invented when a comparison or index is missing.",
                      "The grid is 10 m; NDCI and MNDWI still use native 20 m bands. Source scene counts are not counts of clear observations at each water pixel."]},
        "result_title": "River monitoring (10 m)",
    }
