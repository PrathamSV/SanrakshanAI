"""Conservative, satellite-layer screening helpers (not legal determinations)."""

from __future__ import annotations

import json
from typing import Any

import ee


# Values observed by check_assets.py on 2026-09-30.  The deployed WDPA schema
# has REALM rather than the formerly documented MARINE field.
ACTIVE_WDPA_STATUSES = ("Designated", "Inscribed")
WDPA_PROPERTIES = ("NAME", "DESIG_ENG", "IUCN_CAT", "STATUS", "STATUS_YR")


def _polygon_coordinates(geometry: dict[str, Any]) -> int:
    """Validate WGS84 coordinates and return their vertex count."""
    coordinates = geometry.get("coordinates")
    if geometry.get("type") not in {"Polygon", "MultiPolygon"} or not isinstance(coordinates, list):
        return 0
    count = 0
    def walk(value: Any) -> None:
        nonlocal count
        if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            lon, lat = value
            if not -180 <= lon <= 180 or not -90 <= lat <= 90:
                raise ValueError("Coordinates are outside WGS84 longitude/latitude bounds; this file is probably in a projected CRS.")
            count += 1
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(coordinates)
    return count


def _rings(geometry: dict[str, Any]) -> list[list[list[float]]]:
    coordinates = geometry.get("coordinates", [])
    if geometry.get("type") == "Polygon":
        return coordinates
    return [ring for polygon in coordinates for ring in polygon]


def _segments_intersect(a, b, c, d) -> bool:
    """Small planar guard against a bow-tie lease polygon; exact GIS repair is out of scope."""
    def orientation(p, q, r):
        value = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return (value > 0) - (value < 0)
    first, second = orientation(a, b, c), orientation(a, b, d)
    third, fourth = orientation(c, d, a), orientation(c, d, b)
    return first != second and third != fourth


def _validate_polygon_shape(geometry: dict[str, Any]) -> None:
    for ring in _rings(geometry):
        if not isinstance(ring, list) or len(ring) < 4:
            raise ValueError("Lease polygon rings need at least three distinct vertices and a closing coordinate.")
        if ring[0] != ring[-1]:
            raise ValueError("Lease polygon rings must be closed.")
        distinct = {(point[0], point[1]) for point in ring[:-1] if isinstance(point, (list, tuple)) and len(point) == 2}
        if len(distinct) < 3:
            raise ValueError("Lease polygon has fewer than three distinct vertices.")
        edges = list(zip(ring, ring[1:]))
        for index, (a, b) in enumerate(edges):
            for other_index, (c, d) in enumerate(edges[index + 1:], index + 1):
                if other_index in {index + 1, len(edges) - 1} and index == 0:
                    continue
                if other_index == index + 1:
                    continue
                if _segments_intersect(a, b, c, d):
                    raise ValueError("Lease polygon is self-intersecting; repair it before using it.")


def parse_lease_geojson(raw_bytes: bytes) -> dict:
    """Return a safe WGS84 polygon FeatureCollection for an uploaded lease."""
    if len(raw_bytes) > 1_000_000:
        raise ValueError("Lease GeoJSON must be 1 MB or smaller.")
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Lease file is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Lease GeoJSON must be a JSON object.")
    crs = data.get("crs")
    if crs:
        crs_text = json.dumps(crs).upper()
        if "EPSG:4326" not in crs_text and "CRS84" not in crs_text:
            raise ValueError("Lease file declares a non-WGS84 CRS and is probably in a projected CRS.")
    items = data.get("features", []) if data.get("type") == "FeatureCollection" else [data]
    polygons: list[dict] = []
    vertices = 0
    for item in items:
        geometry = item.get("geometry") if item.get("type") == "Feature" else item
        if isinstance(geometry, dict) and geometry.get("type") in {"Polygon", "MultiPolygon"}:
            vertices += _polygon_coordinates(geometry)
            _validate_polygon_shape(geometry)
            polygons.append(geometry)
    if not polygons:
        raise ValueError("Lease GeoJSON contains no Polygon or MultiPolygon geometry.")
    if vertices > 20_000:
        raise ValueError("Lease GeoJSON has more than 20,000 vertices; simplify it before upload.")
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": g} for g in polygons]}


def build_verdict(checks: list[dict]) -> dict:
    protected = next((c for c in checks if c["id"] == "protected_area" and c["area_ha"] > 0), None)
    outside = next((c for c in checks if c["id"] == "outside_lease" and c["area_ha"] > 0), None)
    if protected or outside:
        reasons = []
        if protected: reasons.append("Potential violation flag: detected area overlaps an in-force protected area.")
        if outside: reasons.append("Potential violation flag: detected area is outside the supplied boundary.")
        return {"verdict": "FLAGGED", "reasons": reasons}
    review = [c for c in checks if c["id"] in {"water_buffer", "forest"} and c["area_ha"] > 0]
    if review:
        return {"verdict": "REVIEW", "reasons": [f"Screened overlap found: {c.get('label', c['id'])}." for c in review]}
    return {"verdict": "NO_OVERLAP_FOUND", "reasons": ["No overlap found in the screened layers."]}


def _empty(error: str | None = None) -> dict:
    return {"status": "unavailable" if error else "skipped", "verdict": None, "reasons": [], "checks": [], "protected_areas": [], "lease": {"provided": False, "outside_ha": None, "warning": None}, "water_buffer_m": None, "datasets": [], "error": error}


def run_legality_check(aoi: ee.Geometry, detected: ee.Image, hazard: str,
                       water_buffer_m: int = 100, lease_geojson: dict | None = None,
                       scale: int = 20) -> dict:
    """Screen a binary detection mask against authoritative public layers.

    This catches all screening-stage EE errors so a detection result remains useful.
    """
    if hazard not in {"mining", "deforestation", "fire"}:
        return _empty(f"Unsupported screening hazard: {hazard}")
    try:
        detected = detected.rename("detected").unmask(0).byte()
        wdpa = (ee.FeatureCollection("WCMC/WDPA/current/polygons").filterBounds(aoi)
                .filter(ee.Filter.inList("STATUS", list(ACTIVE_WDPA_STATUSES)))
                .filter(ee.Filter.neq("REALM", "Marine")))
        protected = ee.Image(0).byte().paint(wdpa, 1).unmask(0).rename("protected")
        water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("max_extent").unmask(0)
        water_buffer = water.focalMax(radius=water_buffer_m, kernelType="circle", units="meters").gt(0).rename("water")
        forest = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("treecover2000").gt(30).unmask(0).rename("forest")
        layers = [detected, detected.And(protected).rename("protected_area"), detected.And(water_buffer).rename("water_buffer"), detected.And(forest).rename("forest")]
        lease_warning = None
        provided = lease_geojson is not None and hazard != "fire"
        if provided:
            lease = ee.Geometry(lease_geojson, proj=None, geodesic=False).dissolve(maxError=1)
            if not bool(lease.intersects(aoi, maxError=1).getInfo()):
                lease_warning = "Uploaded boundary does not overlap the analysed area; check coordinates."
            outside = detected.And(ee.Image.constant(1).clip(lease).unmask(0).Not()).rename("outside_lease")
            layers.append(outside)
        sums = ee.Image.cat(layers).multiply(ee.Image.pixelArea()).reduceRegion(
            reducer=ee.Reducer.sum(), geometry=aoi, scale=scale, maxPixels=1e9, tileScale=4).getInfo()
        detected_ha = float(sums.get("detected") or 0) / 10_000
        def check(check_id: str, label: str, note: str) -> dict:
            area = float(sums.get(check_id) or 0) / 10_000
            return {"id": check_id, "label": label, "area_ha": area,
                    "share_of_detected_pct": (area / detected_ha * 100) if detected_ha else None,
                    "flagged": area > 0, "note": note}
        checks = [
            check("protected_area", "Protected-area overlap", "WDPA in-force terrestrial/coastal designations only."),
            check("water_buffer", "Water-body screening buffer", f"{water_buffer_m} m configurable screening distance, not a statutory setback. Max extent includes monsoon-only water."),
            check("forest", "Forest-cover overlap", "Hansen tree cover >30% in 2000; not present-day forest status or a legal forest boundary."),
        ]
        if provided:
            checks.append(check("outside_lease", "Outside supplied boundary", "Potentially outside supplied boundary; requires field and records verification."))
        verdict = build_verdict(checks)
        raw_features = wdpa.select(list(WDPA_PROPERTIES), retainGeometry=False).limit(20).getInfo().get("features", [])
        areas = [{"name": f.get("properties", {}).get("NAME") or f.get("properties", {}).get("NAME_ENG") or "Unnamed",
                  "designation": f.get("properties", {}).get("DESIG_ENG"), "iucn_cat": f.get("properties", {}).get("IUCN_CAT"),
                  "status": f.get("properties", {}).get("STATUS"), "status_year": f.get("properties", {}).get("STATUS_YR")} for f in raw_features]
        return {"status": "ok", **verdict, "checks": checks, "protected_areas": areas,
                "lease": {"provided": provided, "outside_ha": next((c["area_ha"] for c in checks if c["id"] == "outside_lease"), None), "warning": lease_warning},
                "water_buffer_m": water_buffer_m,
                "datasets": [{"name": "Protected Planet WDPA", "id": "WCMC/WDPA/current/polygons", "note": "Non-commercial terms; active statuses verified at runtime."}, {"name": "Global Surface Water", "id": "JRC/GSW1_4/GlobalSurfaceWater", "note": "Source: EC JRC/Google"}, {"name": "Hansen Global Forest Change", "id": "UMD/hansen/global_forest_change_2025_v1_13", "note": "2000 tree-cover baseline; loss data through 2025"}], "error": None}
    except Exception as exc:
        result = _empty(str(exc))
        result["lease"] = {"provided": lease_geojson is not None and hazard != "fire", "outside_ha": None, "warning": None}
        result["water_buffer_m"] = water_buffer_m
        return result
