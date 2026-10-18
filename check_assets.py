"""Verify the Earth Engine assets used by SanrakshanAI.

Run with ``python check_assets.py`` before enabling the optional screening
features.  This intentionally makes real server calls rather than only
constructing lazy Earth Engine objects.
"""

from __future__ import annotations

import ee


PROJECT = "harm-assessment-system"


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
    print(f"Connected to Earth Engine project: {PROJECT}")

    checks = [
        check("Sentinel-2 SR Harmonized", lambda: ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").limit(1).size().getInfo()),
        check("Hansen Global Forest Change 2023 v1.11", lambda: ee.Image("UMD/hansen/global_forest_change_2023_v1_11").bandNames().getInfo()),
        check("ESA WorldCover v100", lambda: ee.ImageCollection("ESA/WorldCover/v100").first().bandNames().getInfo()),
        check("WDPA polygons", lambda: ee.FeatureCollection("WCMC/WDPA/current/polygons").limit(1).size().getInfo()),
        check("Global Surface Water max_extent", lambda: ee.Image("JRC/GSW1_4/GlobalSurfaceWater").bandNames().getInfo()),
        check("FIRMS", lambda: ee.ImageCollection("FIRMS").limit(1).size().getInfo()),
    ]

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
