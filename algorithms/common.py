"""Shared helpers for the Earth Engine algorithms."""

from __future__ import annotations

from datetime import date, datetime, timezone
from functools import lru_cache
from io import BytesIO
import logging
import time
import uuid

import ee
from PIL import Image
import requests

THUMB_PIXELS = 900
LOG = logging.getLogger(__name__)

# Shared Sentinel-2 pixel-level cloud/shadow screening settings.
CLOUD_SCORE_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CLOUD_SCORE_BAND = "cs_cdf"
CLOUD_SCORE_THRESHOLD = 0.60


def mask_sentinel2_clouds(collection: ee.ImageCollection) -> ee.ImageCollection:
    """Link Cloud Score+ QA and mask pixels below the shared clear threshold.

    ``linkCollection`` matches Sentinel-2 and Cloud Score+ by their shared
    system:index. Masking the QA band itself also drops scenes without a QA
    match instead of treating missing QA as clear.
    """
    cloud_score = ee.ImageCollection(CLOUD_SCORE_PLUS)
    return collection.linkCollection(cloud_score, [CLOUD_SCORE_BAND]).map(
        lambda image: image.updateMask(
            image.select(CLOUD_SCORE_BAND).gte(CLOUD_SCORE_THRESHOLD)
        )
    )


def iso_date(value: date | datetime | str) -> str:
    return value.isoformat()[:10] if not isinstance(value, str) else value[:10]


def shift_years(value: date, years: int) -> date:
    """Calendar shift that preserves leap-day intent without invalid dates."""
    try:
        return value.replace(year=value.year - years)
    except ValueError:  # 29 February -> 28 February in a non-leap target year
        return value.replace(year=value.year - years, day=28)


def month_starts(start: date, end: date) -> list[str]:
    cursor = start.replace(day=1)
    result = []
    while cursor < end:
        result.append(cursor.isoformat()[:7])
        cursor = cursor.replace(year=cursor.year + (cursor.month == 12), month=1 if cursor.month == 12 else cursor.month + 1)
    return result


@lru_cache(maxsize=16)
def collection_limits(collection_id: str) -> dict[str, str | None]:
    """One metadata round trip per collection per process; no guessed dates."""
    collection = ee.ImageCollection(collection_id)
    try:
        # Aggregation avoids sorting very large global collections (especially
        # Sentinel-2) just to discover two scalar timestamps.
        first = ee.Date(collection.aggregate_min("system:time_start")).format("YYYY-MM-dd").getInfo()
        last = ee.Date(collection.aggregate_max("system:time_start")).format("YYYY-MM-dd").getInfo()
        return {"first": first, "last": last}
    except Exception as exc:
        return {"first": None, "last": None, "error": str(exc)}


def clamp_window(start: date, end: date, limits: dict[str, str | None]) -> tuple[date, date] | None:
    first, last = limits.get("first"), limits.get("last")
    if not first or not last:
        return None
    lower, upper = date.fromisoformat(first), date.fromisoformat(last) + __import__("datetime").timedelta(days=1)
    start, end = max(start, lower), min(end, upper)
    return (start, end) if start < end else None


def make_aoi(latitude: float, longitude: float, radius: float) -> ee.Geometry:
    """Circular AOI around the point; radius in meters."""
    if not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")
    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")
    if radius <= 0:
        raise ValueError("Radius must be greater than 0 meters.")
    return ee.Geometry.Point([longitude, latitude]).buffer(radius)


def thumb_url(image: ee.Image, aoi: ee.Geometry) -> str:
    """PNG thumbnail URL for an already-visualized (RGB) image."""
    return image.getThumbURL(
        {"region": aoi.bounds(), "dimensions": THUMB_PIXELS, "format": "png"}
    )

def make_overlay(image: ee.Image, vis_params: dict, layer_id: str, name: str, *, opacity: float = 1.0, shown: bool = True, native_resolution_m: float, legend: dict | None = None) -> dict | None:
    """Create plain serialisable EE tile metadata without failing analysis."""
    try:
        tile_url = image.getMapId(vis_params)["tile_fetcher"].url_format
        return {"id": layer_id, "name": name, "tile_url": tile_url, "opacity": opacity, "shown": shown, "native_resolution_m": native_resolution_m, "legend": legend, "created_utc": datetime.now(timezone.utc).isoformat()}
    except Exception as exc:
        LOG.warning("Could not create map overlay %s: %s", layer_id, exc)
        return None


def fetch_png(url: str, retries: int = 3, timeout: int = 60) -> bytes:
    """Fetch and validate a thumbnail, surfacing EE error bodies when useful."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            if response.status_code >= 400:
                excerpt = response.text[:500].replace("\n", " ")
                raise requests.HTTPError(f"thumbnail HTTP {response.status_code}: {excerpt}")
            response.raise_for_status()
            payload = response.content
            with Image.open(BytesIO(payload)) as image:
                image.verify()
            return payload
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"Unable to fetch valid PNG thumbnail after {retries} attempts: {last_error}")


def new_report_meta() -> dict:
    return {
        "report_id": uuid.uuid4().hex[:8].upper(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
