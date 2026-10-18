"""Shared helpers for the Earth Engine algorithms."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import time
import uuid

import ee
from PIL import Image
import requests

THUMB_PIXELS = 900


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
