"""Submit-only, policy-conscious helpers for Nominatim place search."""
from __future__ import annotations

import os
import re
import threading
import time

import requests

try:  # Keep this module usable by the plain offline test runner too.
    import streamlit as st
except ImportError:  # pragma: no cover - Streamlit is an application dependency
    st = None


_LOCK = threading.Lock()
_LAST_REQUEST_MONOTONIC = 0.0
USER_AGENT = os.getenv(
    "GEOCODER_USER_AGENT",
    "SanrakshanAI/0.1 (student project; contact via project repository)",
)
_COORDINATE = re.compile(r"^([+-]?\d+(?:\.\d+)?)([NSEW]?)$")


def parse_latlon(text: str) -> tuple[float, float] | None:
    """Parse *latitude, longitude* only; longitude-first input is not guessed."""
    cleaned = (text or "").strip().upper().replace("°", "")
    parts = [part for part in re.split(r"\s*,\s*|\s+", cleaned) if part]
    if len(parts) != 2:
        return None

    def parse_part(value: str, allowed: str) -> float:
        match = _COORDINATE.fullmatch(value)
        if not match or (match.group(2) and match.group(2) not in allowed):
            raise ValueError("invalid coordinate")
        number = float(match.group(1))
        direction = match.group(2)
        if direction in {"S", "W"}:
            return -abs(number)
        if direction in {"N", "E"}:
            return abs(number)
        return number

    try:
        latitude = parse_part(parts[0], "NS")
        longitude = parse_part(parts[1], "EW")
    except ValueError:
        return None
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return None
    return round(latitude, 6), round(longitude, 6)


def _wait_for_rate_limit() -> None:
    """Enforce Nominatim's one-request-per-second process-wide policy."""
    global _LAST_REQUEST_MONOTONIC
    with _LOCK:
        delay = 1.0 - (time.monotonic() - _LAST_REQUEST_MONOTONIC)
        if delay > 0:
            time.sleep(delay)
        _LAST_REQUEST_MONOTONIC = time.monotonic()


def _query_nominatim(query: str, limit: int, prefer_india: bool) -> tuple[list[dict], str | None]:
    _wait_for_rate_limit()
    try:
        params = {"q": query, "format": "jsonv2", "limit": limit, "addressdetails": 0}
        if prefer_india:
            params["countrycodes"] = "in"
        response = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=(5, 10),
        )
        response.raise_for_status()
        rows = response.json()
        return [
            {"display_name": str(row["display_name"]), "lat": float(row["lat"]), "lon": float(row["lon"])}
            for row in rows
        ], None
    except (requests.RequestException, TypeError, ValueError, KeyError) as exc:
        return [], f"Place search unavailable: {exc}"


if st is not None:
    _cached_query = st.cache_data(ttl=86_400, show_spinner=False)(_query_nominatim)
else:  # pragma: no cover
    _cached_query = _query_nominatim


def geocode(query: str, limit: int = 5, prefer_india: bool = False) -> tuple[list[dict], str | None]:
    """Look up a submitted query, never raising an HTTP error into the UI."""
    cleaned = (query or "").strip()
    if not 3 <= len(cleaned) <= 200:
        return [], "Enter between 3 and 200 characters."
    return _cached_query(cleaned, min(5, max(1, int(limit))), bool(prefer_india))
