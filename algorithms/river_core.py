"""Pure-Python helpers for river monitoring (no Earth Engine imports).

Everything here can be tested offline: reading the user's drawn rectangle and
anchor points, cutting the river into short segments, and turning the raw
per-segment sums returned by Earth Engine into indicators, comparisons and
flags.
"""
from __future__ import annotations

from datetime import date, timedelta
from math import ceil, cos, hypot, isfinite, pi
from typing import Any, Iterable

from .stats_utils import anomaly

MAX_WINDOW_KM2 = 100.0      # 10 m pixels: 100 km2 = 1 million pixels per band
MIN_WINDOW_KM2 = 0.01
MAX_RIVER_LENGTH_M = 40_000
MAX_SEGMENTS = 40
MIN_SEGMENT_WATER_M2 = 500  # confidence guide only; never suppress a detected-water reading
MIN_VALID_FRACTION = 0.5    # confidence guide only

# Change thresholds for "rose since then" flags (relative indices, not lab units).
DELTA_TURBIDITY = 0.05
DELTA_CHLOROPHYLL = 0.05
DELTA_SEDIMENT = 0.01       # red reflectance, 0-1 scale
CHANNEL_SHIFT_MIN_HA = 0.2

INDICATORS = {
    "turbidity": ("t", "NDTI"),
    "chlorophyll": ("c", "NDCI"),
    "sediment": ("r", "red reflectance"),
}


# --------------------------------------------------------------------------- #
# Inputs: drawn rectangle and anchor points
# --------------------------------------------------------------------------- #

def _local_xy(lat0: float, lon0: float):
    """Equirectangular metres around a centre point; fine for tens of kilometres."""
    kx, ky = 111_320 * cos(lat0 * pi / 180), 110_574

    def to_xy(lat: float, lon: float) -> tuple[float, float]:
        return (lon - lon0) * kx, (lat - lat0) * ky

    def to_latlon(x: float, y: float) -> tuple[float, float]:
        return lat0 + y / ky, lon0 + x / kx

    return to_xy, to_latlon


def window_size_m(window: dict) -> tuple[float, float]:
    lat0 = (window["south"] + window["north"]) / 2
    width = (window["east"] - window["west"]) * 111_320 * cos(lat0 * pi / 180)
    height = (window["north"] - window["south"]) * 110_574
    return width, height


def window_area_km2(window: dict) -> float:
    width, height = window_size_m(window)
    return width * height / 1e6


def validate_window(window: dict) -> dict:
    try:
        west, south, east, north = (float(window[key]) for key in ("west", "south", "east", "north"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The river search window needs west, south, east and north edges.") from exc
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("The river search window has invalid edges.")
    clean = {"west": west, "south": south, "east": east, "north": north}
    area = window_area_km2(clean)
    if area < MIN_WINDOW_KM2:
        raise ValueError("The river search window is too small; draw at least 100 m x 100 m.")
    if area > MAX_WINDOW_KM2:
        raise ValueError(f"The river search window is {area:.0f} km2; keep it under {MAX_WINDOW_KM2:.0f} km2 for 10 m analysis.")
    return clean


def validate_anchors(anchors: Iterable[Iterable[float]]) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for item in anchors or []:
        lat, lon = (float(value) for value in item)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"Anchor {lat}, {lon} is outside latitude/longitude bounds.")
        point = (round(lat, 6), round(lon, 6))
        if not points or points[-1] != point:
            points.append(point)
    return points


def parse_river_drawings(drawings: list[dict]) -> dict[str, Any]:
    """Read Leaflet drawings: the last rectangle/polygon is the window; points
    and line vertices, in drawing order, are anchors."""
    window = None
    anchors: list[tuple[float, float]] = []
    for item in drawings or []:
        geometry = item.get("geometry") if isinstance(item, dict) and item.get("type") == "Feature" else item
        if not isinstance(geometry, dict):
            continue
        kind, coords = geometry.get("type"), geometry.get("coordinates")
        try:
            if kind == "Polygon" and coords:
                ring = coords[0]
                lons, lats = [float(p[0]) for p in ring], [float(p[1]) for p in ring]
                window = {"west": min(lons), "south": min(lats), "east": max(lons), "north": max(lats)}
            elif kind == "Point" and coords:
                anchors.append((float(coords[1]), float(coords[0])))
            elif kind == "LineString" and coords:
                anchors.extend((float(p[1]), float(p[0])) for p in coords)
        except (TypeError, ValueError, IndexError):
            continue
    return {"window": window, "anchors": validate_anchors(anchors)}


def polyline_length_m(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    to_xy, _ = _local_xy(points[0][0], points[0][1])
    xy = [to_xy(lat, lon) for lat, lon in points]
    return sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(xy, xy[1:]))


def split_polyline(points: list[tuple[float, float]], segment_m: float) -> list[dict]:
    """Cut the anchor line into consecutive pieces of about ``segment_m``."""
    to_xy, to_latlon = _local_xy(points[0][0], points[0][1])
    xy = [to_xy(lat, lon) for lat, lon in points]
    cumulative = [0.0]
    for a, b in zip(xy, xy[1:]):
        cumulative.append(cumulative[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    total = cumulative[-1]
    count = min(MAX_SEGMENTS, max(1, ceil(total / max(segment_m, 1))))
    step = total / count

    def at(distance: float) -> tuple[float, float]:
        for index in range(1, len(cumulative)):
            if distance <= cumulative[index] or index == len(cumulative) - 1:
                span = cumulative[index] - cumulative[index - 1] or 1.0
                f = min(1.0, max(0.0, (distance - cumulative[index - 1]) / span))
                a, b = xy[index - 1], xy[index]
                return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
        return xy[-1]

    pieces = []
    for i in range(count):
        start, end = i * step, (i + 1) * step
        inner = [xy[k] for k in range(len(xy)) if start < cumulative[k] < end]
        path = [at(start)] + inner + [at(end)]
        pieces.append({
            "id": i + 1, "start_km": round(start / 1000, 3), "end_km": round(end / 1000, 3),
            "line": [[round(lon, 7), round(lat, 7)] for lat, lon in (to_latlon(x, y) for x, y in path)],
        })
    return pieces


def window_strips(window: dict, segment_m: float) -> list[dict]:
    """Slice the window across its long side; each slice is one river segment."""
    width, height = window_size_m(window)
    along_x = width >= height
    long_side = width if along_x else height
    count = min(MAX_SEGMENTS, max(1, ceil(long_side / max(segment_m, 1))))
    strips = []
    for i in range(count):
        f0, f1 = i / count, (i + 1) / count
        if along_x:
            west = window["west"] + f0 * (window["east"] - window["west"])
            east = window["west"] + f1 * (window["east"] - window["west"])
            bounds = {"west": west, "south": window["south"], "east": east, "north": window["north"]}
        else:
            south = window["south"] + f0 * (window["north"] - window["south"])
            north = window["south"] + f1 * (window["north"] - window["south"])
            bounds = {"west": window["west"], "south": south, "east": window["east"], "north": north}
        strips.append({"id": i + 1, "start_km": round(f0 * long_side / 1000, 3), "end_km": round(f1 * long_side / 1000, 3), "bounds": bounds})
    return strips


def build_layout(anchors: list | None, window: dict | None, corridor_m: float, segment_m: float) -> dict:
    """Decide how the river is cut into segments and where water is searched.

    * window only: water is mapped anywhere in the window; segments are slices
      across the window's long side.
    * anchors (2+): segments follow the anchor line, each a corridor piece of
      ``corridor_m`` total width; clipped to the window when one is drawn.
    * window + one anchor: window slices, plus a reading at the anchor.
    """
    points = validate_anchors(anchors or [])
    clean_window = validate_window(window) if window else None
    if not clean_window and len(points) < 2:
        raise ValueError("Draw a search rectangle around the river, or add at least two anchor points along it.")
    if not 100 <= corridor_m <= 5_000:
        raise ValueError("Corridor width must be between 100 and 5,000 m.")
    if not 100 <= segment_m <= 5_000:
        raise ValueError("Segment length must be between 100 and 5,000 m.")
    layout: dict[str, Any] = {"anchors": points, "window": clean_window, "corridor_m": corridor_m, "segment_m": segment_m}
    if len(points) >= 2:
        length = polyline_length_m(points)
        if length > MAX_RIVER_LENGTH_M:
            raise ValueError(f"The anchor line is {length / 1000:.1f} km; keep it under {MAX_RIVER_LENGTH_M / 1000:.0f} km.")
        if length < 50:
            raise ValueError("Anchor points are too close together to define a river line.")
        layout.update(mode="anchors+window" if clean_window else "anchors", pieces=split_polyline(points, segment_m), strips=[], length_m=length)
    else:
        width, height = window_size_m(clean_window)
        layout.update(mode="window", pieces=[], strips=window_strips(clean_window, segment_m), length_m=max(width, height))
    if clean_window:
        lat = (clean_window["south"] + clean_window["north"]) / 2
        lon = (clean_window["west"] + clean_window["east"]) / 2
        width, height = window_size_m(clean_window)
        extent = max(width, height)
    else:
        lats, lons = [p[0] for p in points], [p[1] for p in points]
        lat, lon = (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2
        extent = layout["length_m"] + corridor_m
    layout.update(center=(round(lat, 6), round(lon, 6)), extent_m=extent)
    return layout


def river_periods(years_back: int, window_days: int = 60, today: date | None = None) -> list[dict]:
    """Same calendar window this year and each earlier year (index 0 = now).

    Using the same season every year keeps monsoon/dry-season differences out
    of the comparison; each period's water is mapped on its own, so a river
    that has moved is still found.
    """
    if not 1 <= int(years_back) <= 5:
        raise ValueError("River history must be between 1 and 5 years.")
    end = (today or date.today()) + timedelta(days=1)
    start = end - timedelta(days=window_days)
    periods = []
    for k in range(int(years_back) + 1):
        s, e = _shift_years(start, k), _shift_years(end, k)
        periods.append({"index": k, "start": s.isoformat(), "end": (e - timedelta(days=1)).isoformat(), "end_exclusive": e.isoformat(),
                        "label": "now" if k == 0 else f"{k} year{'s' if k > 1 else ''} ago"})
    return periods


def _shift_years(value: date, years: int) -> date:
    try:
        return value.replace(year=value.year - years)
    except ValueError:  # 29 February
        return value.replace(year=value.year - years, day=28)


# --------------------------------------------------------------------------- #
# Turning Earth Engine sums into readings, comparisons and flags
# --------------------------------------------------------------------------- #

def _reading(props: dict, p: int, scenes: int | None = None) -> dict:
    """Return every measurable river reading, independently of confidence."""
    area = float(props.get("a") or 0)
    water = float(props.get(f"w{p}") or 0)
    valid = float(props.get(f"v{p}") or 0)
    valid_fraction = valid / area if area else 0.0
    detected = water > 0
    reasons = []
    if detected and water < MIN_SEGMENT_WATER_M2:
        reasons.append("fewer than 5 equivalent 10 m water pixels")
    if valid_fraction < MIN_VALID_FRACTION:
        reasons.append("less than half the search segment is cloud-free")
    if scenes is None or scenes < 2:
        reasons.append("fewer than 2 source scenes or scene count unknown")
    if not detected:
        reasons.append("no detected water in this period")
    out = {"water_ha": water / 10_000, "water_pixels": water / 100,
           "valid_fraction": valid_fraction, "usable": detected,
           "signal_area_m2": {}}
    for name, (prefix, _label) in INDICATORS.items():
        total = props.get(f"{prefix}{p}")
        # Each index may have its own invalid/zero-denominator pixels. Divide
        # by its measured support, never by water area where the index is absent.
        support = float(props.get(f"{prefix}a{p}") or 0) if f"{prefix}a{p}" in props else water
        out["signal_area_m2"][name] = support
        value = float(total) / support if detected and support > 0 and total is not None else None
        out[name] = value if value is not None and isfinite(value) else None
        if detected and (out[name] is None or support < MIN_SEGMENT_WATER_M2):
            reasons.append(f"{name}: limited or missing valid signal")
    out["confidence"] = "unavailable" if not detected else ("low" if reasons else "moderate")
    out["confidence_note"] = "; ".join(reasons)
    return out


def _weighted(readings: list[dict], name: str) -> float | None:
    pairs = [(r[name], r["signal_area_m2"][name]) for r in readings if r["usable"] and r[name] is not None]
    weight = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / weight if weight else None


def summarize(segments: list[dict], anchors: list[dict], periods: list[dict]) -> dict:
    """Build the river result from raw per-feature property dicts.

    ``segments``/``anchors`` are Earth Engine feature property dicts holding the
    sums ``a`` (feature area), ``w{p}`` (water area), ``v{p}`` (cloud-free area),
    ``t{p}``/``c{p}``/``r{p}`` (index x water area), and for segments ``gain``
    and ``loss`` (water appeared / disappeared between now and the oldest period).
    Period 0 is now; the last period is the comparison ("then").
    """
    last = len(periods) - 1
    rows = []
    for props in sorted(segments, key=lambda item: int(item.get("id", 0))):
        history = [_reading(props, p, periods[p].get("scenes")) for p in range(len(periods))]
        now, then = history[0], history[last]
        row = {"id": int(props.get("id", 0)), "start_km": props.get("start_km"), "end_km": props.get("end_km"),
               "water_now_ha": now["water_ha"], "water_then_ha": then["water_ha"],
               "gained_ha": float(props.get("gain") or 0) / 10_000, "lost_ha": float(props.get("loss") or 0) / 10_000,
               "usable_now": now["usable"], "usable_then": then["usable"], "history": history, "flags": [],
               "water_pixels_now": now["water_pixels"], "water_pixels_then": then["water_pixels"],
               "signal_area_now_m2": now["signal_area_m2"], "signal_area_then_m2": then["signal_area_m2"],
               "confidence_now": now["confidence"], "confidence_then": then["confidence"],
               "confidence_note": f"Now: {now['confidence_note'] or 'adequate area and coverage'}. Comparison: {then['confidence_note'] or 'adequate area and coverage'}.",
               "comparison_note": "Current minus comparison water averages in this segment." if now["usable"] and then["usable"] else (
                   "No comparison water; temporal quality change unavailable. Current readings are retained." if now["usable"] else
                   "No current water; temporal quality change unavailable. Previous readings are retained."),
               "new_water_area_ha": float(props.get("gain") or 0) / 10_000,
               "stable_water_area_ha": float(props.get("stable") or 0) / 10_000}
        for name, (prefix, _label) in INDICATORS.items():
            row[f"{name}_now"] = now[name]
            row[f"{name}_then"] = then[name]
            row[f"{name}_change"] = None if now[name] is None or then[name] is None else now[name] - then[name]
            past = [h[name] for h in history[1:]]
            own = anomaly(now[name], past) if now[name] is not None else None
            row[f"{name}_vs_own_history"] = None if own is None else own["status"]
            for group in ("new", "stable"):
                support = float(props.get(f"{group}_{prefix}_area") or 0)
                total = props.get(f"{group}_{prefix}")
                value = float(total) / support if support > 0 and total is not None else None
                row[f"{group}_water_{name}_now"] = value if value is not None and isfinite(value) else None
        missing = [label for name, (_prefix, label) in INDICATORS.items()
                   if now["usable"] and then["usable"] and row[f"{name}_change"] is None]
        if missing:
            row["comparison_note"] += " Missing valid optical signal for: " + ", ".join(missing) + "."
        rows.append(row)

    # Newly inundated pixels have no historical water-quality value. Compare
    # their current signal with stable water in the same segment, falling back
    # to stable water elsewhere in the selected reach, in the current composite.
    for row in rows:
        for name, (prefix, _label) in INDICATORS.items():
            local = row[f"stable_water_{name}_now"]
            support = sum(float(props.get(f"stable_{prefix}_area") or 0) for props in segments)
            reach = sum(float(props.get(f"stable_{prefix}") or 0) for props in segments) / support if support > 0 else None
            reference = local if local is not None else reach
            current = row[f"new_water_{name}_now"]
            row[f"new_water_{name}_vs_stable"] = None if current is None or reference is None else current - reference
            row[f"new_water_{name}_reference"] = "same segment" if local is not None else ("selected reach" if reach is not None else "no stable-water reference")

    # Along-river comparison: each segment against the other segments, now.
    for name, (_prefix, label) in INDICATORS.items():
        values = {row["id"]: row[f"{name}_now"] for row in rows if row[f"{name}_now"] is not None}
        for row in rows:
            value = row[f"{name}_now"]
            others = [v for key, v in values.items() if key != row["id"]]
            if value is None or len(others) < 3:
                row[f"{name}_z_vs_river"] = None
                continue
            result = anomaly(value, others)
            row[f"{name}_z_vs_river"] = result["z"]
            if result["z"] is not None and result["z"] >= 2:
                row["flags"].append(f"{label} stands out from the rest of the river")

    thresholds = {"turbidity": DELTA_TURBIDITY, "chlorophyll": DELTA_CHLOROPHYLL, "sediment": DELTA_SEDIMENT}
    words = {"turbidity": "Turbidity", "chlorophyll": "Chlorophyll signal", "sediment": "Sediment proxy"}
    then_label = periods[last]["label"] if periods else "then"
    for row in rows:
        for name, limit in thresholds.items():
            change = row[f"{name}_change"]
            if change is not None and abs(change) >= limit:
                row["flags"].append(f"{words[name]} {'rose' if change > 0 else 'fell'} since {then_label}")
        moved = row["gained_ha"] + row["lost_ha"]
        if moved >= CHANNEL_SHIFT_MIN_HA and moved >= 0.5 * max(row["water_now_ha"], row["water_then_ha"], 1e-9):
            row["flags"].append("Channel moved or changed width")

    series = []
    for p, period in enumerate(periods):
        readings = [row["history"][p] for row in rows]
        series.append({"period": period["label"], "start": period["start"], "end": period["end"],
                       "scenes": period.get("scenes"),
                       "water_ha": sum(r["water_ha"] for r in readings),
                       "usable_segments": sum(1 for r in readings if r["usable"]),
                       **{name: _weighted(readings, name) for name in INDICATORS}})

    anchor_rows = []
    for props in sorted(anchors, key=lambda item: int(item.get("id", 0))):
        now, then = _reading(props, 0, periods[0].get("scenes")), _reading(props, last, periods[last].get("scenes"))
        anchor_rows.append({"id": int(props.get("id", 0)), "lat": props.get("lat"), "lon": props.get("lon"),
                            "water_now": now["usable"], "water_then": then["usable"],
                            "confidence_now": now["confidence"], "confidence_then": then["confidence"],
                            **{f"{name}_now": now[name] for name in INDICATORS},
                            **{f"{name}_then": then[name] for name in INDICATORS}})

    now_s, then_s = series[0], series[last]
    stats = {
        "river_length_km": None, "segments_analysed": sum(1 for row in rows if row["usable_now"]),
        "segments_total": len(rows),
        "water_area_now_ha": now_s["water_ha"], "water_area_then_ha": then_s["water_ha"],
        "water_gained_ha": sum(row["gained_ha"] for row in rows), "water_lost_ha": sum(row["lost_ha"] for row in rows),
        "turbidity_now": now_s["turbidity"], "turbidity_then": then_s["turbidity"],
        "chlorophyll_now": now_s["chlorophyll"], "chlorophyll_then": then_s["chlorophyll"],
        "sediment_now": now_s["sediment"], "sediment_then": then_s["sediment"],
        "flagged_segments": sum(1 for row in rows if row["flags"]),
        "low_confidence_segments": sum(row["confidence_now"] == "low" for row in rows),
    }
    for name in INDICATORS:
        # Match the segments included at both dates, so an absent historical
        # reach is not silently treated as zero in the river-wide delta.
        pairs = [(row[f"{name}_change"], min(row["signal_area_now_m2"][name], row["signal_area_then_m2"][name]))
                 for row in rows if row[f"{name}_change"] is not None]
        weight = sum(w for _, w in pairs)
        stats[f"{name}_change"] = sum(delta * w for delta, w in pairs) / weight if weight else None
    for row in rows:
        row.pop("history", None)
    return {"segments": rows, "anchors": anchor_rows, "series": series, "stats": stats}
