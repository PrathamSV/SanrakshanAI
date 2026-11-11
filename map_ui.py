"""Folium construction from plain Python state; this module never calls EE."""
from __future__ import annotations

from html import escape
from math import ceil, cos, log2, pi
from typing import Any

import folium
from folium.plugins import Draw, Fullscreen, MeasureControl, MousePosition
from streamlit_folium import st_folium


def normalize_lon(lon: float) -> float:
    """Wrap a Leaflet longitude into [-180, 180)."""
    return ((float(lon) + 180) % 360) - 180


def clamp_lat(lat: float) -> float:
    return max(-90.0, min(90.0, float(lat)))


def extract_click(returned: dict[str, Any] | None) -> tuple[float, float] | None:
    point = (returned or {}).get("last_clicked")
    if not isinstance(point, dict) or "lat" not in point or "lng" not in point:
        return None
    try:
        return round(clamp_lat(point["lat"]), 6), round(normalize_lon(point["lng"]), 6)
    except (TypeError, ValueError):
        return None


def is_new_click(click: tuple[float, float] | None, last_applied: Any) -> bool:
    return click is not None and click != last_applied


def native_zoom_for_resolution(resolution_m: float, latitude: float) -> int:
    """Smallest Web-Mercator zoom whose ground resolution fits a source pixel."""
    if resolution_m <= 0:
        return 18
    metres_at_zero = 156543.03 * cos(clamp_lat(latitude) * pi / 180)
    return max(0, min(18, int(ceil(log2(max(metres_at_zero, 1e-9) / resolution_m)))))


def zoom_for_radius(radius_m: float) -> int:
    """A conservative initial zoom which keeps a radius circle in view."""
    return max(5, min(16, int(round(15 - log2(max(float(radius_m), 250) / 250)))))


def fit_bounds_once(latitude: float, longitude: float, radius_m: float) -> dict[str, Any]:
    """Return plain initial view data; callers apply it only for a new result."""
    return {"center": [clamp_lat(latitude), normalize_lon(longitude)], "zoom": zoom_for_radius(radius_m)}


def build_legend_html(overlays: list[dict]) -> str:
    """Create an escaped, compact Leaflet legend from overlay metadata."""
    sections: list[str] = []
    for layer in overlays:
        legend = layer.get("legend")
        if not isinstance(legend, dict):
            continue
        title = escape(str(legend.get("title", layer.get("name", "Layer"))))
        if isinstance(legend.get("items"), list):
            entries = "".join(
                "<div><i style='background:%s'></i>%s</div>"
                % (escape(str(item.get("color", "#777"))), escape(str(item.get("label", ""))))
                for item in legend["items"]
                if isinstance(item, dict)
            )
        else:
            colours = ", ".join(escape(str(item)) for item in legend.get("palette", ["#eee", "#333"]))
            minimum = escape(str(legend.get("min", "")))
            maximum = escape(str(legend.get("max", "")))
            unit = escape(str(legend.get("unit", "")))
            entries = f"<div class='sanrakshan-gradient' style='background:linear-gradient(to right,{colours})'></div><small>{minimum} — {maximum} {unit}</small>"
        description = legend.get("description")
        note = f"<small class='sanrakshan-legend-note'>{escape(str(description))}</small>" if description else ""
        sections.append(f"<b>{title}</b>{entries}{note}")
    if not sections:
        return ""
    return (
        "<div style='position:fixed;bottom:25px;left:25px;z-index:9999;background:white;"
        "padding:8px;border:1px solid #777;font-size:12px;max-width:230px'>"
        "<style>.sanrakshan-gradient{height:10px;width:150px}.leaflet-control i{width:12px;"
        "height:12px;display:inline-block;margin-right:4px}.sanrakshan-legend-note{display:block;"
        "margin-top:4px;color:#444}</style>"
        + "<hr>".join(sections)
        + "</div>"
    )


RING_FILL_OPACITY = 0.35


def _fmt_ha(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _add_forest_rings(map_object: folium.Map, forecast: Any) -> dict | None:
    """Translucent prediction rings (vector GeoJSON) coloured by predicted loss; returns their legend."""
    if not isinstance(forecast, dict) or forecast.get("status") != "ok":
        return None
    group = folium.FeatureGroup(name=escape(f"Predicted forest loss, {forecast.get('years', '')}"), show=True)
    drawn = 0
    for row in forecast.get("rings", []):
        geometry = row.get("geometry")
        if not isinstance(geometry, dict):
            continue
        colour = str(row.get("color", "#bdbdbd"))
        tip = (f"{row.get('ring', '')}: predicted loss {_fmt_ha(row.get('predicted_loss_ha'))} ha "
               f"({_fmt_ha(row.get('predicted_loss_pct'))} % of {_fmt_ha(row.get('forest_ha'))} ha forest); "
               f"last 5 years {_fmt_ha(row.get('observed_loss_last5_ha'))} ha")
        try:
            folium.GeoJson(
                {"type": "Feature", "geometry": geometry, "properties": {}},
                style_function=lambda _feature, c=colour: {"fillColor": c, "color": c, "weight": 1, "opacity": 0.9, "fillOpacity": RING_FILL_OPACITY},
                tooltip=escape(tip),
            ).add_to(group)
            drawn += 1
        except (TypeError, ValueError):
            continue
    footprint = forecast.get("footprint_geometry")
    if isinstance(footprint, dict):
        try:
            folium.GeoJson({"type": "Feature", "geometry": footprint, "properties": {}},
                           style_function=lambda _feature: {"color": "#111827", "weight": 2, "dashArray": "6,4", "fillOpacity": 0},
                           tooltip="Mine footprint used for the rings").add_to(group)
        except (TypeError, ValueError):
            pass
    if not drawn:
        return None
    group.add_to(map_object)
    return forecast.get("legend")


def _add_tile_layers(map_object: folium.Map, overlays: list[dict], latitude: float) -> None:
    for layer in overlays:
        url = layer.get("tile_url")
        if not isinstance(url, str) or not url:
            continue
        try:
            folium.TileLayer(
                tiles=url,
                name=escape(str(layer.get("name", "Result layer"))),
                attr="Google Earth Engine",
                overlay=True,
                control=True,
                show=bool(layer.get("shown", True)),
                opacity=float(layer.get("opacity", 1.0)),
                max_native_zoom=native_zoom_for_resolution(float(layer.get("native_resolution_m", 20)), latitude),
                max_zoom=19,
            ).add_to(map_object)
        except (TypeError, ValueError):
            # One malformed result layer must not hide the map or its thumbnails.
            continue


def build_map(state: dict) -> folium.Map:
    """Build a map entirely from JSON-serialisable state."""
    latitude, longitude = (clamp_lat(state["pin"][0]), normalize_lon(state["pin"][1]))
    view = state.get("view") or {}
    map_object = folium.Map(
        location=view.get("center", [latitude, longitude]),
        zoom_start=view.get("zoom", zoom_for_radius(state.get("radius", 1000))),
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        name="Satellite (Esri)",
        attr="Tiles (c) Esri, Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community",
        overlay=False,
        show=True,
    ).add_to(map_object)
    folium.TileLayer("OpenStreetMap", name="Street (OpenStreetMap)", overlay=False, show=False).add_to(map_object)
    folium.TileLayer(
        "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        name="Light (CartoDB)",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        overlay=False,
        show=False,
    ).add_to(map_object)
    overlays = state.get("overlays", [])
    _add_tile_layers(map_object, overlays, latitude)
    ring_legend = _add_forest_rings(map_object, state.get("forest_rings"))

    river_mode = state.get("draw_mode") == "river"
    if not river_mode:
        folium.Circle([latitude, longitude], radius=state.get("radius", 1000), color="#00aaff", fill=False, tooltip="Selected radius").add_to(map_object)
    window = state.get("river_window")
    if river_mode and isinstance(window, dict):
        try:
            folium.Rectangle([[float(window["south"]), float(window["west"])], [float(window["north"]), float(window["east"])]],
                             color="#2563eb", weight=2, dash_array="6,4", fill=False, tooltip="River search window").add_to(map_object)
        except (KeyError, TypeError, ValueError):
            pass
    anchors = state.get("river_anchors") or []
    if river_mode and anchors:
        try:
            points = [[float(lat), float(lon)] for lat, lon in anchors]
            if len(points) >= 2:
                folium.PolyLine(points, color="#0ea5e9", weight=2, dash_array="4,4", tooltip="River anchor line").add_to(map_object)
            for index, point in enumerate(points, 1):
                folium.CircleMarker(point, radius=6, color="#0369a1", fill=True, fill_opacity=0.9, tooltip=f"River anchor {index}").add_to(map_object)
        except (TypeError, ValueError):
            pass
    folium.Marker([latitude, longitude], tooltip=f"Selected: {latitude:.5f}, {longitude:.5f}", icon=folium.Icon(color="blue")).add_to(map_object)
    analysed = state.get("analysed_pin")
    if analysed and tuple(round(float(value), 6) for value in analysed) != (round(latitude, 6), round(longitude, 6)):
        folium.Marker(analysed, tooltip="Location used for displayed results", icon=folium.Icon(color="green")).add_to(map_object)

    footprint = state.get("air_footprint")
    if footprint:
        if isinstance(footprint, dict):
            footprint_radius = footprint.get("radius_m")
            gas = footprint.get("gas")
            footprint_tooltip = f"{gas} satellite-column footprint" if gas else "Air analysis footprint"
        else:
            footprint_radius = footprint
            footprint_tooltip = "Air analysis footprint"
        try:
            folium.Circle([latitude, longitude], radius=float(footprint_radius), color="#ffd000", weight=2, fill=False, tooltip=footprint_tooltip).add_to(map_object)
        except (TypeError, ValueError):
            pass
        folium.Circle([latitude, longitude], radius=30_000, color="#ff8c00", fill=False, dash_array="5,5", tooltip="Air background ring: 30 km inner edge").add_to(map_object)
        folium.Circle([latitude, longitude], radius=60_000, color="#ff8c00", fill=False, dash_array="5,5", tooltip="Air background ring: 30–60 km").add_to(map_object)
    for hotspot in state.get("hotspots", []):
        try:
            tip = "Fire hotspot"
            if hotspot.get("brightness_k") is not None:
                tip += f" — {float(hotspot['brightness_k']):.1f} K"
            folium.CircleMarker([hotspot["lat"], hotspot["lon"]], radius=5, color="red", fill=True, tooltip=tip).add_to(map_object)
        except (KeyError, TypeError, ValueError):
            continue
    for report in state.get("violations", []):
        try:
            coordinates = report["location"]["coordinates"]
            longitude, latitude = float(coordinates[0]), float(coordinates[1])
            title = escape(str(report.get("title", "Community report")))
            category = escape(str(report.get("category", "other")).replace("_", " ").title())
            description = escape(str(report.get("description", ""))[:240])
            reporter = escape(str((report.get("reportedBy") or {}).get("name", "Community member")))
            evidence_url = report.get("evidence_url")
            image = ""
            if isinstance(evidence_url, str) and evidence_url:
                image = f"<br><img src='{escape(evidence_url, quote=True)}' alt='Uploaded evidence' style='max-width:280px;max-height:180px'>"
            popup = f"<b>{title}</b><br>{category}<br>{description}{image}<br><small>Reported by {reporter}<br>Community report — requires verification</small>"
            folium.Marker(
                [latitude, longitude],
                popup=folium.Popup(popup, max_width=320),
                tooltip=f"Community report: {title}",
                icon=folium.Icon(color="orange", icon="warning-sign"),
            ).add_to(map_object)
        except (KeyError, TypeError, ValueError, IndexError):
            continue

    if state.get("enable_draw", True):
        if river_mode:
            # River mode: a rectangle is the search window; markers and line
            # vertices become anchor points along the river.
            options = {"polygon": False, "rectangle": True, "polyline": True, "circle": False, "marker": True, "circlemarker": False}
        else:
            options = {"polygon": True, "rectangle": True, "polyline": False, "circle": False, "marker": False, "circlemarker": False}
        Draw(export=False, draw_options=options, edit_options={"edit": True, "remove": True}).add_to(map_object)
    Fullscreen().add_to(map_object)
    MeasureControl(primary_length_unit="kilometers", primary_area_unit="hectares").add_to(map_object)
    MousePosition(position="bottomright", separator=" | ", num_digits=5).add_to(map_object)
    # A static Folium legend cannot follow layer-control clicks, so show the
    # legend for the initially visible raster instead of five overlapping keys.
    legend = build_legend_html([layer for layer in overlays if layer.get("shown", True)]
                               + ([{"name": "Predicted forest loss", "legend": ring_legend}] if ring_legend else []))
    if legend:
        map_object.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(collapsed=False).add_to(map_object)
    return map_object


def render_map(state: dict, key: str) -> dict | None:
    """Render with only click/draw return values, avoiding pan/zoom rerun storms."""
    view = state.get("view") or {}
    return st_folium(
        build_map(state),
        key=key,
        height=600,
        width=None,
        use_container_width=True,
        center=tuple(view["center"]) if view.get("center") else None,
        zoom=view.get("zoom"),
        returned_objects=["last_clicked", "all_drawings", "last_active_drawing"],
        wrap_longitude=True,
    )
