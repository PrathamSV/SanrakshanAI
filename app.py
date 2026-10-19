"""Streamlit frontend for satellite monitoring and environmental screening."""
from __future__ import annotations

from dataclasses import dataclass
import os
import traceback
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from algorithms.air_quality import GASES, render_air_comparison, run_air_quality
from algorithms.deforestation import run_deforestation
from algorithms.fire_detection import run_fire_detection
from algorithms.legality import parse_lease_geojson
from algorithms.mine_detection import run_mine_detection
from algorithms.reference import panel as reference_panel
from algorithms.water_quality import run_water_quality
from geocode import geocode, parse_latlon
from map_ui import extract_click, fit_bounds_once, is_new_click, render_map, zoom_for_radius
from report import build_report_pdf

load_dotenv()

APP_TITLE = "Satellite Monitoring and Environmental Analysis"
DEFAULT_LATITUDE, DEFAULT_LONGITUDE, DEFAULT_RADIUS_METERS = 20.5937, 78.9629, 1000
SCREENING_CAVEAT = "This screening does not determine legality. Absence of an overlap does not prove legality: WDPA has gaps, and mining leases or clearances are not visible here. Verify findings through field inspection and official records."
st.set_page_config(page_title=APP_TITLE, page_icon="satellite", layout="wide")

@dataclass
class AnalysisRequest:
    latitude: float; longitude: float; radius: int; analysis_type: str; analyze_clicked: bool
    legality_enabled: bool; water_buffer_m: int; lease_bytes: bytes | None; fire_window_days: int
    gases: tuple[str, ...]; years_back: int
    auto_after_click: bool

@st.cache_resource(show_spinner=False)
def initialize_earth_engine() -> bool:
    import ee
    project = os.getenv("EARTH_ENGINE_PROJECT")
    if not project:
        raise ValueError("EARTH_ENGINE_PROJECT is not set. Add it to your .env file.")
    ee.Initialize(project=project)
    return True

def render_metrics(result: dict) -> None:
    def mine(): st.metric("Total Mine Area", f"{result['stats']['mine_area_ha']:.2f} ha")
    def forest():
        cols = st.columns(3)
        for col, label, key in zip(cols, ("NDVI Loss Area", "Hansen Loss Area", "Confirmed Loss Area"), ("ndvi_loss_area_ha", "hansen_loss_area_ha", "confirmed_loss_area_ha")): col.metric(label, f"{result['stats'][key]:.2f} ha")
    def fire():
        s, cols = result["stats"], st.columns(4)
        cols[0].metric("Hotspots inside AOI", s["hotspot_count_aoi"]); cols[1].metric("Hotspots within 5 km", s["hotspot_count_nearby"])
        cols[2].metric("Burned estimate", "n/a" if s["burned_area_ha"] is None else f"{s['burned_area_ha']:.2f} ha"); cols[3].metric("Max brightness", "n/a" if s["max_brightness_k"] is None else f"{s['max_brightness_k']:.1f} K")
        st.caption(f"Latest available FIRMS date: {s['latest_detection_date']}. FIRMS uses 1 km MODIS pixels and can lag real time; nearby is distinct from inside the AOI. Burned estimate: {s['burn_status']}.")
    def air():
        gases = result.get("gases", {})
        cols = st.columns(max(1, min(3, len(gases))))
        for index, (gas, info) in enumerate(gases.items()):
            value = info.get("value")
            label = f"{gas} ({info.get('unit', '')})"
            cols[index % len(cols)].metric(label, "n/a" if value is None else f"{value:.3g}", info.get("anomaly_status", ""))
        st.caption("30-day rolling median is used for most gases; methane and SO2 use a 90-day statistic window. Satellite columns are not ground-level concentrations.")
    def water():
        body = result.get("water_body", {})
        if body.get("status") == "no_water":
            st.warning(result.get("error") or "No sufficient open water found in this radius.")
            return
        indicator = result.get("indicators", {}).get("NDCI", {})
        sar = result.get("indicators", {}).get("SAR", {})
        cols = st.columns(4)
        cols[0].metric("Optical water area", f"{body.get('water_area_ha_optical', 0):.2f} ha")
        cols[1].metric("NDCI", "n/a" if indicator.get("value") is None else f"{indicator['value']:.3f}", indicator.get("anomaly_status", ""))
        cols[2].metric("NDTI", "n/a" if result.get("indicators", {}).get("NDTI", {}).get("value") is None else f"{result['indicators']['NDTI']['value']:.3f}")
        cols[3].metric("SAR water area", "n/a" if sar.get("water_area_ha") is None else f"{sar['water_area_ha']:.2f} ha")
        st.caption("NDCI and NDTI are relative indices; SAR describes surface condition and extent, not chlorophyll or turbidity.")
    {"Mine Detection": mine, "Deforestation Detection": forest, "Forest Fire Detection": fire, "Air Quality Monitoring": air, "Water Quality Monitoring": water}.get(result["analysis_type"], lambda: st.warning("Unknown analysis type."))()

def render_sidebar() -> AnalysisRequest:
    st.sidebar.header("Analysis Controls")
    latitude = st.sidebar.number_input("Latitude", value=DEFAULT_LATITUDE, format="%.6f", key="lat_input"); longitude = st.sidebar.number_input("Longitude", value=DEFAULT_LONGITUDE, format="%.6f", key="lon_input")
    analysis_type = st.sidebar.radio("Analysis Type", ["Deforestation Detection", "Mine Detection", "Forest Fire Detection", "Air Quality Monitoring", "Water Quality Monitoring"])
    maximum = 10_000 if analysis_type == "Water Quality Monitoring" else 3_000
    radius = st.sidebar.slider("Radius (meters)", 250, maximum, min(DEFAULT_RADIUS_METERS, maximum), 50, key="radius_input")
    auto_after_click = st.sidebar.checkbox("Analyze automatically after click", value=False)
    with st.sidebar.form("place_search"):
        place = st.text_input("Place search or lat, lon", help="Coordinates are latitude, longitude.")
        india = st.checkbox("Prefer India results", value=True)
        searched = st.form_submit_button("Search")
    if searched:
        coords = parse_latlon(place)
        if coords:
            st.session_state["pending_location"] = coords; st.rerun()
        else:
            choices, error = geocode(place, prefer_india=india)
            if error: st.sidebar.info(error)
            if choices: st.session_state["geocode_choices"] = choices
    choices = st.session_state.get("geocode_choices", [])
    if choices:
        chosen = st.sidebar.selectbox("Search results", choices, format_func=lambda x: x["display_name"], key="place_choice")
        if st.sidebar.button("Use selected place"):
            st.session_state["pending_location"] = (chosen["lat"], chosen["lon"]); st.session_state.pop("geocode_choices", None); st.rerun()
    fire_window = st.sidebar.slider("Fire window (days)", 1, 30, 7) if analysis_type == "Forest Fire Detection" else 7
    gases = tuple(st.sidebar.multiselect("Gases", list(GASES), default=list(GASES))) if analysis_type == "Air Quality Monitoring" else tuple()
    years_back = st.sidebar.slider("Monitoring history (years)", 1, 5, 5) if analysis_type in {"Air Quality Monitoring", "Water Quality Monitoring"} else 5
    with st.sidebar.expander("Legality & reporting"):
        enabled = st.checkbox("Run legality check", value=True); buffer = st.slider("Water-body screening buffer (m)", 30, 500, 100)
        upload = st.file_uploader("Optional lease boundary (GeoJSON, WGS84)", type=["geojson", "json"]); st.caption("The water-body buffer is a configurable screening distance, not a statutory setback.")
        if upload:
            raw = upload.getvalue()
            digest = __import__("hashlib").sha256(raw).hexdigest()
            if st.session_state.get("lease_upload_digest") != digest:
                try:
                    st.session_state["lease_geojson"] = parse_lease_geojson(raw)
                    st.session_state["lease_source"] = "uploaded boundary"
                    st.session_state["lease_upload_digest"] = digest
                except ValueError as exc:
                    st.error(f"Uploaded boundary ignored: {exc}")
        if st.session_state.get("lease_geojson"):
            st.caption(f"Active lease boundary: {st.session_state.get('lease_source', 'boundary')}")
    return AnalysisRequest(latitude, longitude, radius, analysis_type, st.sidebar.button("Analyze", type="primary", width="stretch"), enabled, buffer, upload.getvalue() if upload else None, fire_window, gases, years_back, auto_after_click)

def apply_pending_location() -> None:
    location = st.session_state.pop("pending_location", None)
    if location:
        st.session_state["lat_input"], st.session_state["lon_input"] = location
        st.session_state["map_view"] = {"center": list(location), "zoom": 12}


def approximate_boundary_area_ha(feature_collection: dict) -> float:
    """Fast local equirectangular estimate for a drawn WGS84 boundary."""
    from math import cos, pi
    geometry = feature_collection["features"][-1]["geometry"]
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    total = 0.0
    for polygon in polygons:
        for ring_index, ring in enumerate(polygon):
            mean_lat = sum(point[1] for point in ring) / len(ring)
            scale_x, scale_y = 111_320 * cos(mean_lat * pi / 180), 110_574
            area = abs(sum((ring[index][0] * scale_x * ring[(index + 1) % len(ring)][1] * scale_y) - (ring[(index + 1) % len(ring)][0] * scale_x * ring[index][1] * scale_y) for index in range(len(ring))) / 2)
            total += -area if ring_index else area
    return max(0.0, total / 10_000)

def render_interactive_map(request: AnalysisRequest, result: dict | None) -> bool:
    overlays = (result or {}).get("overlays", [])
    air_footprint = max((result or {}).get("inputs", {}).get("footprint_m", {}).values(), default=None) if request.analysis_type == "Air Quality Monitoring" else None
    analysed_pin = None if not result else [result["inputs"]["latitude"], result["inputs"]["longitude"]]
    try:
        returned = render_map({"pin": [request.latitude, request.longitude], "radius": request.radius, "view": st.session_state.get("map_view", {"center":[request.latitude, request.longitude], "zoom":5}), "overlays": overlays, "hotspots": (result or {}).get("hotspots", []), "air_footprint": air_footprint, "analysed_pin": analysed_pin, "enable_draw": True}, "monitoring_map")
    except Exception as exc:
        st.warning(f"Map unavailable: {exc}")
        return False
    click = extract_click(returned)
    auto = False
    if is_new_click(click, st.session_state.get("map_last_applied_click")):
        st.session_state["map_last_applied_click"] = click; st.session_state["pending_location"] = click; st.session_state["auto_analyze_pending"] = request.auto_after_click; st.rerun()
    drawings = (returned or {}).get("all_drawings") or []
    if drawings:
        latest = drawings[-1]
        try:
            parsed = parse_lease_geojson(json.dumps(latest).encode())
            st.session_state["lease_geojson"] = parsed
            st.session_state["lease_source"] = "drawn boundary"
            vertices = sum(len(ring) for feature in parsed["features"] for ring in (feature["geometry"]["coordinates"] if feature["geometry"]["type"] == "Polygon" else [item for polygon in feature["geometry"]["coordinates"] for item in polygon]))
            st.caption(f"Drawn boundary: {vertices} vertices, about {approximate_boundary_area_ha(parsed):.2f} ha (approximate).")
        except ValueError as exc: st.warning(f"Drawn boundary ignored: {exc}")
    if st.session_state.get("lease_source") == "drawn boundary" and st.button("Clear drawn boundary", key="clear_drawn_boundary"):
        st.session_state.pop("lease_geojson", None); st.session_state.pop("lease_source", None); st.rerun()
    if result and (round(result["inputs"]["latitude"],6), round(result["inputs"]["longitude"],6), result["inputs"].get("radius_meters")) != (round(request.latitude,6), round(request.longitude,6), request.radius):
        st.warning("Results shown are for the previous location. Click Analyze to update.")
    if overlays:
        st.caption("Result layers use expiring Earth Engine tile URLs. If layers stop loading, they may have expired; click Analyze again.")
    return auto

def run_selected_analysis(request: AnalysisRequest, lease_geojson: dict | None) -> dict:
    options = {"enabled": request.legality_enabled, "water_buffer_m": request.water_buffer_m, "lease_geojson": lease_geojson}
    if request.analysis_type == "Mine Detection": return run_mine_detection(request.latitude, request.longitude, request.radius, options)
    if request.analysis_type == "Forest Fire Detection": return run_fire_detection(request.latitude, request.longitude, request.radius, request.fire_window_days, options)
    if request.analysis_type == "Air Quality Monitoring": return run_air_quality(request.latitude, request.longitude, request.radius, request.gases, request.years_back)
    if request.analysis_type == "Water Quality Monitoring": return run_water_quality(request.latitude, request.longitude, request.radius, request.years_back)
    return run_deforestation(request.latitude, request.longitude, request.radius, options)


def render_reference(kind: str) -> None:
    ref = reference_panel(kind)
    with st.expander(ref["title"]):
        for item in ref["items"]:
            st.markdown(f"**{item['label']}** — {item['text']}")
            st.caption(f"Source checked {item['retrieved']}: {item['source_url']}")


def render_monitoring(result: dict) -> None:
    if result["analysis_type"] == "Air Quality Monitoring":
        render_reference("air")
        gases = result.get("gases", {})
        selected = st.selectbox("Gas detail", list(gases))
        info = gases[selected]
        st.caption(info.get("note", ""))
        if info.get("error"):
            st.info(info["error"])
        frame = pd.DataFrame(info.get("series", []))
        if not frame.empty:
            frame["month"] = pd.to_datetime(frame["month"])
            st.line_chart(frame.set_index("month")[[key for key in ("value", "ring", "enhancement") if key in frame]], height=280)
        years = st.slider("Then vs now (years back)", 0, 5, 5, key="air_comparison_years")
        if years:
            st.caption("Moving this slider uses the already fetched metrics. Maps render only when requested.")
            if st.button("Render comparison maps", key="render_air_maps"):
                with st.spinner("Rendering comparable Sentinel-5P windows..."):
                    try:
                        st.session_state["air_comparison"] = render_air_comparison(result["inputs"]["latitude"], result["inputs"]["longitude"], result["inputs"]["radius_meters"], selected, years)
                    except Exception as exc:
                        st.error(f"Could not render comparison maps: {exc}")
            comparison = st.session_state.get("air_comparison")
            if comparison:
                st.caption(f"Then: {comparison['then_window']} | Now: {comparison['now_window']}")
                cols = st.columns(3)
                cols[0].image(comparison["then_png"], caption="Then", width="stretch")
                cols[1].image(comparison["now_png"], caption="Now", width="stretch")
                cols[2].image(comparison["difference_png"], caption="Difference (now minus then)", width="stretch")
    else:
        render_reference("water")
        if result.get("water_body", {}).get("status") != "ok":
            return
        indicators = result.get("indicators", {})
        for label in ("NDCI", "NDTI", "red_reflectance", "MCI", "SAR"):
            value = indicators.get(label)
            if value:
                st.subheader(label)
                st.json({key: data for key, data in value.items() if key != "series"})
        series = indicators.get("NDCI", {}).get("series", [])
        if series:
            frame = pd.DataFrame(series); frame["month"] = pd.to_datetime(frame["month"])
            st.line_chart(frame.set_index("month")[[key for key in ("value", "ndti", "red_reflectance") if key in frame]], height=280)

def render_legality(legality: dict) -> None:
    st.subheader("Screening layers")
    if legality.get("status") != "ok": st.info("Legality screening unavailable: " + str(legality.get("error") or "not requested"))
    else:
        verdict = legality.get("verdict"); {"FLAGGED": st.error, "REVIEW": st.warning, "NO_OVERLAP_FOUND": st.success}[verdict](f"{verdict}: " + " ".join(legality.get("reasons", [])))
        st.dataframe(legality.get("checks", []), width="stretch", hide_index=True)
        if legality.get("protected_areas"): st.caption("Protected areas: " + ", ".join(a["name"] for a in legality["protected_areas"]))
        if legality.get("lease", {}).get("warning"): st.warning(legality["lease"]["warning"])
    st.caption(SCREENING_CAVEAT)

def main() -> None:
    apply_pending_location()
    st.title(APP_TITLE); st.session_state.setdefault("analysis_result", None)
    if st.query_params.get("debug") == "1":
        st.session_state["_rerun_count"] = st.session_state.get("_rerun_count", 0) + 1
        st.caption(f"Debug: script reruns this session: {st.session_state['_rerun_count']}")
    try: initialize_earth_engine()
    except Exception as exc: st.error(f"Earth Engine initialization failed: {exc}"); st.stop()
    request = render_sidebar()
    auto_from_map = render_interactive_map(request, st.session_state.get("analysis_result"))
    if auto_from_map or st.session_state.pop("auto_analyze_pending", False): request.analyze_clicked = True
    if request.analyze_clicked:
        try: lease = st.session_state.get("lease_geojson") or (parse_lease_geojson(request.lease_bytes) if request.lease_bytes else None)
        except ValueError as exc: st.error(str(exc)); return
        with st.spinner(f"Running {request.analysis_type.lower()}..."):
            try:
                result = run_selected_analysis(request, lease); st.session_state["analysis_result"] = result; st.session_state.pop("report_pdf", None); st.session_state.pop("report_for", None)
                st.session_state["map_view"] = fit_bounds_once(request.latitude, request.longitude, request.radius)
                st.session_state["map_fit_result_id"] = result.get("meta", {}).get("report_id")
                st.rerun()
            except Exception as exc: st.error(f"Analysis failed: {exc}"); st.code(traceback.format_exc()); return
    result = st.session_state.get("analysis_result")
    if result is None: st.info("Enter a location, select an analysis type, and click Analyze."); return
    st.subheader(result["analysis_type"]); st.caption(f"Latitude {result['inputs']['latitude']:.6f}, Longitude {result['inputs']['longitude']:.6f}, Radius {result['inputs']['radius_meters']} m")
    render_metrics(result)
    if result["analysis_type"] in {"Air Quality Monitoring", "Water Quality Monitoring"}:
        render_monitoring(result)
        return
    render_legality(result.get("legality", {}))
    for heading, png, url in (("Original Satellite Image", "original_png", "original_url"), (result["result_title"], "detection_png", "detection_url")):
        st.subheader(heading); st.image(result["images"].get(png, result["images"].get(url)), width="stretch")
    report_id = result.get("meta", {}).get("report_id", "report")
    if st.session_state.get("report_for") != report_id:
        try: st.session_state["report_pdf"], st.session_state["report_for"] = build_report_pdf(result), report_id
        except Exception as exc: st.warning(f"PDF report generation failed; detection result is still available. Details: {exc}")
    if st.session_state.get("report_pdf"): st.download_button("Download PDF report", st.session_state["report_pdf"], f"sanrakshan_report_{report_id}.pdf", "application/pdf", on_click="ignore")
    st.caption("Attribution: WDPA is used under non-commercial terms. Source: EC JRC/Google for Global Surface Water. NASA LANCE/FIRMS, Hansen/UMD/Google/USGS/NASA, ESA WorldCover, and modified Copernicus Sentinel data.")

if __name__ == "__main__": main()
