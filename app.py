"""Streamlit frontend for satellite monitoring and environmental screening."""
from __future__ import annotations

from dataclasses import dataclass
import traceback
import streamlit as st
from algorithms.deforestation import run_deforestation
from algorithms.fire_detection import run_fire_detection
from algorithms.legality import parse_lease_geojson
from algorithms.mine_detection import run_mine_detection
from report import build_report_pdf

APP_TITLE = "Satellite Monitoring and Environmental Analysis"
DEFAULT_LATITUDE, DEFAULT_LONGITUDE, DEFAULT_RADIUS_METERS = 20.5937, 78.9629, 1000
SCREENING_CAVEAT = "This screening does not determine legality. Absence of an overlap does not prove legality: WDPA has gaps, and mining leases or clearances are not visible here. Verify findings through field inspection and official records."
st.set_page_config(page_title=APP_TITLE, page_icon="satellite", layout="wide")

@dataclass
class AnalysisRequest:
    latitude: float; longitude: float; radius: int; analysis_type: str; analyze_clicked: bool
    legality_enabled: bool; water_buffer_m: int; lease_bytes: bytes | None; fire_window_days: int

@st.cache_resource(show_spinner=False)
def initialize_earth_engine() -> bool:
    import ee
    ee.Initialize(project="harm-assessment-system")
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
    {"Mine Detection": mine, "Deforestation Detection": forest, "Forest Fire Detection": fire}.get(result["analysis_type"], lambda: st.warning("Unknown analysis type."))()

def render_sidebar() -> AnalysisRequest:
    st.sidebar.header("Analysis Controls")
    latitude = st.sidebar.number_input("Latitude", value=DEFAULT_LATITUDE, format="%.6f"); longitude = st.sidebar.number_input("Longitude", value=DEFAULT_LONGITUDE, format="%.6f")
    radius = st.sidebar.slider("Radius (meters)", 250, 3000, DEFAULT_RADIUS_METERS, 50); analysis_type = st.sidebar.radio("Analysis Type", ["Deforestation Detection", "Mine Detection", "Forest Fire Detection"])
    fire_window = st.sidebar.slider("Fire window (days)", 1, 30, 7) if analysis_type == "Forest Fire Detection" else 7
    with st.sidebar.expander("Legality & reporting"):
        enabled = st.checkbox("Run legality check", value=True); buffer = st.slider("Water-body screening buffer (m)", 30, 500, 100)
        upload = st.file_uploader("Optional lease boundary (GeoJSON, WGS84)", type=["geojson", "json"]); st.caption("The water-body buffer is a configurable screening distance, not a statutory setback.")
    return AnalysisRequest(latitude, longitude, radius, analysis_type, st.sidebar.button("Analyze", type="primary", width="stretch"), enabled, buffer, upload.getvalue() if upload else None, fire_window)

def run_selected_analysis(request: AnalysisRequest, lease_geojson: dict | None) -> dict:
    options = {"enabled": request.legality_enabled, "water_buffer_m": request.water_buffer_m, "lease_geojson": lease_geojson}
    if request.analysis_type == "Mine Detection": return run_mine_detection(request.latitude, request.longitude, request.radius, options)
    if request.analysis_type == "Forest Fire Detection": return run_fire_detection(request.latitude, request.longitude, request.radius, request.fire_window_days, options)
    return run_deforestation(request.latitude, request.longitude, request.radius, options)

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
    st.title(APP_TITLE); st.session_state.setdefault("analysis_result", None)
    try: initialize_earth_engine()
    except Exception as exc: st.error(f"Earth Engine initialization failed for `harm-assessment-system`: {exc}"); st.stop()
    request = render_sidebar()
    if request.analyze_clicked:
        try: lease = parse_lease_geojson(request.lease_bytes) if request.lease_bytes else None
        except ValueError as exc: st.error(str(exc)); return
        with st.spinner(f"Running {request.analysis_type.lower()}..."):
            try:
                result = run_selected_analysis(request, lease); st.session_state["analysis_result"] = result; st.session_state.pop("report_pdf", None); st.session_state.pop("report_for", None)
            except Exception as exc: st.error(f"Analysis failed: {exc}"); st.code(traceback.format_exc()); return
    result = st.session_state.get("analysis_result")
    if result is None: st.info("Enter a location, select an analysis type, and click Analyze."); return
    st.subheader(result["analysis_type"]); st.caption(f"Latitude {result['inputs']['latitude']:.6f}, Longitude {result['inputs']['longitude']:.6f}, Radius {result['inputs']['radius_meters']} m")
    render_metrics(result); render_legality(result.get("legality", {}))
    for heading, png, url in (("Original Satellite Image", "original_png", "original_url"), (result["result_title"], "detection_png", "detection_url")):
        st.subheader(heading); st.image(result["images"].get(png, result["images"].get(url)), width="stretch")
    report_id = result.get("meta", {}).get("report_id", "report")
    if st.session_state.get("report_for") != report_id:
        try: st.session_state["report_pdf"], st.session_state["report_for"] = build_report_pdf(result), report_id
        except Exception as exc: st.warning(f"PDF report generation failed; detection result is still available. Details: {exc}")
    if st.session_state.get("report_pdf"): st.download_button("Download PDF report", st.session_state["report_pdf"], f"sanrakshan_report_{report_id}.pdf", "application/pdf", on_click="ignore")
    st.caption("Attribution: WDPA is used under non-commercial terms. Source: EC JRC/Google for Global Surface Water. NASA LANCE/FIRMS, Hansen/UMD/Google/USGS/NASA, ESA WorldCover, and modified Copernicus Sentinel data.")

if __name__ == "__main__": main()
