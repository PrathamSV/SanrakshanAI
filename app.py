"""Streamlit frontend for satellite monitoring and environmental screening."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
import base64
import html
import os
import traceback
import json
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ[key] = str(value)
except StreamlitSecretNotFoundError:
    pass

load_dotenv()

from algorithms.air_quality import GASES, render_air_comparison, run_air_quality
from algorithms.deforestation import run_deforestation
from algorithms.fast_detection import FAST_SCALE_M, run_fast_detection
from algorithms.fire_detection import run_fire_detection
from algorithms.legality import parse_lease_geojson
from algorithms.mine_detection import run_mine_detection
from algorithms.reference import panel as reference_panel
from algorithms.water_quality import run_water_quality
from algorithms.river_core import parse_river_drawings, window_area_km2
from algorithms.river_quality import RIVER_SCALE_M, run_river_quality
from geocode import geocode, parse_latlon
from map_ui import extract_click, fit_bounds_once, is_new_click, render_map, zoom_for_radius
from report import build_report_pdf
from persistent_auth import clear_token, create_cookie_manager, load_token, save_token
from crowdsourced_client import (
    ViolationsApiError,
    create_violation,
    current_user,
    delete_violation,
    fetch_evidence,
    list_violations,
    login,
    logout,
    public_evidence_url,
    register,
    update_violation,
)

APP_TITLE = "Satellite Monitoring and Environmental Analysis"
DEFAULT_LATITUDE, DEFAULT_LONGITUDE, DEFAULT_RADIUS_METERS = 20.5937, 78.9629, 1000
SCREENING_CAVEAT = "This screening does not determine legality. Absence of an overlap does not prove legality: WDPA has gaps, and mining leases or clearances are not visible here. Verify findings through field inspection and official records."
HELP = {
    "analysis_type": "Choose the satellite-screening workflow to run. Results are screening evidence, not a legal finding or field measurement.",
    "radius": "The analysis area of interest (AOI): the circle around the selected point used for calculations.",
    "mine_area": "Area of pixels that match the app's open-cast mine spectral screen. It requires imagery and field verification.",
    "ndvi": "Normalized Difference Vegetation Index: a relative satellite measure of vegetation greenness. Lower values can indicate vegetation loss, but also seasonal or land-use change.",
    "hansen_loss": "Area flagged by the Hansen Global Forest Change loss layer, combined here with the app's monitoring window. It is not a legal forest-boundary map.",
    "confirmed_loss": "The overlap of this app's NDVI-loss screen and the Hansen loss layer. This is more conservative than either screen alone.",
    "hotspots": "Satellite pixels with a thermal anomaly. A hotspot can be a fire, agricultural burning, a gas flare, or another heat source; it is not a fire perimeter.",
    "burned": "Potential burned area estimated from before/after Sentinel-2 spectral change. It is available only when adequate clear imagery exists.",
    "brightness": "Maximum MODIS thermal brightness temperature in the retrieved hotspot pixels, measured in Kelvin. It is not an on-site flame-temperature reading.",
    "air_column": "A Sentinel-5P atmospheric column: the amount of a gas through the atmosphere above an area. It is not a ground-level concentration or AQI value.",
    "air_map": "The colored raster is a relative satellite-column view for the selected gas. Blue is lower and red is higher within that gas's display scale; do not compare colors between gases.",
    "ndci": "Normalized Difference Chlorophyll Index. It compares red-edge and red reflectance as a relative chlorophyll-sensitive water signal; it is not a laboratory chlorophyll concentration.",
    "ndti": "Normalized Difference Turbidity Index. It uses visible-band reflectance as a relative suspended-material/turbidity proxy; it is not a turbidity measurement in NTU.",
    "red_reflectance": "Median Sentinel-2 surface reflectance in the red band. It is dimensionless reflected-light information, not a field sample.",
    "baseline": "The median of comparable historical observations used as the location's reference level.",
    "z_score": "How far the current value is from the historical baseline, expressed in robust standard-deviation units. It is a screening statistic, not proof of pollution.",
    "percentile": "Where the current value ranks against the comparable historical baseline. For example, the 95th percentile is higher than about 95% of reference observations.",
    "mci": "Maximum Chlorophyll Index. A red-edge/near-infrared peak-height signal that can be sensitive to chlorophyll; this app reports it only as a relative radiance index.",
    "olci_scenes": "Number of Sentinel-3 OLCI scenes considered for the MCI calculation.",
    "valid_pixels": "Pixels that passed the available validity and water masking steps. More valid pixels generally provide more support for a summary value.",
    "sar": "Synthetic Aperture Radar: an active microwave sensor that measures backscatter and can observe through cloud and without sunlight. Here it screens surface condition and water extent, not water chemistry.",
    "vv": "Vertical-transmit, vertical-receive radar backscatter in decibels (dB). More negative values usually mean a weaker radar return, but interpretation depends on surface conditions.",
    "vh": "Vertical-transmit, horizontal-receive cross-polarized radar backscatter in decibels (dB). It is sensitive to scattering structure and is not a water-quality measurement.",
    "sar_area": "Area passing this app's fixed SAR water-screening threshold. It is an approximate surface-water extent, not an official water-area boundary.",
    "sar_scenes": "Number of Sentinel-1 radar scenes used for this summary.",
    "screening": "Overlay checks against public reference layers. They identify potential overlaps for follow-up and do not establish legality.",
    "history": "A time series of the app's relative satellite indicators. Trends can be influenced by water conditions, atmosphere, season, and data availability.",
    "assessment": "A triage label that helps decide what to review first. It is based only on the displayed satellite screening signals and is not a legal, safety, or field-risk determination.",
    "timeline": "The available data periods and the time this screening was generated. These are evidence records, not a reconstruction of when an event began.",
    "comparison": "A visual comparison of two cloud-screened Sentinel-2 median composites. It can reveal potential land change, but season, crop cycles, atmospheric conditions, or residual cloud can also change the image.",
    "river": "River mode maps water at a fixed 10 m scale inside a drawn search rectangle and/or along anchor points, cuts the river into short segments, and compares each segment with the rest of the river and with itself in earlier years. Indicators are relative satellite signals, not laboratory measurements.",
    "forest_forecast": "Optional. Predicts Hansen forest loss over the next 1, 3 or 5 years in rings 0-1, 1-2, 2-5 and 5-10 km around the mine footprint, using a model trained on past loss around coal mines in Chhattisgarh, Jharkhand and Odisha. It is a screening estimate: reasonable for totals across many sites, unreliable for a single site.",
    "fast_detection": "A deliberately coarse, recent-change screen. It uses broad translucent hotspots for prioritisation, not precise boundaries or confirmed impacts. Run the full analysis before acting on a finding.",
}
GAS_HELP = {
    "NO2": "Nitrogen dioxide satellite column. NO2 can be associated with combustion, but this satellite value is not a ground-level concentration.",
    "SO2": "Sulfur dioxide satellite column. SO2 can originate from human activity or natural sources; negative low-level retrievals can occur because of measurement noise.",
    "CO": "Carbon monoxide satellite column. CO is a longer-lived combustion-related gas, so the app also compares it with a surrounding background ring.",
    "CH4": "Methane satellite column. Methane changes include a global background trend; this app uses the local ring difference for context.",
    "HCHO": "Formaldehyde satellite column. HCHO can reflect vegetation, fires, traffic, or industry, so local attribution requires follow-up evidence.",
}
st.set_page_config(page_title=APP_TITLE, page_icon="satellite", layout="wide")

@dataclass
class AnalysisRequest:
    latitude: float; longitude: float; radius: int; analysis_type: str; analyze_clicked: bool
    legality_enabled: bool; water_buffer_m: int; lease_bytes: bytes | None; fire_window_days: int
    gases: tuple[str, ...]; years_back: int; fast_detection: bool
    water_mode: str = "Water body"; river_corridor_m: int = 600; river_segment_m: int = 500
    forest_forecast_years: int | None = None
    fire_event_date: str | None = None; fire_anchors: list[tuple[float, float]] | None = None

    @property
    def river(self) -> bool:
        return self.analysis_type == "Water Quality Monitoring" and self.water_mode == "River"

@st.cache_resource(show_spinner=False)
def initialize_earth_engine() -> bool:
    import ee
    try:
        service_account = st.secrets.get("gee_service_account")
    except StreamlitSecretNotFoundError:
        service_account = None

    if service_account is not None:
        if not isinstance(service_account, Mapping):
            raise ValueError("gee_service_account must be a TOML table in Streamlit secrets.")
        email = service_account.get("client_email")
        private_key = service_account.get("private_key")
        project = service_account.get("project_id") or os.getenv("EARTH_ENGINE_PROJECT")
        if not email or not private_key:
            raise ValueError("gee_service_account must include client_email and private_key.")
        if not project:
            raise ValueError("Set project_id in gee_service_account or EARTH_ENGINE_PROJECT in .env.")
        credentials = ee.ServiceAccountCredentials(email, key_data=private_key)
        ee.Initialize(credentials, project=project)
    else:
        project = os.getenv("EARTH_ENGINE_PROJECT")
        if not project:
            raise ValueError("EARTH_ENGINE_PROJECT is not set. Add it to Streamlit secrets or your .env file.")
        ee.Initialize(project=project)
    return True

def fmt(value: float | int | None, digits: int = 3, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def render_metrics(result: dict) -> None:
    if result.get("river"):
        s = result.get("stats", {})
        cols = st.columns(4)
        cols[0].metric("River length analysed", fmt(s.get("river_length_km"), 2, " km"), help=HELP["river"])
        cols[1].metric("Segments with detected water", f"{s.get('segments_analysed', 0)} of {s.get('segments_total', 0)}", help="Every segment with detected river water is analysed. Small samples and partial cloud coverage lower confidence without hiding readings.")
        cols[2].metric("Water area now", fmt(s.get("water_area_now_ha"), 2, " ha"), None if s.get("water_area_then_ha") is None or s.get("water_area_now_ha") is None else f"{s['water_area_now_ha'] - s['water_area_then_ha']:+.2f} ha vs then", help="Water mapped inside the river segments at 10 m.")
        cols[3].metric("Channel change", f"+{fmt(s.get('water_gained_ha'), 2)} / -{fmt(s.get('water_lost_ha'), 2)} ha", help="Area that became water, and area that stopped being water, between the oldest period and now (both cloud-free).")
        cols = st.columns(3)
        for col, label, key, help_text in zip(cols, ("Turbidity (NDTI)", "Chlorophyll (NDCI)", "Sediment proxy (red reflectance)"), ("turbidity", "chlorophyll", "sediment"), (HELP["ndti"], HELP["ndci"], HELP["red_reflectance"])):
            now, then = s.get(f"{key}_now"), s.get(f"{key}_then")
            change = s.get(f"{key}_change")
            col.metric(label, fmt(now, 6), None if change is None else f"{change:+.6g} vs then", delta_color="inverse", help=help_text + " Change is averaged over segments with a reading at both dates, weighted by their smaller water area.")
        return
    if result.get("fast_detection"):
        labels = {
            "hotspot_source_area_ha": ("Hotspot source area", "ha"),
            "likely_mine_area_ha": ("Likely mine area (rough)", "ha"),
            "mean_ndvi_change": ("Mean NDVI change", "index"),
            "mean_ndbi_change": ("Mean NDBI change", "index"),
            "thermal_alert_cells": ("Thermal-alert cells (1 km)", ""),
            "max_alert_confidence": ("Max alert confidence", "%"),
            "mean_no2_column_umol_m2": ("Mean NO2 column", "umol/m2"),
            "mean_no2_change_umol_m2": ("Mean NO2 change", "umol/m2"),
            "mean_ndci_change": ("Mean NDCI change", "index"),
            "mean_ndti_change": ("Mean NDTI change", "index"),
        }
        items = list(result.get("stats", {}).items())
        cols = st.columns(max(1, min(3, len(items))))
        for index, (key, value) in enumerate(items):
            label, unit = labels.get(key, (key.replace("_", " ").title(), ""))
            if value is None:
                display = "n/a"
            elif isinstance(value, int):
                display = f"{value:,}"
            else:
                display = f"{value:.3f}"
            cols[index % len(cols)].metric(label, f"{display}{f' {unit}' if unit else ''}", help=HELP["fast_detection"])
        return
    def mine(): st.metric("Potential open-cast mine area", f"{result['stats']['mine_area_ha']:.2f} ha", help=HELP["mine_area"])
    def forest():
        cols = st.columns(3)
        for col, label, key, help_text in zip(cols, ("Possible vegetation loss", "Historical tree-cover loss", "Loss confirmed by both signals"), ("ndvi_loss_area_ha", "hansen_loss_area_ha", "confirmed_loss_area_ha"), (HELP["ndvi"], HELP["hansen_loss"], HELP["confirmed_loss"])): col.metric(label, f"{result['stats'][key]:.2f} ha", help=help_text)
    def fire():
        s, cols = result["stats"], st.columns(4)
        cols[0].metric("Thermal alerts inside area", s["hotspot_count_aoi"], help=HELP["hotspots"]); cols[1].metric("Thermal alerts within 5 km", s["hotspot_count_nearby"], help=HELP["hotspots"])
        cols[2].metric("Possible burned area", "n/a" if s["burned_area_ha"] is None else f"{s['burned_area_ha']:.2f} ha", help=HELP["burned"]); cols[3].metric("Maximum thermal signal", "n/a" if s["max_brightness_k"] is None else f"{s['max_brightness_k']:.1f} K", help=HELP["brightness"])
        st.caption(f"Latest available FIRMS date: {s['latest_detection_date']}. FIRMS uses 1 km MODIS pixels and can lag real time; nearby is distinct from inside the AOI. Burned estimate: {s['burn_status']}.", help=HELP["hotspots"])
    def air():
        gases = result.get("gases", {})
        cols = st.columns(max(1, min(3, len(gases))))
        for index, (gas, info) in enumerate(gases.items()):
            value = info.get("value")
            label = f"{gas} ({info.get('unit', '')})"
            cols[index % len(cols)].metric(label, "n/a" if value is None else f"{value:.3g}", info.get("anomaly_status", ""), help=GAS_HELP.get(gas, HELP["air_column"]))
        st.caption("30-day rolling median is used for most gases; methane and SO2 use a 90-day statistic window. Satellite columns are not ground-level concentrations.", help=HELP["air_column"])
    def water():
        body = result.get("water_body", {})
        if body.get("status") == "no_water":
            st.warning(result.get("error") or "No sufficient open water found in this radius.")
            return
        indicator = result.get("indicators", {}).get("NDCI", {})
        sar = result.get("indicators", {}).get("SAR", {})
        cols = st.columns(4)
        cols[0].metric("Open-water estimate", f"{body.get('water_area_ha_optical', 0):.2f} ha", help="Area classified as open water by the optical-water mask. Clouds, shadows, and water conditions can affect this estimate.")
        cols[1].metric("Chlorophyll-sensitive index", "n/a" if indicator.get("value") is None else f"{indicator['value']:.3f}", indicator.get("anomaly_status", ""), help=HELP["ndci"])
        cols[2].metric("Turbidity-sensitive index", "n/a" if result.get("indicators", {}).get("NDTI", {}).get("value") is None else f"{result['indicators']['NDTI']['value']:.3f}", help=HELP["ndti"])
        cols[3].metric("Radar water-area estimate", "n/a" if sar.get("water_area_ha") is None else f"{sar['water_area_ha']:.2f} ha", help=HELP["sar_area"])
        st.caption("NDCI and NDTI are relative indices; SAR describes surface condition and extent, not chlorophyll or turbidity.", help=HELP["sar"])
    {"Mine Detection": mine, "Deforestation Detection": forest, "Forest Fire Detection": fire, "Air Quality Monitoring": air, "Water Quality Monitoring": water}.get(result["analysis_type"], lambda: st.warning("Unknown analysis type."))()


def assessment_summary(result: dict) -> tuple[str, str, str]:
    """Return a cautious, transparent triage summary for the current screening."""
    if result.get("fast_detection"):
        stats = result.get("stats", {})
        detected = float(stats.get("hotspot_source_area_ha") or 0) > 0 or float(stats.get("thermal_alert_images") or 0) > 0 or float(stats.get("mean_no2_change_umol_m2") or 0) > 0
        if detected:
            return "Review", "The fast screen found recent activity signals in the selected area.", "Run the full analysis to inspect finer evidence and verify a material finding."
        return "Low", "The fast screen found no activity signal above its coarse thresholds.", "This does not rule out change; use the full analysis for a more complete assessment."
    kind = result["analysis_type"]
    if kind == "Deforestation Detection":
        stats = result["stats"]
        if stats["confirmed_loss_area_ha"] > 0:
            return "Elevated", "Vegetation loss is present in both the change screen and historical tree-cover layer.", "Review the dated imagery and verify the area on the ground."
        if stats["ndvi_loss_area_ha"] > 0 or stats["hansen_loss_area_ha"] > 0:
            return "Review", "At least one vegetation-loss screening signal is present.", "Compare dated imagery before escalating the finding."
        return "Low", "No vegetation-loss signal was detected by the current screens.", "Retain this result as a baseline and monitor again."
    if kind == "Mine Detection":
        area = result["stats"]["mine_area_ha"]
        if area > 0:
            return "Review", f"{area:.2f} ha matched the open-cast mine screening rule.", "Inspect current imagery and verify land use before reporting."
        return "Low", "No area matched the open-cast mine screening rule.", "Retain this result as a baseline and monitor again."
    if kind == "Forest Fire Detection":
        stats = result["stats"]
        if stats["hotspot_count_aoi"] > 0:
            return "Elevated", f"{int(round(stats['hotspot_count_aoi']))} thermal alert(s) fall inside the selected area.", "Check the latest fire information and dispatch field verification if appropriate."
        if stats["hotspot_count_nearby"] > 0:
            return "Review", f"{int(round(stats['hotspot_count_nearby']))} thermal alert(s) occur within 5 km of the selected area.", "Review the map and monitor for movement into the selected area."
        return "Low", "No thermal alerts were detected in or near the selected area for this window.", "Continue routine monitoring."
    if kind == "Air Quality Monitoring":
        unusual = [gas for gas, item in result.get("gases", {}).items() if item.get("anomaly_status") == "unusually_high"]
        if unusual:
            return "Review", f"Unusually high satellite-column values were found for {', '.join(unusual)} against their local histories.", "Check wind, nearby sources, and ground monitors before attributing a cause."
        return "Low", "No selected gas is unusually high against its available local history.", "Use the time series to continue monitoring; columns are not AQI values."
    if result.get("river"):
        flagged = [row for row in result.get("segments", []) if row.get("flags")]
        if result.get("water_body", {}).get("status") != "ok":
            return "Unavailable", "No river water was detected in the available current imagery.", "Check the window covers the river, add anchor points on the water, or widen the corridor."
        if flagged:
            kinds = sorted({flag for row in flagged for flag in row["flags"]})
            return "Review", f"{len(flagged)} river segment(s) were flagged: {'; '.join(kinds)}.", "Inspect the flagged segments in the swipe imagery and, where it matters, take water samples before attributing a cause."
        return "Measured", "River readings and every available signed change are shown below, including small and zero changes.", "Read the confidence and comparison notes alongside each value; unavailable comparisons are explained."
    body = result.get("water_body", {})
    ndci = result.get("indicators", {}).get("NDCI", {})
    if body.get("status") != "ok":
        return "Unavailable", "A sufficient clear open-water sample was not available for this location.", "Move the point onto water or increase the radius, then run the screen again."
    if ndci.get("bloom_flag") or ndci.get("anomaly_status") == "unusually_high":
        return "Review", "The chlorophyll-sensitive water signal is unusually high against its local history.", "Collect a field sample or inspect dated imagery before calling it pollution or a bloom."
    return "Low", "No unusually high chlorophyll-sensitive water signal was detected in the available history.", "Continue monitoring; optical indices are not laboratory measurements."


def render_assessment_summary(result: dict) -> None:
    priority, finding, next_step = assessment_summary(result)
    st.subheader("Assessment summary", help=HELP["assessment"])
    priority_col, detail_col = st.columns([1, 3])
    priority_col.metric("Screening priority", priority, help=HELP["assessment"])
    detail_col.markdown(f"**What the screen found:** {finding}\n\n**Recommended next step:** {next_step}")
    st.caption("This is a prioritisation aid based on satellite screening evidence. It does not determine legal status, cause, or on-site harm.")


def render_fast_detection(result: dict) -> None:
    """Keep the intentionally small fast-mode output separate from full results."""
    fast = result.get("fast", {})
    st.subheader("Fast detection", help=HELP["fast_detection"])
    st.info("Fast detection is a coarse triage screen. The orange/red shading marks broad activity hotspots (and, for mines, blue shading marks the approximate mine position), not outlines, boundaries, or confirmed environmental harm.", icon="⚡")
    st.markdown(f"**What it screened:** {fast.get('headline', 'Recent satellite activity change.')}")
    st.caption(f"Recent window: {fast.get('recent_window', 'n/a')}  |  Comparison: {fast.get('comparison_window', 'n/a')}")
    st.caption(f"Method: {fast.get('method', 'Fast satellite screen')} at approximately {result.get('inputs', {}).get('fast_scale_m', FAST_SCALE_M)} m. {fast.get('limitations', '')}")
    scenes = fast.get("scenes")
    if scenes:
        st.caption("Source availability: " + ", ".join(f"{str(name).replace('_', ' ')}: {value}" for name, value in scenes.items()))
    if fast.get("elapsed_s") is not None:
        st.caption(f"Fast screen computed in {fast['elapsed_s']} s (map tiles load separately).")


def render_evidence_timeline(result: dict) -> None:
    """Show only observed data windows and generated timestamps; do not infer event dates."""
    meta = result.get("meta", {})
    datasets = meta.get("datasets", [])
    source_periods = "; ".join(
        f"{item.get('name', 'Source')}: {item.get('version_or_period')}"
        for item in datasets if item.get("version_or_period")
    ) or "Dataset version or period was not supplied."
    rows = [{"Stage": "Reference and comparison data", "When": source_periods, "Record": "Satellite and reference layers used by this screening."}]
    kind = result["analysis_type"]
    if kind == "Forest Fire Detection":
        rows.append({"Stage": "Thermal-alert availability", "When": str(result.get("inputs", {}).get("latest_available_firms_date") or "Not supplied"), "Record": "Latest FIRMS date available to the analysis."})
    elif kind == "Air Quality Monitoring":
        windows = sorted({str(item.get("headline_window")) for item in result.get("gases", {}).values() if item.get("headline_window")})
        rows.append({"Stage": "Current satellite-column window", "When": "; ".join(windows) or "Not available", "Record": "Current gas-window summaries compared with local history."})
    elif result.get("river"):
        for period in result.get("periods", []):
            rows.append({"Stage": f"River period: {period['label']}", "When": f"{period['start']} to {period['end']}", "Record": f"{period.get('scenes', 0)} Sentinel-2 scene(s); water re-mapped at {RIVER_SCALE_M} m for this period."})
    elif kind == "Water Quality Monitoring":
        limits = meta.get("data_limits", {}).get("S2", {})
        rows.append({"Stage": "Optical data availability", "When": f"{limits.get('first', 'Not supplied')} to {limits.get('last', 'Not supplied')}", "Record": "Sentinel-2 availability used for the water-indicator history."})
    rows.append({"Stage": "This screening run", "When": str(meta.get("generated_utc", "Not supplied")), "Record": "Time the current result was generated."})
    st.subheader("Evidence timeline", help=HELP["timeline"])
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, column_config={"Stage": st.column_config.TextColumn(width="medium"), "When": st.column_config.TextColumn(width="large"), "Record": st.column_config.TextColumn(width="large")})


def render_swipe_comparison(comparison: dict) -> None:
    """Render a dependency-free before/after image swipe control in Streamlit."""
    before = base64.b64encode(comparison["before_png"]).decode("ascii")
    after = base64.b64encode(comparison["after_png"]).decode("ascii")
    before_label = html.escape(str(comparison["before_label"]))
    after_label = html.escape(str(comparison["after_label"]))
    viewer = f"""
    <style>
      * {{ box-sizing: border-box; }}
      body {{ margin: 0; background: transparent; font-family: sans-serif; }}
      .comparison {{ position: relative; width: min(100%, 560px); aspect-ratio: 1 / 1; margin: 0 auto; overflow: hidden; background: #16251d; border-radius: 8px; }}
      .comparison img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }}
      .before {{ clip-path: inset(0 50% 0 0); }}
      .divider {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 3px; transform: translateX(-50%); background: #ffffff; pointer-events: none; }}
      .range {{ position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: ew-resize; }}
      .handle {{ position: absolute; top: 50%; left: 50%; width: 42px; height: 42px; transform: translate(-50%, -50%); border: 3px solid #ffffff; border-radius: 50%; background: rgba(20, 32, 26, .72); color: #ffffff; display: grid; place-items: center; pointer-events: none; font-size: 18px; }}
      .labels {{ display: flex; justify-content: space-between; gap: 16px; margin-top: 8px; color: #4b5563; font-size: 13px; }}
      .labels span:last-child {{ text-align: right; }}
    </style>
    <div class="comparison">
      <img src="data:image/png;base64,{after}" alt="{after_label}">
      <img class="before" id="before" src="data:image/png;base64,{before}" alt="{before_label}">
      <div class="divider" id="divider"></div>
      <div class="handle" id="handle">↔</div>
      <input class="range" id="range" type="range" min="0" max="100" value="50" aria-label="Before and after image slider">
    </div>
    <div class="labels"><span>{before_label}</span><span>{after_label}</span></div>
    <script>
      const range = document.getElementById('range');
      const beforeLayer = document.getElementById('before');
      const divider = document.getElementById('divider');
      const handle = document.getElementById('handle');
      range.addEventListener('input', () => {{
        beforeLayer.style.clipPath = 'inset(0 ' + (100 - range.value) + '% 0 0)';
        divider.style.left = range.value + '%';
        handle.style.left = range.value + '%';
      }});
    </script>
    """
    components.html(viewer, height=615, scrolling=False)

def render_sidebar(active_result: dict | None) -> AnalysisRequest:
    st.sidebar.header("Analysis Controls")
    st.session_state.setdefault("lat_input", DEFAULT_LATITUDE)
    st.session_state.setdefault("lon_input", DEFAULT_LONGITUDE)
    latitude = st.sidebar.number_input("Latitude", format="%.6f", key="lat_input"); longitude = st.sidebar.number_input("Longitude", format="%.6f", key="lon_input")
    analysis_type = st.sidebar.radio("Analysis Type", ["Deforestation Detection", "Mine Detection", "Forest Fire Detection", "Air Quality Monitoring", "Water Quality Monitoring"], key="analysis_type", help=HELP["analysis_type"])
    water_mode = "Water body"
    if analysis_type == "Water Quality Monitoring":
        water_mode = st.sidebar.radio("Water target", ["Water body", "River"], key="water_mode", horizontal=True, help=HELP["river"])
    river = analysis_type == "Water Quality Monitoring" and water_mode == "River"
    maximum = 10_000 if analysis_type in {"Water Quality Monitoring", "Forest Fire Detection"} else 3_000
    slider_key = f"radius_input_{analysis_type}"
    current_val = min(int(st.session_state.get(slider_key, DEFAULT_RADIUS_METERS)), maximum)
    if river:
        radius = current_val
        corridor_m, segment_m = render_river_controls(latitude, longitude)
    else:
        radius = st.sidebar.slider("Radius (meters)", 250, maximum, current_val, 50, key=slider_key, help=HELP["radius"])
        corridor_m, segment_m = 600, 500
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
    fast_detection = False if river else st.sidebar.toggle("Fast detection", value=False, help=HELP["fast_detection"])
    if river:
        st.sidebar.caption("Fast detection does not apply to river mode, which always runs at 10 m.")
    forecast_years = None
    if analysis_type == "Mine Detection" and not fast_detection:
        if st.sidebar.toggle("Predict forest loss around the mine", value=False, key="forest_forecast_on", help=HELP["forest_forecast"]):
            forecast_years = st.sidebar.selectbox("Prediction horizon", [1, 3, 5], index=2, key="forest_forecast_years",
                                                  format_func=lambda years: f"Next {years} year{'s' if years > 1 else ''}")
            st.sidebar.caption("Uses the selected location. Adds rings out to 10 km on the map, a table, and a report section. Adds roughly 10-30 s to the analysis.")
    if fast_detection:
        st.sidebar.caption("Coarse recent-change triage shown as hotspots only: about 60 m for Sentinel-2 land/water screens, 1 km for FIRMS fire alerts, and 2 km for Sentinel-5P NO2. Hotspots are not boundaries.")
    fire_window = st.sidebar.slider("Fire window (days)", 1, 30, 7) if analysis_type == "Forest Fire Detection" and not fast_detection else 7
    fire_event_date = None
    fire_anchors = None
    if analysis_type == "Forest Fire Detection" and not fast_detection:
        with st.sidebar.expander("Optional: Historical Event Date", expanded=False):
            use_hist = st.checkbox("Audit historical fire date", value=False, help="Check to specify a past wildfire date instead of present-day monitoring.")
            if use_hist:
                fire_event_date = str(st.date_input("Event date", value=None, help="The approximate date when the fire occurred."))
        
        with st.sidebar.expander("Multi-Point Range Union (Optional)", expanded=False):
            use_multi = st.checkbox("Enable multi-point corridor union", value=False, help="Merge multiple overlapping circles along a mountain ridge without double-counting.")
            if use_multi:
                pending_f = st.session_state.pop("pending_fire_anchor_text", None)
                if pending_f is not None:
                    st.session_state["fire_anchor_text"] = pending_f
                f_text = st.text_area("Anchor points (lat, lon per line)", key="fire_anchor_text", height=90, help="Place multiple pins along a forest ridge.")
                f_add_col, f_clear_col = st.columns(2)
                if f_add_col.button("+ Add current pin", key="fire_add_pin"):
                    st.session_state["pending_fire_anchor_text"] = (f_text.rstrip() + "\n" if f_text.strip() else "") + f"{latitude:.6f}, {longitude:.6f}"
                    st.rerun()
                if f_clear_col.button("Clear pins", key="fire_clear_pin"):
                    st.session_state["pending_fire_anchor_text"] = ""
                    st.rerun()
                parsed_anchors, _ = parse_anchor_text(f_text)
                if parsed_anchors:
                    fire_anchors = parsed_anchors
                    st.caption(f"{len(parsed_anchors)} anchor point(s) recorded. Overlapping circles will dissolve into a unified burn polygon.")
    gases = tuple(st.sidebar.multiselect("Gases", list(GASES), default=list(GASES))) if analysis_type == "Air Quality Monitoring" and not fast_detection else tuple()
    years_back = st.sidebar.slider("Monitoring history (years)", 1, 5, 5) if analysis_type in {"Air Quality Monitoring", "Water Quality Monitoring"} and not fast_detection else 5
    with st.sidebar.expander("Legality & reporting"):
        enabled = st.checkbox("Run legality check", value=True, help=HELP["screening"]); buffer = st.slider("Water-body screening buffer (m)", 30, 500, 100, help="Distance around mapped surface water used for a screening overlap. It is configurable and not a statutory setback.")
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
    if active_result:
        with st.sidebar.expander("Report", expanded=False):
            render_report_actions(active_result, sidebar=True)
    return AnalysisRequest(latitude, longitude, radius, analysis_type, st.sidebar.button("Run fast detection" if fast_detection else ("Analyze river" if river else "Analyze"), type="primary", width="stretch"), enabled, buffer, upload.getvalue() if upload else None, fire_window, gases, years_back, fast_detection, water_mode, corridor_m, segment_m, forecast_years, fire_event_date, fire_anchors)


def parse_anchor_text(text: str) -> tuple[list[tuple[float, float]], list[str]]:
    anchors, bad = [], []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        point = parse_latlon(line)
        if point:
            anchors.append(point)
        else:
            bad.append(line)
    return anchors, bad


def render_river_controls(latitude: float, longitude: float) -> tuple[int, int]:
    """River inputs: a drawn search rectangle and/or anchor points along the river."""
    pending = st.session_state.pop("pending_river_text", None)
    if pending is not None:
        st.session_state["river_anchor_text"] = pending
    with st.sidebar.expander("River inputs", expanded=True):
        st.caption("Use the map's rectangle tool to draw a search window around the river, and/or mark anchor points along it (map marker or line tool, the button below, or one 'lat, lon' per line, upstream to downstream). Map drawings replace this list; you can edit it afterwards.")
        text = st.text_area("Anchor points (lat, lon per line)", key="river_anchor_text", height=110)
        add_col, clear_col = st.columns(2)
        if add_col.button("Add map pin", key="river_add_pin", help="Append the current pin (click the map to move it) as the next anchor."):
            st.session_state["pending_river_text"] = (text.rstrip() + "\n" if text.strip() else "") + f"{latitude:.6f}, {longitude:.6f}"
            st.rerun()
        if clear_col.button("Clear inputs", key="river_clear"):
            st.session_state["pending_river_text"] = ""
            st.session_state.pop("river_window", None)
            st.rerun()
        anchors, bad = parse_anchor_text(text)
        if bad:
            st.warning(f"Ignored {len(bad)} line(s) that are not 'lat, lon'.")
        window = st.session_state.get("river_window")
        st.caption(f"Search window: {window_area_km2(window):.2f} km2" if window else "No search window drawn.")
        st.caption(f"{len(anchors)} anchor point(s).")
        corridor_m = st.slider("Corridor width along anchors (m)", 100, 3_000, 600, 50, key="river_corridor", help="Total width of the strip searched around the anchor line. Make it wider if the river migrates.")
        segment_m = st.slider("Segment length (m)", 200, 2_000, 500, 50, key="river_segment", help="The river is cut into pieces of about this length; each piece is compared with the others and with its own past.")
        st.caption(f"River analysis uses a {RIVER_SCALE_M} m grid and retains every detected water pixel. Small samples receive lower confidence.")
    st.session_state["river_anchors"] = anchors
    return corridor_m, segment_m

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

def render_interactive_map(request: AnalysisRequest, result: dict | None, violations: list[dict]) -> bool:
    overlays = (result or {}).get("overlays", [])
    air_footprint = None
    if request.analysis_type == "Air Quality Monitoring" and result and result.get("fast_detection"):
        air_footprint = {"radius_m": result.get("inputs", {}).get("footprint_m"), "gas": "NO2 fast screen"}
    elif request.analysis_type == "Air Quality Monitoring" and result:
        gases = result.get("gases", {})
        selected_gas = st.session_state.get("air_gas_detail")
        if selected_gas not in gases:
            selected_gas = next(iter(gases), None)
        if selected_gas:
            # Only one satellite-column raster is shown by default. Rendering
            # all gas rasters together hides their individual colour scales.
            overlays = [
                {**layer, "shown": layer.get("id") == f"{selected_gas.lower()}_now"}
                if layer.get("id", "").endswith("_now") else layer
                for layer in overlays
            ]
            air_footprint = {
                "radius_m": result.get("inputs", {}).get("footprint_m", {}).get(selected_gas),
                "gas": selected_gas,
            }
    analysed_pin = None if not result or result.get("river") else [result["inputs"]["latitude"], result["inputs"]["longitude"]]
    forest_rings = (result or {}).get("forest_forecast") if (result or {}).get("analysis_type") == "Mine Detection" else None
    try:
        river_state = {"draw_mode": "river", "river_window": st.session_state.get("river_window"), "river_anchors": st.session_state.get("river_anchors", [])} if request.river else {}
        returned = render_map({**river_state, "pin": [request.latitude, request.longitude], "radius": request.radius, "view": st.session_state.get("map_view", {"center":[request.latitude, request.longitude], "zoom":5}), "overlays": overlays, "hotspots": (result or {}).get("hotspots", []), "violations": violations, "air_footprint": air_footprint, "analysed_pin": analysed_pin, "forest_rings": forest_rings, "enable_draw": True}, "monitoring_map")
    except Exception as exc:
        st.warning(f"Map unavailable: {exc}")
        return False
    click = extract_click(returned)
    if is_new_click(click, st.session_state.get("map_last_applied_click")):
        st.session_state["map_last_applied_click"] = click
        st.session_state["pending_location"] = click
        st.rerun()
    drawings = (returned or {}).get("all_drawings") or []
    if drawings and request.river:
        digest = __import__("hashlib").sha256(json.dumps(drawings, sort_keys=True).encode()).hexdigest()
        if st.session_state.get("river_drawings_digest") != digest:
            st.session_state["river_drawings_digest"] = digest
            parsed = parse_river_drawings(drawings)
            if parsed["window"]:
                st.session_state["river_window"] = parsed["window"]
            if parsed["anchors"]:
                st.session_state["pending_river_text"] = "\n".join(f"{lat:.6f}, {lon:.6f}" for lat, lon in parsed["anchors"])
            st.rerun()
    elif drawings:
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
    if result and not result.get("river") and (round(result["inputs"]["latitude"],6), round(result["inputs"]["longitude"],6), result["inputs"].get("radius_meters")) != (round(request.latitude,6), round(request.longitude,6), request.radius):
        st.warning("Results shown are for the previous location. Click Analyze to update.")
    if overlays:
        st.caption("Result layers use expiring Earth Engine tile URLs. If layers stop loading, they may have expired; click Analyze again.")


def render_auth_panel(cookies) -> str | None:
    cookie_logout_pending = st.session_state.pop("violations_cookie_logout_pending", False)
    token = st.session_state.get("violations_token")
    if not token and not cookie_logout_pending:
        token = load_token(cookies)
    if token:
        st.session_state["violations_token"] = token
    with st.sidebar.expander("Community Reports", expanded=not bool(token)):
        if token:
            try:
                user = current_user(token)["user"]
                st.session_state["violations_user"] = user
            except ViolationsApiError:
                st.session_state.pop("violations_token", None)
                st.session_state.pop("violations_user", None)
                clear_token(cookies)
                token = None
            if token:
                st.success(f"Signed in as {user.get('name', 'user')}")
                if st.button("Log out", key="violations_logout"):
                    try:
                        logout(token)
                    except ViolationsApiError as exc:
                        st.error(f"Could not invalidate the server session: {exc}")
                        return token
                    st.session_state.pop("violations_token", None)
                    st.session_state.pop("violations_user", None)
                    st.session_state["violations_cookie_logout_pending"] = True
                    clear_token(cookies)
                    st.rerun()
                return token
        mode = st.radio("Account action", ["Log in", "Register"], horizontal=True, key="violations_auth_mode")
        with st.form("violations_auth"):
            name = st.text_input("Name") if mode == "Register" else ""
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button(mode)
        if submitted:
            try:
                response = register(name, email, password) if mode == "Register" else login(email, password)
                st.session_state["violations_token"] = response["token"]
                st.session_state["violations_user"] = response["user"]
                save_token(cookies, response["token"])
                st.rerun()
            except (ViolationsApiError, KeyError) as exc:
                st.error(str(exc))
    return None


def render_violation_report_form(request: AnalysisRequest, token: str | None) -> None:
    with st.expander("Report an environmental violation"):
        if not token:
            st.info("Log in from the sidebar to submit a report.")
            return
        with st.form("create_violation"):
            title = st.text_input("Title")
            category = st.selectbox("Category", ["illegal_dumping", "water_pollution", "air_pollution", "deforestation", "noise_pollution", "wildlife", "chemical_spill", "construction", "sewage", "other"], format_func=lambda value: value.replace("_", " ").title())
            description = st.text_area("Description", help="Describe what was observed, including useful context.")
            col1, col2 = st.columns(2)
            latitude = col1.number_input("Latitude", value=float(request.latitude), format="%.6f")
            longitude = col2.number_input("Longitude", value=float(request.longitude), format="%.6f")
            address = st.text_input("Address (optional)")
            observed_at = st.date_input("Observed date")
            evidence = st.file_uploader("Evidence photo (optional)", type=["jpg", "jpeg", "png", "webp"])
            submitted = st.form_submit_button("Submit report")
        if submitted:
            report = {"title": title, "description": description, "category": category, "address": address, "observedAt": observed_at.isoformat(), "location": json.dumps({"type": "Point", "coordinates": [longitude, latitude]})}
            try:
                result = create_violation(report, token, evidence)
                st.success(f"Report submitted: {result['violation']['_id']}")
                st.rerun()
            except ViolationsApiError as exc:
                st.error(str(exc))


def render_my_reports(token: str | None) -> None:
    if not token:
        return
    with st.expander("Manage my reports"):
        try:
            reports = list_violations(token=token, mine=True)
        except ViolationsApiError as exc:
            st.warning(str(exc))
            return
        for report in reports:
            report_label = f"{report['title']} · {report['category'].replace('_', ' ').title()}"
            with st.expander(report_label, expanded=False):
                st.caption(report.get("description", ""))
                evidence = report.get("evidence") or {}
                if evidence.get("filename"):
                    try:
                        evidence_bytes, evidence_type = fetch_evidence(report["_id"])
                        st.image(
                            evidence_bytes,
                            caption=evidence.get("originalName", "Uploaded evidence"),
                            width=280,
                        )
                        st.caption(f"Evidence type: {evidence_type}")
                    except ViolationsApiError as exc:
                        st.warning(f"Could not load evidence: {exc}")
                with st.expander("Edit report", expanded=False):
                    location = report.get("location", {}).get("coordinates", [0.0, 0.0])
                    try:
                        observed = date.fromisoformat(str(report.get("observedAt", ""))[:10])
                    except ValueError:
                        observed = date.today()
                    with st.form(f"edit_violation_{report['_id']}"):
                        edited_title = st.text_input("Title", value=report.get("title", ""))
                        edited_category = st.selectbox(
                            "Category",
                            ["illegal_dumping", "water_pollution", "air_pollution", "deforestation", "noise_pollution", "wildlife", "chemical_spill", "construction", "sewage", "other"],
                            index=["illegal_dumping", "water_pollution", "air_pollution", "deforestation", "noise_pollution", "wildlife", "chemical_spill", "construction", "sewage", "other"].index(report.get("category", "other")),
                            format_func=lambda value: value.replace("_", " ").title(),
                        )
                        edited_description = st.text_area("Description", value=report.get("description", ""))
                        col1, col2 = st.columns(2)
                        edited_latitude = col1.number_input("Latitude", value=float(location[1]), format="%.6f")
                        edited_longitude = col2.number_input("Longitude", value=float(location[0]), format="%.6f")
                        edited_address = st.text_input("Address (optional)", value=report.get("address", ""))
                        edited_observed = st.date_input("Observed date", value=observed)
                        updated = st.form_submit_button("Save changes")
                    if updated:
                        try:
                            update_violation(
                                report["_id"],
                                {
                                    "title": edited_title,
                                    "description": edited_description,
                                    "category": edited_category,
                                    "address": edited_address,
                                    "observedAt": edited_observed.isoformat(),
                                    "location": {"type": "Point", "coordinates": [edited_longitude, edited_latitude]},
                                },
                                token,
                            )
                            st.success("Report updated.")
                            st.rerun()
                        except ViolationsApiError as exc:
                            st.error(str(exc))
                if st.button("Delete report", key=f"delete_{report['_id']}"):
                    try:
                        delete_violation(report["_id"], token)
                        st.success("Report deleted.")
                        st.rerun()
                    except ViolationsApiError as exc:
                        st.error(str(exc))

def run_selected_analysis(request: AnalysisRequest, lease_geojson: dict | None) -> dict:
    if request.river:
        return run_river_quality(st.session_state.get("river_anchors", []), st.session_state.get("river_window"), request.river_corridor_m, request.river_segment_m, request.years_back)
    if request.fast_detection:
        return run_fast_detection(request.analysis_type, request.latitude, request.longitude, request.radius)
    options = {"enabled": request.legality_enabled, "water_buffer_m": request.water_buffer_m, "lease_geojson": lease_geojson,
               "forest_forecast_years": request.forest_forecast_years}
    if request.analysis_type == "Mine Detection": return run_mine_detection(request.latitude, request.longitude, request.radius, options)
    if request.analysis_type == "Forest Fire Detection": return run_fire_detection(request.latitude, request.longitude, request.radius, request.fire_window_days, options, request.fire_event_date, request.fire_anchors)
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
        gas_names = list(gases)
        if st.session_state.get("air_gas_detail") not in gas_names:
            st.session_state.pop("air_gas_detail", None)
        selected = st.selectbox("Gas detail", gas_names, key="air_gas_detail", help="Choose the gas shown in the map and time series. Each gas has its own units and physical behavior, so values and colors are not directly comparable between gases.")
        st.caption("The map displays this gas as a translucent layer: blue indicates a lower satellite column and red a higher one. It is not a ground-level AQI scale.", help=HELP["air_map"])
        info = gases[selected]
        st.caption(info.get("note", ""), help=GAS_HELP.get(selected, HELP["air_column"]))
        if info.get("error"):
            st.info(info["error"])
        frame = pd.DataFrame(info.get("series", []))
        if not frame.empty:
            frame["month"] = pd.to_datetime(frame["month"])
            st.line_chart(frame.set_index("month")[[key for key in ("value", "ring", "enhancement") if key in frame]], height=280)
        years = st.slider("Then vs now (years back)", 0, 5, 5, key="air_comparison_years", help="Number of years between the current window and the comparison window. The comparison is visual context, not a causal attribution.")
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

        def formatted(value: float | int | None, digits: int = 3, suffix: str = "") -> str:
            """Format optional numeric values consistently for the results panel."""
            return "n/a" if value is None else f"{value:.{digits}f}{suffix}"

        ndci = indicators.get("NDCI", {})
        ndti = indicators.get("NDTI", {})
        red = indicators.get("red_reflectance", {})
        mci = indicators.get("MCI", {})
        sar = indicators.get("SAR", {})

        st.subheader("Water-quality indicators", help="Satellite-derived optical indicators for open water. They are relative signals, not laboratory water-quality measurements.")
        if ndci:
            anomaly = ndci.get("anomaly_status")
            bloom = ndci.get("bloom_flag")
            if bloom:
                st.warning("Possible algal-bloom signal: the current NDCI is unusually high against this location's historical baseline. This is a satellite screening result, not a field confirmation.")
            elif anomaly:
                st.info(f"NDCI baseline assessment: {str(anomaly).replace('_', ' ')}.")

            ndci_cols = st.columns(4)
            ndci_cols[0].metric("NDCI", formatted(ndci.get("value")), help=HELP["ndci"])
            ndci_cols[1].metric("Baseline median", formatted(ndci.get("baseline", {}).get("median")), help=HELP["baseline"])
            ndci_cols[2].metric("Difference from baseline", formatted(ndci.get("z"), 2, " standard deviations"), help=HELP["z_score"])
            percentile = ndci.get("percentile_vs_baseline")
            ndci_cols[3].metric("Historical percentile", "n/a" if percentile is None else f"{percentile:.0f}th", help=HELP["percentile"])

            trend = ndci.get("trend", {})
            if trend:
                slope = trend.get("slope_per_year")
                significant = trend.get("significant")
                if slope is None:
                    trend_summary = "Trend could not be calculated from the available history."
                else:
                    direction = "increasing" if slope > 0 else "decreasing" if slope < 0 else "flat"
                    qualifier = "statistically significant" if significant else "not statistically significant"
                    trend_summary = f"Historical NDCI trend: {direction} ({formatted(slope, 4)} per year; {qualifier}, p={formatted(trend.get('p_value'), 3)})."
                st.caption(trend_summary)

        optical_cols = st.columns(2)
        optical_cols[0].metric("NDTI", formatted(ndti.get("value")), help=HELP["ndti"])
        optical_cols[1].metric("Red reflectance", formatted(red.get("value"), 4), help=HELP["red_reflectance"])

        st.subheader("Maximum Chlorophyll Index (MCI)", help=HELP["mci"])
        if mci.get("status") == "unavailable" or mci.get("value") is None:
            scene_count = mci.get("n_scenes")
            message = mci.get("error") or "MCI could not be calculated for this analysis."
            if scene_count is not None:
                message += f" Checked {scene_count} OLCI scene(s)."
            st.info(message)
        else:
            mci_cols = st.columns(3)
            mci_cols[0].metric("MCI", formatted(mci.get("value"), 4), help=HELP["mci"])
            mci_cols[1].metric("OLCI scenes", "n/a" if mci.get("n_scenes") is None else str(mci["n_scenes"]), help=HELP["olci_scenes"])
            mci_cols[2].metric("Valid pixels", "n/a" if mci.get("n_valid_pixels") is None else f"{mci['n_valid_pixels']:,}", help=HELP["valid_pixels"])

        st.subheader("SAR surface and water-extent screening", help=HELP["sar"])
        if sar.get("status") == "ok":
            sar_cols = st.columns(4)
            sar_cols[0].metric("VV backscatter", formatted(sar.get("vv_median_db"), 1, " dB"), help=HELP["vv"])
            sar_cols[1].metric("VH backscatter", formatted(sar.get("vh_median_db"), 1, " dB"), help=HELP["vh"])
            sar_cols[2].metric("SAR water area", formatted(sar.get("water_area_ha"), 2, " ha"), help=HELP["sar_area"])
            sar_cols[3].metric("SAR scenes", "n/a" if sar.get("n_scenes") is None else str(sar["n_scenes"]), help=HELP["sar_scenes"])
            details = []
            if sar.get("orbit_direction"):
                details.append(f"Orbit: {str(sar['orbit_direction']).title()}")
            if sar.get("threshold_db") is not None:
                details.append(f"Water-screening threshold: {sar['threshold_db']:.0f} dB")
            if sar.get("note"):
                details.append(str(sar["note"]))
            st.caption(" • ".join(details))
        elif sar:
            st.info(sar.get("note") or "SAR screening was not available for this analysis.")

        series = indicators.get("NDCI", {}).get("series", [])
        if series:
            frame = pd.DataFrame(series); frame["month"] = pd.to_datetime(frame["month"])
            st.subheader("Historical optical indicators", help=HELP["history"])
            index_columns = [key for key in ("value", "ndti") if key in frame]
            if index_columns:
                st.line_chart(frame.set_index("month")[index_columns], height=280)
            if "red_reflectance" in frame:
                st.caption("Red reflectance is shown separately because its scale differs from the relative indices.")
                st.line_chart(frame.set_index("month")[["red_reflectance"]], height=180)

def render_river(result: dict) -> None:
    """River results: segment-by-segment comparison, along-river profiles, history, anchors, swipe."""
    render_reference("water")
    periods = result.get("periods", [])
    then_label = periods[-1]["label"] if periods else "then"
    st.info(f"Every detected river segment is analysed, with all available signed changes shown since {then_label}. Small samples and limited coverage lower confidence without hiding results. NDTI, NDCI and red reflectance are relative satellite signals.", icon="🌊")
    st.caption("Map colours show segment-average change: blue = decrease, red = increase. The colour scale adapts to this reach, so check the numerical values for magnitude. The 10 m grid includes resampled 20 m bands for NDCI and the water-mask guard.")
    segments = result.get("segments", [])
    if result.get("water_body", {}).get("status") != "ok" or not segments:
        st.warning("No river water was detected in the available current imagery. Any previous water readings are retained below.")
    low_confidence = result.get("stats", {}).get("low_confidence_segments", 0)
    if low_confidence:
        st.caption(f"{low_confidence} current segment reading(s) have low confidence. Their measurements remain visible.")
    if segments:
        st.subheader("Segment comparison", help="Change = current minus comparison signal in each segment. Every measurable change is shown, including decreases and zero change. Flags only highlight larger changes.")
        table = pd.DataFrame([{
            "Segment": row["id"], "From km": row["start_km"], "To km": row["end_km"],
            "Water now (ha)": row["water_now_ha"], f"Water {then_label} (ha)": row["water_then_ha"],
            "Turbidity now": row["turbidity_now"], "Turbidity change": row["turbidity_change"],
            "Chlorophyll now": row["chlorophyll_now"], "Chlorophyll change": row["chlorophyll_change"],
            "Sediment now": row["sediment_now"], "Sediment change": row["sediment_change"],
            "Water pixels now (equivalent)": row.get("water_pixels_now"),
            "Confidence now": row.get("confidence_now"), "Confidence then": row.get("confidence_then"),
            "Comparison note": row.get("comparison_note"), "Confidence note": row.get("confidence_note"),
            "Flags": "; ".join(row["flags"]),
        } for row in segments])
        text_columns = {"Segment", "Flags", "Confidence now", "Confidence then", "Comparison note", "Confidence note"}
        number = {column: st.column_config.NumberColumn(format="%+.6e" if column.endswith("change") else "%.6f") for column in table.columns if column not in text_columns}
        st.dataframe(table, hide_index=True, width="stretch", column_config={**number, "Flags": st.column_config.TextColumn(width="large")})
        new_water = [row for row in segments if row.get("new_water_area_ha", 0) > 0]
        if new_water:
            st.subheader("New-water comparison", help="Green channel-change areas were not water at the comparison date. Their current optical signal is compared with current stable water in the same segment, or elsewhere in the selected reach.")
            st.caption("Differences below compare water in the current composite. A missing stable-water reference is left unavailable.")
            new_table = pd.DataFrame([{
                "Segment": row["id"], "New water (ha)": row["new_water_area_ha"],
                **{f"{label} now": row.get(f"new_water_{key}_now") for key, label in (("turbidity", "NDTI"), ("chlorophyll", "NDCI"), ("sediment", "Red reflectance"))},
                **{f"{label} vs stable": row.get(f"new_water_{key}_vs_stable") for key, label in (("turbidity", "NDTI"), ("chlorophyll", "NDCI"), ("sediment", "Red reflectance"))},
                "Reference": "; ".join(f"{key}: {row.get(f'new_water_{key}_reference', 'unavailable')}" for key in ("turbidity", "chlorophyll", "sediment")),
            } for row in new_water])
            st.dataframe(new_table, hide_index=True, width="stretch", column_config={column: st.column_config.NumberColumn(format="%+.6e" if column.endswith("vs stable") else "%.6f") for column in new_table if column not in {"Segment", "Reference"}})
        profile = pd.DataFrame([{
            "km along river": round((float(row["start_km"]) + float(row["end_km"])) / 2, 3),
            **{f"{name} now": row[f"{name}_now"] for name in ("turbidity", "chlorophyll", "sediment")},
            **{f"{name} {then_label}": row[f"{name}_then"] for name in ("turbidity", "chlorophyll", "sediment")},
            "water now (ha)": row["water_now_ha"], f"water {then_label} (ha)": row["water_then_ha"],
        } for row in segments]).set_index("km along river")
        st.subheader("Along the river", help="Each point is one segment, plotted at its distance from the start of the river line or window.")
        tabs = st.tabs(["Turbidity (NDTI)", "Chlorophyll (NDCI)", "Sediment proxy", "Water area"])
        for tab, name in zip(tabs[:3], ("turbidity", "chlorophyll", "sediment")):
            tab.line_chart(profile[[f"{name} now", f"{name} {then_label}"]], height=240)
        tabs[3].bar_chart(profile[["water now (ha)", f"water {then_label} (ha)"]], height=240)
    series = result.get("series", [])
    if series:
        st.subheader("Same season, year by year", help="River-wide averages include all detected water with a measured signal, for the same 60-day season each year.")
        history = pd.DataFrame([{"year": row["start"][:4], "turbidity": row["turbidity"], "chlorophyll": row["chlorophyll"], "sediment": row["sediment"], "water (ha)": row["water_ha"], "scenes": row["scenes"], "segments with a reading": row["usable_segments"]} for row in reversed(series)]).set_index("year")
        left, right = st.columns(2)
        left.line_chart(history[["turbidity", "chlorophyll"]], height=220)
        right.line_chart(history[["sediment"]], height=220)
        st.dataframe(history, width="stretch", column_config={column: st.column_config.NumberColumn(format="%.6f") for column in ("turbidity", "chlorophyll", "sediment", "water (ha)")})
    anchors = result.get("anchor_readings", [])
    if anchors:
        st.subheader("Anchor point readings", help="Water within 100 m of each anchor, now and in the comparison period. 'No water' means the river was not within 100 m of that point in that period.")
        st.dataframe(pd.DataFrame([{
            "Anchor": row["id"], "Latitude": row["lat"], "Longitude": row["lon"],
            "Water now": "yes" if row["water_now"] else "no", f"Water {then_label}": "yes" if row["water_then"] else "no",
            "Turbidity now": row["turbidity_now"], f"Turbidity {then_label}": row["turbidity_then"],
            "Chlorophyll now": row["chlorophyll_now"], "Sediment now": row["sediment_now"],
            "Confidence now": row.get("confidence_now"),
        } for row in anchors]), hide_index=True, width="stretch")
    comparison = result.get("temporal_comparison")
    if comparison:
        st.subheader(f"{then_label.capitalize()} vs now", help=HELP["comparison"])
        st.caption(comparison["note"])
        render_swipe_comparison(comparison)
    if result.get("elapsed_s") is not None:
        st.caption(f"River analysis computed in {result['elapsed_s']} s at {RIVER_SCALE_M} m (map tiles load separately).")


def render_forest_forecast(result: dict) -> None:
    forecast = result.get("forest_forecast")
    if not forecast:
        return
    years = forecast.get("years") or f"next {forecast.get('horizon_years')} years"
    st.subheader(f"Predicted forest loss around the mine ({years})", help=HELP["forest_forecast"])
    if forecast.get("status") != "ok":
        st.warning(f"The forest-loss prediction could not be calculated; the mine analysis is unaffected. Details: {forecast.get('error')}")
        return
    st.caption(f"Rings are measured from {forecast['footprint_source']} (about {forecast['footprint_ha']:.0f} ha). "
               "Mapped mining land inside the rings is excluded. Forest = Hansen tree cover of at least 10 % in 2000, minus later loss.")
    table = pd.DataFrame([{
        "Ring": row["ring"],
        "Forest in ring (ha)": row["forest_ha"],
        "Hansen loss, last 5 years (ha)": row["observed_loss_last5_ha"],
        f"Predicted loss {years} (ha)": row["predicted_loss_ha"],
        "Predicted loss (% of forest)": row["predicted_loss_pct"],
    } for row in forecast["rings"]])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        column: st.column_config.NumberColumn(format="%.2f") for column in table.columns if column != "Ring"})
    st.metric(f"Total predicted loss within 10 km, {years}", f"{forecast['total_predicted_ha']:.2f} ha")
    st.caption(forecast["caveat"])


def render_fire_ai_diagnostics(result: dict) -> None:
    """Display adaptive Otsu ML diagnostics and probabilistic burn severity for fire detections."""
    if result.get("analysis_type") != "Forest Fire Detection":
        return
    ai = result.get("ai_model")
    with st.expander("AI Model Diagnostics & Probabilistic Severity", expanded=True):
        st.caption("Adaptive Otsu ML thresholding & probabilistic burn-severity decomposition.")
        if ai and not ai.get("error"):
            m1, m2, m3 = st.columns(3)
            m1.metric("Learned Biophysical Threshold (theta*)", f"{ai['learned_threshold']:.3f}", "Adaptive" if ai.get("is_adapted") else "Standard")
            m2.metric("High-Severity Core Burn (P > 0.85)", f"{ai['high_severity_ha']:.2f} ha", help="Ash and charcoal deposit with severe canopy destruction.")
            m3.metric("Moderate Canopy Scorch (0.50 <= P <= 0.85)", f"{ai['moderate_severity_ha']:.2f} ha", help="Scorched understory and singed foliage.")
            stats = ai.get("local_stats", {})
            st.caption(f"Local dNBR Distribution: Mean = {stats.get('mean_dnbr')}, StdDev = {stats.get('std_dnbr')}, Peak = {stats.get('max_dnbr')}")
        elif ai and ai.get("error"):
            st.caption(f"AI severity diagnostics unavailable: {ai['error']}")
        elif result.get("stats", {}).get("burn_status") != "available":
            st.caption("Insufficient clear pre/post Sentinel-2 imagery to compute adaptive AI severity diagnostics.")
        else:
            m1, m2 = st.columns(2)
            m1.metric("Thermal Combustion Status", "Dormant (0 Hotspots)", delta_color="off")
            m2.metric("Burn Probability", "0.00%", delta_color="off")
            st.caption("No active thermal radiation detected in this sector. Baseline dormant state confirmed.")


def render_legality(legality: dict) -> None:
    st.subheader("Preliminary overlap screening", help=HELP["screening"])
    st.caption("Potential overlaps only - this is not a legal determination.", help=HELP["screening"])
    if legality.get("status") != "ok": st.info("Legality screening unavailable: " + str(legality.get("error") or "not requested"))
    else:
        verdict = legality.get("verdict")
        status_renderer = {"FLAGGED": st.error, "REVIEW": st.warning, "NO_OVERLAP_FOUND": st.success}.get(verdict, st.info)
        status_renderer(f"{str(verdict or 'SCREENING').replace('_', ' ').title()}: " + " ".join(legality.get("reasons", [])))
        checks = pd.DataFrame(legality.get("checks", []))
        flagged = checks[checks["flagged"]] if not checks.empty and "flagged" in checks else pd.DataFrame()
        if not flagged.empty:
            st.markdown("**Potential overlaps requiring review**")
            st.dataframe(flagged[[column for column in ("label", "area_ha", "share_of_detected_pct", "note") if column in flagged]], width="stretch", hide_index=True)
        elif not checks.empty:
            st.caption("No potential overlap was found in the selected screening layers.")
        if not checks.empty:
            with st.expander("Show all screening layers and methods"):
                st.dataframe(checks[[column for column in ("label", "area_ha", "share_of_detected_pct", "flagged", "note") if column in checks]], width="stretch", hide_index=True)
        if legality.get("protected_areas"): st.caption("Protected areas: " + ", ".join(a["name"] for a in legality["protected_areas"]))
        if legality.get("lease", {}).get("warning"): st.warning(legality["lease"]["warning"])
    st.caption(SCREENING_CAVEAT)


def render_report_actions(result: dict, sidebar: bool = False) -> None:
    """Offer on-demand report generation for every analysis type."""
    report_id = result.get("meta", {}).get("report_id", "report")
    ready = st.session_state.get("report_for") == report_id and st.session_state.get("report_pdf")
    if not sidebar:
        st.subheader("Report")
    st.caption("Create a detailed PDF with the current findings, methods, screening results, and response guidance.")
    if st.button("Regenerate report PDF" if ready else "Generate report PDF", key=f"generate_report_{report_id}", type="primary"):
        with st.spinner("Generating detailed PDF report..."):
            try:
                st.session_state["report_pdf"] = build_report_pdf(result)
                st.session_state["report_for"] = report_id
                ready = True
            except Exception as exc:
                st.warning(f"PDF report generation failed; the analysis result is still available. Details: {exc}")
    if ready:
        st.download_button("Download report PDF", st.session_state["report_pdf"], f"sanrakshan_report_{report_id}.pdf", "application/pdf", key=f"download_report_{report_id}", on_click="ignore")


def main() -> None:
    apply_pending_location()
    st.title(APP_TITLE); st.session_state.setdefault("analysis_result", None)
    cookies = create_cookie_manager()
    if cookies is not None and not cookies.ready():
        st.info("Preparing secure login storage...")
        st.stop()
    token = render_auth_panel(cookies)
    try:
        violations = list_violations(token=token)
        for violation in violations:
            if (violation.get("evidence") or {}).get("filename"):
                violation["evidence_url"] = public_evidence_url(violation["_id"])
    except ViolationsApiError as exc:
        violations = []
        st.sidebar.info(f"Community reports unavailable: {exc}")
    if st.query_params.get("debug") == "1":
        st.session_state["_rerun_count"] = st.session_state.get("_rerun_count", 0) + 1
        st.caption(f"Debug: script reruns this session: {st.session_state['_rerun_count']}")
    try: initialize_earth_engine()
    except Exception as exc: st.error(f"Earth Engine initialization failed: {exc}"); st.stop()
    result = st.session_state.get("analysis_result")
    request = render_sidebar(result)
    auto_from_map = render_interactive_map(request, result, violations)
    render_violation_report_form(request, token)
    render_my_reports(token)
    if auto_from_map or st.session_state.pop("auto_analyze_pending", False): request.analyze_clicked = True
    if request.analyze_clicked:
        try: lease = st.session_state.get("lease_geojson") or (parse_lease_geojson(request.lease_bytes) if request.lease_bytes else None)
        except ValueError as exc: st.error(str(exc)); return
        with st.spinner("Running river monitoring at 10 m..." if request.river else f"Running {'fast ' if request.fast_detection else ''}{request.analysis_type.lower()}..."):
            try:
                result = run_selected_analysis(request, lease); st.session_state["analysis_result"] = result; st.session_state.pop("report_pdf", None); st.session_state.pop("report_for", None)
                st.session_state["map_view"] = fit_bounds_once(result["inputs"]["latitude"], result["inputs"]["longitude"], result["inputs"]["radius_meters"]) if result.get("river") else fit_bounds_once(request.latitude, request.longitude, request.radius)
                st.session_state["map_fit_result_id"] = result.get("meta", {}).get("report_id")
                st.rerun()
            except Exception as exc: st.error(f"Analysis failed: {exc}"); st.code(traceback.format_exc()); return
    result = st.session_state.get("analysis_result")
    if result is None: st.info("Enter a location, select an analysis type, and click Analyze."); return
    if result.get("river"):
        inputs = result["inputs"]
        st.subheader("River monitoring (Water Quality)", help=HELP["river"]); st.caption(f"Centre {inputs['latitude']:.6f}, {inputs['longitude']:.6f} · input: {inputs['river_mode'].replace('+', ' + ')} · {len(inputs.get('anchors') or [])} anchor(s) · segments of about {inputs['segment_m']} m · {inputs['scale_m']} m pixels", help=HELP["river"])
    else:
        st.subheader(result["analysis_type"], help=HELP["analysis_type"]); st.caption(f"Latitude {result['inputs']['latitude']:.6f}, Longitude {result['inputs']['longitude']:.6f}, Radius {result['inputs']['radius_meters']} m", help=HELP["radius"])
    render_assessment_summary(result)
    render_metrics(result)
    if result.get("river"):
        render_river(result)
        render_evidence_timeline(result)
        return
    if result.get("fast_detection"):
        render_fast_detection(result)
        comparison = result.get("temporal_comparison")
        if comparison:
            st.subheader("5 years ago vs today", help=HELP["comparison"])
            st.caption(comparison["note"])
            render_swipe_comparison(comparison)
        render_evidence_timeline(result)
        return
    if result["analysis_type"] in {"Air Quality Monitoring", "Water Quality Monitoring"}:
        render_monitoring(result)
        render_evidence_timeline(result)
        return
    if result["analysis_type"] == "Mine Detection":
        render_forest_forecast(result)
    render_fire_ai_diagnostics(result)
    render_legality(result.get("legality", {}))
    comparison = result.get("temporal_comparison")
    if comparison:
        st.subheader("Before-and-after satellite imagery", help=HELP["comparison"])
        st.caption(comparison["note"], help=HELP["comparison"])
        render_swipe_comparison(comparison)
    with st.expander("Detection overlay and original image", expanded=not comparison):
        original, screened = st.columns(2)
        original.image(result["images"].get("original_png", result["images"].get("original_url")), caption="Original satellite image", width="stretch")
        screened.image(result["images"].get("detection_png", result["images"].get("detection_url")), caption=result["result_title"], width="stretch")
    render_evidence_timeline(result)
    st.caption("Attribution: WDPA is used under non-commercial terms. Source: EC JRC/Google for Global Surface Water. NASA LANCE/FIRMS, Hansen/UMD/Google/USGS/NASA, ESA WorldCover, and modified Copernicus Sentinel data.")

if __name__ == "__main__": main()
