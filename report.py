"""Detailed, margin-safe PDF reports for completed environmental screenings."""
from __future__ import annotations

from io import BytesIO
import json
import os
import re
from typing import Any
import unicodedata
from xml.sax.saxutils import escape

import requests
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


PAGE_MARGIN = 1.5 * cm
CONTENT_WIDTH = A4[0] - (2 * PAGE_MARGIN)
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
ASCII_REPLACEMENTS = str.maketrans({
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2022": "-", "\u00b7": "-",
    "\u00b0": " deg", "\u00b1": "+/-", "\u2248": "approximately ", "\u2264": "<=", "\u2265": ">=",
    "\u00b5": "u", "\u03bc": "u", "\u00d7": "x", "\u00b2": "2", "\u00b3": "3", "\u00a0": " ",
})


def _display(value: Any, digits: int = 3) -> str:
    """Turn report data into a compact, human-readable string."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_display(item, digits) for item in value) or "n/a"
    if isinstance(value, dict):
        return "; ".join(f"{_label(key)}: {_display(item, digits)}" for key, item in value.items()) or "n/a"
    return str(value)


def _label(key: Any) -> str:
    return str(key).replace("_", " ").replace("pct", "%").strip().title()


def _ascii_text(value: Any) -> str:
    """Keep generated text compatible with ReportLab's built-in Helvetica font."""
    text = unicodedata.normalize("NFKD", str(value)).translate(ASCII_REPLACEMENTS)
    return text.encode("ascii", "ignore").decode("ascii")


def _markup(value: Any, digits: int = 3) -> str:
    """Escape text for ReportLab paragraph cells."""
    text = escape(_ascii_text(_display(value, digits)))
    return text.replace("\n", "<br/>")


def _paragraph(value: Any, style: ParagraphStyle, digits: int = 3) -> Paragraph:
    return Paragraph(_markup(value, digits), style)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": base["Title"],
        "heading": base["Heading2"],
        "subheading": base["Heading3"],
        "body": ParagraphStyle("ReportBody", parent=base["BodyText"], fontSize=9, leading=12, spaceAfter=5),
        "small": ParagraphStyle("ReportSmall", parent=base["BodyText"], fontSize=7.5, leading=9),
        "cell": ParagraphStyle("ReportCell", parent=base["BodyText"], fontSize=7.5, leading=9, wordWrap="CJK"),
        "header": ParagraphStyle("ReportHeader", parent=base["BodyText"], fontSize=7.5, leading=9, textColor=colors.white, wordWrap="CJK"),
    }


def _table(headers: list[str], rows: list[list[Any]], widths: list[float], styles: dict[str, ParagraphStyle]) -> Table:
    """Build a splittable table that cannot exceed the printable A4 width."""
    if len(headers) != len(widths) or sum(widths) > CONTENT_WIDTH + 0.01:
        raise ValueError("Report table columns exceed the printable page width.")
    body_rows = rows or [["No data available."] + [""] * (len(headers) - 1)]
    data = [[_paragraph(item, styles["header"]) for item in headers]]
    data.extend([[_paragraph(item, styles["cell"]) for item in row] for row in body_rows])
    result = Table(data, colWidths=widths, repeatRows=1, splitByRow=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#aeb8bd")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8f8")]),
    ]))
    return result


def _add_table(story: list, title: str, headers: list[str], rows: list[list[Any]], widths: list[float], styles: dict[str, ParagraphStyle]) -> None:
    story += [Paragraph(title, styles["subheading"]), _table(headers, rows, widths, styles), Spacer(1, 8)]


def _image(payload: bytes | None, styles: dict[str, ParagraphStyle]):
    if not payload:
        return Paragraph("Image unavailable for this analysis.", styles["body"])
    try:
        source = PILImage.open(BytesIO(payload)).convert("RGBA")
        white = PILImage.new("RGB", source.size, "white")
        white.paste(source, mask=source.getchannel("A"))
        output = BytesIO()
        white.save(output, "PNG")
        output.seek(0)
        return Image(output, width=CONTENT_WIDTH, height=10 * cm, kind="proportional")
    except Exception:
        return Paragraph("Image unavailable for this analysis.", styles["body"])


def _page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#aeb8bd"))
    canvas.line(PAGE_MARGIN, 1.3 * cm, A4[0] - PAGE_MARGIN, 1.3 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(PAGE_MARGIN, 0.85 * cm, "SanrakshanAI - satellite-derived screening report")
    canvas.drawRightString(A4[0] - PAGE_MARGIN, 0.85 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _trend_text(trend: dict | None) -> str:
    if not trend:
        return "n/a"
    slope, p_value = trend.get("slope_per_year"), trend.get("p_value")
    if slope is None:
        return "Not available"
    direction = "increasing" if slope > 0 else "decreasing" if slope < 0 else "flat"
    significance = "significant" if trend.get("significant") else "not significant"
    return f"{direction}; slope {_display(slope, 4)}/year; p={_display(p_value, 3)} ({significance})"


def _add_detection_details(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    analysis_type = result.get("analysis_type")
    stats = result.get("stats", {})
    if stats:
        _add_table(story, "Detection summary", ["Metric", "Value"], [[_label(key), _display(value)] for key, value in stats.items()], [6 * cm, 12 * cm], styles)

    if result.get("fast_detection"):
        fast = result.get("fast", {})
        _add_table(story, "Fast-detection method and limits", ["Item", "Value"], [
            ["Method", fast.get("method")], ["What the screen found", fast.get("headline")],
            ["Recent window", fast.get("recent_window")], ["Comparison window", fast.get("comparison_window")],
            ["Source availability", fast.get("scenes")], ["Limitations", fast.get("limitations")],
        ], [5 * cm, 13 * cm], styles)
        story.append(_paragraph("Fast detection is a deliberately coarse prioritisation screen. Its hotspots are not precise boundaries or confirmation of a cause, pollutant, legal breach, or on-site harm. Run the full analysis and verify material findings before acting on them.", styles["body"]))
        return

    if result.get("river"):
        _add_river_details(story, result, styles)
        return

    if analysis_type == "Air Quality Monitoring":
        rows = []
        for gas, details in result.get("gases", {}).items():
            baseline = details.get("baseline", {})
            rows.append([
                gas, details.get("status"), _display(details.get("value")), details.get("unit"),
                _display(details.get("value_7d")), _display(details.get("ring_value")),
                _display(details.get("enhancement")), details.get("anomaly_status"),
                _display(baseline.get("median")), _display(details.get("z"), 2),
                _display(details.get("percentile_vs_baseline"), 1),
                f"{_display(details.get('n_valid_days'), 0)} days; {_display(details.get('coverage_pct'), 1)}%",
                _trend_text(details.get("trend")), details.get("note") or details.get("error"),
            ])
        _add_table(story, "Gas-by-gas satellite-column screening", ["Gas", "Status", "Current", "Unit", "7-day", "Background / enhancement", "Baseline assessment"], [[row[0], row[1], row[2], row[3], row[4], f"Ring: {row[5]}; enhancement: {row[6]}", row[7]] for row in rows], [1.1*cm, 1.7*cm, 1.7*cm, 1.4*cm, 1.7*cm, 4.1*cm, 6.3*cm], styles)
        _add_table(story, "Air-screening history, coverage, and interpretation", ["Gas", "Baseline median / z / percentile", "Valid days / coverage", "Trend", "Interpretation / data issue"], [[row[0], f"{row[8]}; z {row[9]}; percentile {row[10]}", row[11], row[12], row[13]] for row in rows], [1.1*cm, 3.6*cm, 2.8*cm, 3.8*cm, 5.7*cm], styles)
        story.append(_paragraph("Values are satellite atmospheric columns, not ground-level concentrations or regulatory AQI values. The background ring provides local context; it does not establish a pollution source.", styles["body"]))

    elif analysis_type == "Water Quality Monitoring":
        water = result.get("water_body", {})
        _add_table(story, "Water-body availability", ["Item", "Value"], [[_label(key), value] for key, value in water.items() if key != "warnings"] + [["Warnings", water.get("warnings")] if water.get("warnings") else []], [6 * cm, 12 * cm], styles)
        indicators = result.get("indicators", {})
        ndci = indicators.get("NDCI", {})
        _add_table(story, "Current optical and SAR indicators", ["Indicator", "Current value", "Unit", "Baseline / status", "Interpretation"], [
            ["NDCI", _display(ndci.get("value")), ndci.get("unit"), f"Median {_display(ndci.get('baseline', {}).get('median'))}; z {_display(ndci.get('z'), 2)}; percentile {_display(ndci.get('percentile_vs_baseline'), 1)}", f"{ndci.get('anomaly_status', 'n/a')}; bloom flag: {_display(ndci.get('bloom_flag'))}; trend: {_trend_text(ndci.get('trend'))}"],
            ["NDTI", _display(indicators.get("NDTI", {}).get("value")), indicators.get("NDTI", {}).get("unit"), "Relative optical indicator", "Use with cloud/glint and local conditions in mind."],
            ["Red reflectance", _display(indicators.get("red_reflectance", {}).get("value"), 4), indicators.get("red_reflectance", {}).get("unit"), "Relative reflectance", "Not a laboratory concentration."],
            ["MCI", _display(indicators.get("MCI", {}).get("value"), 4), indicators.get("MCI", {}).get("unit"), indicators.get("MCI", {}).get("status"), indicators.get("MCI", {}).get("error") or f"Scenes: {_display(indicators.get('MCI', {}).get('n_scenes'), 0)}; valid pixels: {_display(indicators.get('MCI', {}).get('n_valid_pixels'), 0)}"],
            ["SAR", _display(indicators.get("SAR", {}).get("water_area_ha"), 2), "ha water extent", indicators.get("SAR", {}).get("status"), f"VV {_display(indicators.get('SAR', {}).get('vv_median_db'), 1)} dB; VH {_display(indicators.get('SAR', {}).get('vh_median_db'), 1)} dB; {indicators.get('SAR', {}).get('note', '')}"],
        ], [2.6*cm, 2.4*cm, 2.4*cm, 5.3*cm, 5.3*cm], styles)
        series = ndci.get("series", [])
        if series:
            _add_table(story, "Monthly optical-indicator history", ["Month", "NDCI", "NDTI", "Red reflectance"], [[row.get("month"), _display(row.get("value")), _display(row.get("ndti")), _display(row.get("red_reflectance"), 4)] for row in series], [4 * cm, 4 * cm, 4 * cm, 6 * cm], styles)
        story.append(_paragraph("Water-quality indicators are relative satellite screening measures. Field sampling and local calibration are required for concentration, bloom, or regulatory conclusions.", styles["body"]))

    elif analysis_type == "Forest Fire Detection":
        hotspots = result.get("hotspots", [])
        if hotspots:
            _add_table(story, "Retrieved hotspot locations", ["#", "Latitude", "Longitude", "Brightness (K)", "Confidence"], [[index, _display(item.get("lat"), 6), _display(item.get("lon"), 6), _display(item.get("brightness_k"), 1), _display(item.get("confidence"), 0)] for index, item in enumerate(hotspots, 1)], [1*cm, 4*cm, 4*cm, 4.5*cm, 4.5*cm], styles)
        story.append(_paragraph("FIRMS hotspot pixels are approximately 1 km and may be fire, agricultural burning, or another thermal source. The burned-area estimate is conditional on sufficient clear Sentinel-2 imagery.", styles["body"]))

    elif analysis_type == "Mine Detection":
        story.append(_paragraph("Detected mine area is a spectral screening mask for potential open-cast mining. It requires visual, field, and permitting-record verification before being used for enforcement or legal conclusions.", styles["body"]))
        _add_forest_forecast(story, result.get("forest_forecast"), styles)

    elif analysis_type == "Deforestation Detection":
        story.append(_paragraph("The confirmed-loss area is the overlap of an NDVI-loss screen and Hansen historical loss information. It is a conservative satellite-screening result, not a legal forest-boundary determination.", styles["body"]))


def _add_forest_forecast(story: list, forecast: dict | None, styles: dict[str, ParagraphStyle]) -> None:
    """Optional mining section: predicted Hansen forest loss in rings around the mine."""
    if not forecast:
        return
    years = forecast.get("years") or f"next {forecast.get('horizon_years')} years"
    if forecast.get("status") != "ok":
        story.append(_paragraph(f"A forest-loss prediction was requested but could not be calculated: {forecast.get('error')}", styles["body"]))
        return
    rows = [[row.get("ring"), _display(row.get("forest_ha"), 2), _display(row.get("observed_loss_last5_ha"), 2),
             _display(row.get("predicted_loss_ha"), 2), _display(row.get("predicted_loss_pct"), 3)] for row in forecast.get("rings", [])]
    rows.append(["All rings (0-10 km)", _display(sum(r.get("forest_ha") or 0.0 for r in forecast.get("rings", [])), 2),
                 _display(sum(r.get("observed_loss_last5_ha") or 0.0 for r in forecast.get("rings", [])), 2),
                 _display(forecast.get("total_predicted_ha"), 2), ""])
    _add_table(story, f"Predicted forest loss around the mine, {years}",
               ["Ring (distance from mine)", "Forest in ring (ha)", "Hansen loss, last 5 years (ha)", f"Predicted loss {years} (ha)", "Predicted loss (% of forest)"],
               rows, [3.4 * cm, 3.2 * cm, 3.8 * cm, 3.8 * cm, 3.8 * cm], styles)
    model = forecast.get("model", {})
    story.append(_paragraph(
        f"Rings are measured from {forecast.get('footprint_source')} (about {_display(forecast.get('footprint_ha'), 0)} ha), with mapped mining land "
        f"inside the rings excluded. Forest is {model.get('forest_definition', 'Hansen tree cover')}, minus later loss. The prediction uses a ridge "
        f"regression on each ring's past Hansen loss (last 1, 3, 5 and 10 years), distance band and forest area, trained on {model.get('trained_on')}. "
        f"In back-testing at this horizon it predicted {_display(model.get('backtest_predicted_ha'), 0)} ha of total loss against "
        f"{_display(model.get('backtest_actual_ha'), 0)} ha observed across all sites, but its site-level fit was weak (R2 {_display(model.get('backtest_r2'), 2)}).",
        styles["body"]))
    story.append(_paragraph(forecast.get("caveat"), styles["body"]))


def _change(now: Any, change: Any, digits: int = 6) -> str:
    if now is None:
        return "n/a"
    return f"{now:.{digits}g} ({'n/a' if change is None else f'{change:+.{digits}g}'})"


def _add_river_details(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    inputs, periods = result.get("inputs", {}), result.get("periods", [])
    then = periods[-1].get("label", "then") if periods else "then"
    window = inputs.get("window")
    _add_table(story, "River input and method", ["Item", "Value"], [
        ["Input used", str(inputs.get("river_mode", "")).replace("+", " + ")],
        ["Anchor points", len(inputs.get("anchors") or [])],
        ["Search window", "None" if not window else f"W {window['west']:.5f}, S {window['south']:.5f}, E {window['east']:.5f}, N {window['north']:.5f}"],
        ["Segment length / corridor width", f"{inputs.get('segment_m')} m / {inputs.get('corridor_m')} m"],
        ["Pixel size", f"{inputs.get('scale_m')} m (river mode only)"],
        ["Periods (same season each year)", "; ".join(f"{p['label']}: {p['start']} to {p['end']} ({p.get('scenes', 0)} scenes)" for p in periods)],
        ["Reading policy", "Every measured river reading and signed change is retained. Small samples and partial cloud coverage affect confidence only."],
    ], [5 * cm, 13 * cm], styles)
    rows = [[row.get("id"), f"{_display(row.get('start_km'), 2)}-{_display(row.get('end_km'), 2)}",
             f"{_display(row.get('water_now_ha'), 2)} / {_display(row.get('water_then_ha'), 2)}",
             _change(row.get("turbidity_now"), row.get("turbidity_change")),
             _change(row.get("chlorophyll_now"), row.get("chlorophyll_change")),
             _change(row.get("sediment_now"), row.get("sediment_change")),
             "; ".join(row.get("flags") or []) or "-"] for row in result.get("segments", [])]
    if rows:
        _add_table(story, f"Segment comparison (now, change since {then})", ["Seg", "km", "Water now / then (ha)", "Turbidity", "Chlorophyll", "Sediment proxy", "Flags"], rows, [1.0 * cm, 1.8 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 4.8 * cm], styles)
        _add_table(story, "River confidence and comparison availability", ["Segment", "Confidence now / then", "Equivalent water pixels now", "Notes"], [
            [row.get("id"), f"{row.get('confidence_now', 'n/a')} / {row.get('confidence_then', 'n/a')}",
             _display(row.get("water_pixels_now"), 2), f"{row.get('comparison_note', '')} {row.get('confidence_note', '')}"]
            for row in result.get("segments", [])
        ], [1.4 * cm, 3.4 * cm, 3.2 * cm, 10 * cm], styles)
    new_water = [row for row in result.get("segments", []) if row.get("new_water_area_ha", 0) > 0]
    if new_water:
        _add_table(story, "New water: current differences from stable water", ["Segment", "New water (ha)", "NDTI difference", "NDCI difference", "Red difference", "Reference"], [
            [row.get("id"), _display(row.get("new_water_area_ha"), 6),
             *["n/a" if row.get(f"new_water_{key}_vs_stable") is None else format(row[f"new_water_{key}_vs_stable"], "+.6g") for key in ("turbidity", "chlorophyll", "sediment")],
             "; ".join(f"{key}: {row.get(f'new_water_{key}_reference', 'unavailable')}" for key in ("turbidity", "chlorophyll", "sediment"))]
            for row in new_water
        ], [1.4 * cm, 2.4 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 6.4 * cm], styles)
    series = result.get("series", [])
    if series:
        _add_table(story, "Same season, year by year (river-wide)", ["Period", "Dates", "Scenes", "Water (ha)", "Turbidity", "Chlorophyll", "Sediment"], [
            [row.get("period"), f"{row.get('start')} to {row.get('end')}", row.get("scenes"), _display(row.get("water_ha"), 2),
             _display(row.get("turbidity")), _display(row.get("chlorophyll")), _display(row.get("sediment"), 4)] for row in series
        ], [2.4 * cm, 4.4 * cm, 1.6 * cm, 2.2 * cm, 2.4 * cm, 2.6 * cm, 2.4 * cm], styles)
    anchors = result.get("anchor_readings", [])
    if anchors:
        _add_table(story, "Anchor point readings (water within 100 m)", ["Anchor", "Location", "Water now / then", "Turbidity now / then", "Chlorophyll now", "Sediment now"], [
            [row.get("id"), f"{_display(row.get('lat'), 5)}, {_display(row.get('lon'), 5)}", f"{'yes' if row.get('water_now') else 'no'} / {'yes' if row.get('water_then') else 'no'}",
             f"{_display(row.get('turbidity_now'))} / {_display(row.get('turbidity_then'))}", _display(row.get("chlorophyll_now")), _display(row.get("sediment_now"), 4)] for row in anchors
        ], [1.5 * cm, 4.0 * cm, 3.0 * cm, 3.5 * cm, 3.0 * cm, 3.0 * cm], styles)
    story.append(_paragraph("River water is mapped separately for each period at 10 m, so a shifted channel is followed inside the search area. Turbidity (NDTI), chlorophyll (NDCI) and the sediment proxy (red reflectance) are relative satellite indicators; field sampling is needed for concentrations or regulatory conclusions.", styles["body"]))


def _add_legality(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    legality = result.get("legality", {})
    story.append(Paragraph("Screening layers and follow-up", styles["heading"]))
    if legality.get("status") != "ok":
        story += [_paragraph(f"Legality screening status: {_display(legality.get('status'))}. {_display(legality.get('error'))}", styles["body"]), Spacer(1, 4)]
        return
    story.append(_paragraph(f"Screening verdict: {_display(legality.get('verdict'))}. Reasons: {_display(legality.get('reasons'))}", styles["body"]))
    _add_table(story, "Layer-overlap results", ["Check", "Area (ha)", "Share of detection", "Flagged", "Screening note"], [[check.get("label"), _display(check.get("area_ha"), 2), _display(check.get("share_of_detected_pct"), 1), check.get("flagged"), check.get("note")] for check in legality.get("checks", [])], [3.3*cm, 2*cm, 2.5*cm, 1.6*cm, 8.6*cm], styles)
    lease = legality.get("lease", {})
    _add_table(story, "Supplied-boundary review", ["Item", "Value"], [["Boundary provided", lease.get("provided")], ["Detected area outside supplied boundary (ha)", _display(lease.get("outside_ha"), 2)], ["Boundary warning", lease.get("warning")]], [6 * cm, 12 * cm], styles)
    if legality.get("protected_areas"):
        _add_table(story, "Protected areas returned by the screening query", ["Name", "Designation", "IUCN category", "Status", "Status year"], [[item.get("name"), item.get("designation"), item.get("iucn_cat"), item.get("status"), item.get("status_year")] for item in legality["protected_areas"]], [5*cm, 5*cm, 3*cm, 2.5*cm, 2.5*cm], styles)


def _report_payload(result: dict) -> dict:
    """Only factual, bounded data is ever sent to the optional AI narrative."""
    gases = {
        gas: {key: details.get(key) for key in ("status", "unit", "value", "value_7d", "ring_value", "enhancement", "anomaly_status", "baseline", "z", "percentile_vs_baseline", "trend", "n_valid_days", "coverage_pct", "error", "note")}
        for gas, details in result.get("gases", {}).items()
    }
    water = {
        name: {key: value for key, value in details.items() if key != "series"}
        for name, details in result.get("indicators", {}).items()
        if isinstance(details, dict)
    }
    return {
        "analysis_type": result.get("analysis_type"), "inputs": result.get("inputs"), "stats": result.get("stats"),
        "fast_detection": result.get("fast_detection"), "fast": result.get("fast"),
        "gases": gases, "water_body": result.get("water_body"), "indicators": water,
        "river_segments": [{key: row.get(key) for key in ("id", "start_km", "end_km", "flags", "turbidity_change", "chlorophyll_change", "sediment_change", "gained_ha", "lost_ha", "confidence_now", "confidence_then", "confidence_note", "comparison_note", "new_water_turbidity_vs_stable", "new_water_chlorophyll_vs_stable", "new_water_sediment_vs_stable")} for row in result.get("segments", [])[:40]] if result.get("river") else None,
        "legality": {key: result.get("legality", {}).get(key) for key in ("status", "verdict", "reasons", "checks", "lease")},
        "forest_loss_prediction": ({
            "years": result["forest_forecast"].get("years"), "footprint_source": result["forest_forecast"].get("footprint_source"),
            "total_predicted_ha": result["forest_forecast"].get("total_predicted_ha"), "caveat": result["forest_forecast"].get("caveat"),
            "rings": [{key: row.get(key) for key in ("ring", "forest_ha", "observed_loss_last5_ha", "predicted_loss_ha", "predicted_loss_pct")}
                      for row in result["forest_forecast"].get("rings", [])],
        } if (result.get("forest_forecast") or {}).get("status") == "ok" else None),
        "meta": {key: result.get("meta", {}).get(key) for key in ("generated_utc", "datasets", "thresholds", "notes")},
    }


def _groq_narrative(result: dict) -> tuple[str | None, str | None]:
    """Return a constrained explanatory narrative, or a non-fatal error message."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None, None
    payload = json.dumps(_report_payload(result), ensure_ascii=True, default=str)
    prompt = (
        "Draft a concise, factual narrative for an environmental satellite-screening PDF. "
        "Use only the supplied data. Do not infer sources, legal violations, health effects, or local contacts. "
        "State uncertainty and distinguish satellite screening from field confirmation. "
        "Return plain ASCII text only: no Markdown, asterisks, bullet characters, or Unicode symbols. "
        "Use three short paragraphs beginning exactly with Finding:, Evidence and limitations:, and Recommended verification steps:.\n\n"
        f"DATA:\n{payload[:24000]}"
    )
    try:
        response = requests.post(
            GROQ_ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": os.getenv("GROQ_MODEL", GROQ_DEFAULT_MODEL),
                "temperature": 0.1,
                "max_completion_tokens": 700,
                "messages": [
                    {"role": "system", "content": "You are a careful environmental-report editor. Never invent facts."},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=45,
        )
        response.raise_for_status()
        content = response.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        if not content:
            return None, "Groq returned no narrative; the structured report is complete."
        return content[:8000], None
    except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
        return None, f"AI narrative was unavailable; the structured report is complete. ({type(exc).__name__})"


def _add_ai_narrative(story: list, narrative: str, styles: dict[str, ParagraphStyle]) -> None:
    """Render AI text as clean PDF sections even when a model returns Markdown."""
    cleaned = _ascii_text(narrative)
    cleaned = re.sub(r"[*_`#]+", "", cleaned)
    headings = ("Finding", "Evidence and limitations", "Recommended verification steps")
    pattern = r"(?im)^\s*(" + "|".join(re.escape(item) for item in headings) + r")\s*[:\-]\s*"
    parts = re.split(pattern, cleaned)
    if len(parts) == 1:
        story.append(_paragraph(cleaned.strip(), styles["body"]))
        return
    if parts[0].strip():
        story.append(_paragraph(parts[0].strip(), styles["body"]))
    for index in range(1, len(parts), 2):
        heading = parts[index]
        content = parts[index + 1].strip() if index + 1 < len(parts) else ""
        story.append(Paragraph(heading, styles["subheading"]))
        if content:
            story.append(_paragraph(content, styles["body"]))


def _add_contacts(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    analysis_type = result.get("analysis_type", "")
    contacts = [["Emergency police, fire, or medical response (India)", "Phone: 112", "Use only for an immediate emergency. ERSS routes requests to emergency services; it is the appropriate way to request nearby police or fire dispatch."]]
    if analysis_type == "Air Quality Monitoring":
        contacts.append(["CPCB air-pollution complaints (Delhi-NCR)", "Email: aircomplaints.cpcb@nic.in", "For Delhi-NCR complaints, CPCB identifies this address and the Sameer App. Outside Delhi-NCR, use the relevant State Pollution Control Board's official channel."])
    if analysis_type in {"Forest Fire Detection", "Deforestation Detection", "Mine Detection"}:
        contacts.append(["State Forest Department / Divisional Forest Officer", "Verify locally", "The nearest office and contact details cannot be inferred reliably from coordinates alone. Verify the jurisdiction and contact through the relevant state government's official directory before reporting."])
    if analysis_type == "Water Quality Monitoring":
        contacts.append(["State Pollution Control Board / local water authority", "Verify locally", "Use the state authority's official directory for non-emergency pollution reports. Do not use satellite indicators alone as proof of a discharge or water-quality breach."])
    story.append(Paragraph("Response contacts and routing", styles["heading"]))
    _add_table(story, "Verified and location-sensitive contact guidance", ["Contact / authority", "Phone or email", "When and how to use it"], contacts, [5.3*cm, 4*cm, 8.7*cm], styles)


def _add_methodology(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    meta = result.get("meta", {})
    story += [PageBreak(), Paragraph("Methods, datasets, and limitations", styles["heading"])]
    _add_table(story, "Input and processing settings", ["Item", "Value"], [[_label(key), value] for key, value in result.get("inputs", {}).items()] + [["Thresholds", meta.get("thresholds")], ["Data availability", meta.get("data_limits")]], [6 * cm, 12 * cm], styles)
    _add_table(story, "Datasets used", ["Dataset", "Identifier", "Period / version", "Role"], [[item.get("name"), item.get("id"), item.get("version_or_period", item.get("note")), item.get("role", "screening")] for item in meta.get("datasets", [])], [4.2*cm, 5.2*cm, 4.2*cm, 4.4*cm], styles)
    story.append(_paragraph("This is an automated satellite-derived screening report, not a legal determination or enforcement notice. Verify material findings through field inspection, authoritative records, and the competent local authority. A non-flagged screening result does not establish legality or absence of environmental harm.", styles["body"]))
    story.append(_paragraph("Attribution: WDPA is used under non-commercial terms. Sources may include EC JRC/Google Global Surface Water, NASA LANCE/FIRMS, Hansen/UMD/Google/USGS/NASA, ESA WorldCover, and modified Copernicus Sentinel data. Emergency-routing information: India ERSS 112. Air-complaint routing for Delhi-NCR: CPCB.", styles["small"]))


def build_report_pdf(result: dict) -> bytes:
    out = BytesIO()
    styles = _styles()
    story: list = []
    meta, inputs = result.get("meta", {}), result.get("inputs", {})
    story += [Paragraph("Environmental Harm Screening Report", styles["title"]), Spacer(1, 7)]
    _add_table(story, "Report identification", ["Item", "Value"], [
        ["Report ID", meta.get("report_id")], ["Generated (UTC)", meta.get("generated_utc")],
        ["Analysis", result.get("analysis_type")], ["Location", f"{_display(inputs.get('latitude'), 6)}, {_display(inputs.get('longitude'), 6)}"],
        ["Analysis radius", f"{_display(inputs.get('radius_meters'), 0)} m"], ["Analysis window", inputs.get("window_days", "Dataset-specific")],
    ], [6 * cm, 12 * cm], styles)

    narrative, narrative_error = _groq_narrative(result)
    if narrative:
        story.append(Paragraph("Relevant information", styles["heading"]))
        _add_ai_narrative(story, narrative, styles)
        story.append(Spacer(1, 4))
    elif narrative_error:
        story.append(_paragraph(narrative_error, styles["small"]))

    story.append(Paragraph("Findings and evidence", styles["heading"]))
    _add_detection_details(story, result, styles)
    _add_legality(story, result, styles)
    _add_contacts(story, result, styles)

    images = result.get("images", {})
    if images:
        story += [PageBreak(), Paragraph("Satellite imagery", styles["heading"])]
        for label, key in (("Source composite", "original_png"), (result.get("result_title", "Detection result"), "detection_png")):
            story += [Paragraph(label, styles["subheading"]), _image(images.get(key), styles), Spacer(1, 7)]
    _add_methodology(story, result, styles)
    SimpleDocTemplate(out, pagesize=A4, rightMargin=PAGE_MARGIN, leftMargin=PAGE_MARGIN, topMargin=PAGE_MARGIN, bottomMargin=1.8 * cm, title="Environmental Harm Screening Report", author="SanrakshanAI", allowSplitting=1).build(story, onFirstPage=_page, onLaterPages=_page)
    return out.getvalue()
