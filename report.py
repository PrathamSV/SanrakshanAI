"""Offline PDF renderer for completed analysis result dictionaries."""
from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _text(value) -> str:
    return escape(str(value if value is not None else "n/a").encode("latin-1", "replace").decode("latin-1"))


def _image(payload: bytes):
    try:
        source = PILImage.open(BytesIO(payload)).convert("RGBA")
        white = PILImage.new("RGB", source.size, "white")
        white.paste(source, mask=source.getchannel("A"))
        output = BytesIO(); white.save(output, "PNG"); output.seek(0)
        item = Image(output, width=16 * cm, height=10 * cm, kind="proportional")
        return item
    except Exception:
        return Paragraph("Image unavailable.", getSampleStyleSheet()["BodyText"])


def _page(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 8)
    canvas.drawRightString(A4[0] - 1.5 * cm, 1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_report_pdf(result: dict) -> bytes:
    """Build a robust, network-free report for any app result shape."""
    out = BytesIO(); styles = getSampleStyleSheet(); story = []
    title, body, small = styles["Title"], styles["BodyText"], styles["Normal"]
    story += [Paragraph("Environmental Harm Screening Report", title), Spacer(1, 8)]
    meta, inputs, stats = result.get("meta", {}), result.get("inputs", {}), result.get("stats", {})
    story.append(Paragraph(f"Report ID: {_text(meta.get('report_id'))}<br/>UTC timestamp: {_text(meta.get('generated_utc'))}<br/>Hazard type: {_text(result.get('analysis_type'))}", body))
    story.append(Paragraph(f"Location: {_text(inputs.get('latitude'))}, {_text(inputs.get('longitude'))}; radius: {_text(inputs.get('radius_meters'))} m; analysis window: {_text(inputs.get('window_days', 'dataset-specific'))}", body))
    story.append(Spacer(1, 8))
    metrics = [["Metric", "Value"]] + [[_text(k.replace("_", " ")), _text("n/a" if v is None else (f"{v:.2f}" if isinstance(v, float) else v))] for k, v in stats.items()]
    table = Table(metrics, colWidths=[8 * cm, 8 * cm]); table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.lightgrey), ("GRID", (0,0), (-1,-1), .25, colors.grey)])); story += [table, Spacer(1, 10)]
    legality = result.get("legality", {})
    if legality.get("status") == "ok":
        story.append(Paragraph(f"Screening verdict: {_text(legality.get('verdict'))}", styles["Heading2"]))
        for reason in legality.get("reasons", []): story.append(Paragraph(_text(reason), body))
        rows = [["Check", "Area (ha)", "Share", "Note"]] + [[_text(c.get("label")), _text(c.get("area_ha")), _text(c.get("share_of_detected_pct")), _text(c.get("note"))] for c in legality.get("checks", [])]
        t = Table(rows, colWidths=[3.5*cm, 2.2*cm, 2*cm, 8.3*cm]); t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.lightgrey), ("GRID", (0,0), (-1,-1), .25, colors.grey)])); story += [t, Spacer(1, 6)]
        if legality.get("protected_areas"):
            story.append(Paragraph("Intersecting protected areas (up to 20): " + _text(", ".join(p.get("name", "Unnamed") for p in legality["protected_areas"])), body))
    else:
        story.append(Paragraph("Legality screening unavailable: " + _text(legality.get("error") or "not requested"), body))
    story.append(Spacer(1, 8)); story.append(Paragraph("Satellite images", styles["Heading2"]))
    for label, key in (("Original", "original_png"), ("Detection", "detection_png")):
        story.append(Paragraph(label, body)); story.append(_image(result.get("images", {}).get(key, b""))); story.append(Spacer(1, 5))
    story.append(Paragraph("Legend: detection overlays use hazard-specific colors shown in the application.", small))
    datasets = [["Dataset", "ID", "Period/version", "Role"]] + [[_text(d.get("name")), _text(d.get("id")), _text(d.get("version_or_period", d.get("note"))), _text(d.get("role", "screening"))] for d in meta.get("datasets", [])]
    story += [PageBreak(), Paragraph("Datasets and methodology", styles["Heading2"]), Table(datasets, colWidths=[3.5*cm, 5*cm, 4*cm, 4.5*cm], style=[("BACKGROUND",(0,0),(-1,0),colors.lightgrey),("GRID",(0,0),(-1,-1),.25,colors.grey)]), Spacer(1,8)]
    story.append(Paragraph("Fire hotspots use 1 km MODIS FIRMS pixels, confidence >= 30, and are anchored to the newest available FIRMS date. dNBR burned estimates can also respond to crop-residue burning and harvest. Water screening is a configurable distance, not a statutory setback.", body))
    story.append(Paragraph("This is an automated, satellite-derived screening report. It is not a legal determination. Findings must be verified through field inspection and official records before any enforcement action. Absence of a flagged overlap does not indicate legality.", body))
    story.append(Paragraph("Attributions: UNEP-WCMC and IUCN, Protected Planet: The World Database on Protected Areas (WDPA), used under non-commercial terms. Source: EC JRC/Google. NASA LANCE/FIRMS (https://www.earthdata.nasa.gov/data/tools/firms/citation). Hansen/UMD/Google/USGS/NASA; ESA WorldCover; contains modified Copernicus Sentinel data.", small))
    SimpleDocTemplate(out, pagesize=A4, rightMargin=1.5*cm, leftMargin=1.5*cm, topMargin=1.5*cm, bottomMargin=1.5*cm).build(story, onFirstPage=_page, onLaterPages=_page)
    return out.getvalue()
