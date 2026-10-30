"""Detailed, margin-safe, publication-grade PDF reports for completed environmental screenings."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
import os
import re
from typing import Any
import unicodedata
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
import requests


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

# EL_SEM3 inspired Color Palette
C_PRIMARY = colors.HexColor("#1A365D")       # Deep Navy
C_SECONDARY = colors.HexColor("#2B6CB0")     # Slate Blue
C_DARK_TEXT = colors.HexColor("#2D3748")     # Charcoal body
C_MUTED_TEXT = colors.HexColor("#718096")    # Muted gray
C_BORDER = colors.HexColor("#CBD5E0")        # Border grey
C_BG_LIGHT = colors.HexColor("#F7FAFC")      # Soft light background
C_HEADER_BG = colors.HexColor("#1F4E5F")     # Professional teal/navy for headers
C_DISCLAIMER_BG = colors.HexColor("#FFF5F5") # Soft red box
C_DISCLAIMER_BORDER = colors.HexColor("#FEB2B2")
C_DISCLAIMER_TEXT = colors.HexColor("#742A2A")
C_BADGE_GREEN = colors.HexColor("#22543D")
C_BADGE_GREEN_BG = colors.HexColor("#C6F6D5")
C_BADGE_ALERT = colors.HexColor("#742A2A")
C_BADGE_ALERT_BG = colors.HexColor("#FED7D7")


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas for dynamic total page count, professional running header,
    and statutory footer.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(C_MUTED_TEXT)

        # Running Header on pages after page 1
        if self._pageNumber > 1:
            self.drawString(PAGE_MARGIN, A4[1] - 1.0 * cm, "SanrakshanAI — Environmental Harm Screening Report")
            self.drawRightString(A4[0] - PAGE_MARGIN, A4[1] - 1.0 * cm, datetime.now(timezone.utc).strftime("%Y-%m-%d UTC"))
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(PAGE_MARGIN, A4[1] - 1.15 * cm, A4[0] - PAGE_MARGIN, A4[1] - 1.15 * cm)

        # Running Footer on all pages
        footer_notice = (
            "NOTICE: Automated satellite screening report. Field verification by statutory authorities is required."
        )
        self.drawString(PAGE_MARGIN, 1.0 * cm, footer_notice)
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(A4[0] - PAGE_MARGIN, 1.0 * cm, page_str)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(PAGE_MARGIN, 1.3 * cm, A4[0] - PAGE_MARGIN, 1.3 * cm)

        self.restoreState()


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
        "title": ParagraphStyle(
            "DocTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=C_PRIMARY,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=C_MUTED_TEXT,
            spaceAfter=8,
        ),
        "heading": ParagraphStyle(
            "SectionHeading",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=15,
            textColor=C_SECONDARY,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "subheading": ParagraphStyle(
            "SubHeading",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=C_PRIMARY,
            spaceBefore=6,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "body": ParagraphStyle("ReportBody", parent=base["Normal"], fontName="Helvetica", fontSize=8.5, leading=12, textColor=C_DARK_TEXT, spaceAfter=4),
        "body_bold": ParagraphStyle("ReportBodyBold", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=12, textColor=C_PRIMARY),
        "small": ParagraphStyle("ReportSmall", parent=base["Normal"], fontName="Helvetica", fontSize=7.5, leading=10, textColor=C_MUTED_TEXT),
        "cell": ParagraphStyle("ReportCell", parent=base["Normal"], fontName="Helvetica", fontSize=8, leading=11, textColor=C_DARK_TEXT, wordWrap="CJK"),
        "cell_bold": ParagraphStyle("ReportCellBold", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8, leading=11, textColor=C_PRIMARY, wordWrap="CJK"),
        "header": ParagraphStyle("ReportHeader", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8, leading=11, textColor=colors.white, wordWrap="CJK"),
        "disclaimer": ParagraphStyle("DisclaimerBox", parent=base["Normal"], fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=C_DISCLAIMER_TEXT),
    }


def _table(headers: list[str], rows: list[list[Any]], widths: list[float], styles: dict[str, ParagraphStyle]) -> Table:
    """Build a splittable, styled table that cannot exceed the printable A4 width."""
    if len(headers) != len(widths) or sum(widths) > CONTENT_WIDTH + 0.01:
        raise ValueError("Report table columns exceed the printable page width.")
    body_rows = rows or [["No data available."] + [""] * (len(headers) - 1)]
    data = [[_paragraph(item, styles["header"]) for item in headers]]
    for row in body_rows:
        row_cells = []
        for i, item in enumerate(row):
            # Bold first column for clear key-value scanning
            cell_style = styles["cell_bold"] if i == 0 else styles["cell"]
            row_cells.append(_paragraph(item, cell_style))
        data.append(row_cells)
        
    result = Table(data, colWidths=widths, repeatRows=1, splitByRow=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_BG_LIGHT]),
    ]))
    return result


def _add_table(story: list, title: str, headers: list[str], rows: list[list[Any]], widths: list[float], styles: dict[str, ParagraphStyle]) -> None:
    story += [Paragraph(title, styles["subheading"]), _table(headers, rows, widths, styles), Spacer(1, 6)]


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
        return Image(output, width=CONTENT_WIDTH, height=9 * cm, kind="proportional")
    except Exception:
        return Paragraph("Image unavailable for this analysis.", styles["body"])


def _groq_narrative(result: dict) -> tuple[dict | None, str | None]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None, "Relevant information: Groq narrative omitted (GROQ_API_KEY is not configured)."
    payload = {
        "analysis_type": result.get("analysis_type"),
        "result_title": result.get("result_title"),
        "inputs": result.get("inputs"),
        "stats": result.get("stats"),
        "legality": result.get("legality"),
    }
    system_prompt = (
        "You are an environmental analyst writing concise, factual narrative sections for a screening report. "
        "Summarize the findings and outline next actions. You must output JSON matching the requested schema."
    )
    user_prompt = f"Produce a JSON narrative with keys summary, context, actions, caveats from this data:\n{json.dumps(payload)}"
    body = {
        "model": os.getenv("GROQ_MODEL", GROQ_DEFAULT_MODEL),
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        response = requests.post(
            GROQ_ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=12,
        )
        response.raise_for_status()
        data = json.loads(response.json()["choices"][0]["message"]["content"])
        return data, None
    except Exception as exc:
        return None, f"Relevant information: Groq narrative unavailable ({exc})."


def _add_ai_narrative(story: list, narrative: dict, styles: dict[str, ParagraphStyle]) -> None:
    if "summary" in narrative:
        story.append(_paragraph(narrative["summary"], styles["body"]))
    if "context" in narrative:
        story.append(Paragraph("Context", styles["subheading"]))
        story.append(_paragraph(narrative["context"], styles["body"]))
    if "actions" in narrative:
        story.append(Paragraph("Suggested next actions", styles["subheading"]))
        actions = narrative["actions"] if isinstance(narrative["actions"], list) else [narrative["actions"]]
        for action in actions:
            story.append(_paragraph(f"- {action}", styles["body"]))
    if "caveats" in narrative:
        story.append(Paragraph("Caveats", styles["subheading"]))
        caveats = narrative["caveats"] if isinstance(narrative["caveats"], list) else [narrative["caveats"]]
        for caveat in caveats:
            story.append(_paragraph(f"- {caveat}", styles["small"]))


def _add_detection_details(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    stats = result.get("stats", {})
    if stats:
        _add_table(story, "Screening metrics and statistics", ["Metric", "Value"], [[_label(key), value] for key, value in stats.items()], [8 * cm, 10 * cm], styles)


def _add_legality(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    legality = result.get("legality", {})
    if legality.get("status") != "ok":
        story.append(_paragraph(f"Legality screening unavailable: {legality.get('error') or 'not requested'}", styles["body"]))
        return

    verdict = _display(legality.get("verdict", "SCREENING_COMPLETE"))
    is_clear = "NO_OVERLAP" in verdict
    v_bg = C_BADGE_GREEN_BG if is_clear else C_BADGE_ALERT_BG
    v_fg = C_BADGE_GREEN if is_clear else C_BADGE_ALERT
    
    verdict_style = ParagraphStyle(
        "VerdictText",
        parent=styles["body_bold"],
        fontSize=10,
        leading=13,
        textColor=v_fg
    )
    verdict_banner = Table(
        [[Paragraph(f"<b>Screening Verdict:</b> {verdict}", verdict_style)]],
        colWidths=[CONTENT_WIDTH]
    )
    verdict_banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), v_bg),
        ("BOX", (0, 0), (-1, -1), 0.5, v_fg),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(verdict_banner)
    story.append(Spacer(1, 4))

    for reason in legality.get("reasons", []):
        story.append(_paragraph(f"- {reason}", styles["body"]))
    story.append(Spacer(1, 4))

    checks = legality.get("checks", [])
    if checks:
        rows = [[c.get("label"), c.get("area_ha"), c.get("share_of_detected_pct"), c.get("note")] for c in checks]
        _add_table(story, "Statutory overlay checks", ["Layer / check", "Area (ha)", "Share (%)", "Basis and notes"], rows, [4.5 * cm, 2.3 * cm, 2.2 * cm, 9 * cm], styles)

    protected = legality.get("protected_areas", [])
    if protected:
        rows = [[p.get("name"), p.get("designation"), p.get("iucn_cat"), p.get("status_year")] for p in protected]
        _add_table(story, "Intersecting protected areas", ["Name", "Designation", "IUCN category", "Status year"], rows, [6 * cm, 5 * cm, 3.5 * cm, 3.5 * cm], styles)


def _add_contacts(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    analysis_type = result.get("analysis_type")
    contacts = [
        ["National emergency helpline", "Dial 112", "For active fires, industrial releases, life threats, or immediate emergency. ERSS routes requests to emergency services; it is the appropriate way to request nearby police or fire dispatch."]
    ]
    if analysis_type == "Air Quality Monitoring":
        contacts.append(["CPCB air-pollution complaints (Delhi-NCR)", "Email: aircomplaints.cpcb@nic.in", "For Delhi-NCR complaints, CPCB identifies this address and the Sameer App. Outside Delhi-NCR, use the relevant State Pollution Control Board's official channel."])
    if analysis_type in {"Forest Fire Detection", "Deforestation Detection", "Mine Detection"}:
        contacts.append(["State Forest Department / Divisional Forest Officer", "Verify locally", "The nearest office and contact details cannot be inferred reliably from coordinates alone. Verify the jurisdiction and contact through the relevant state government's official directory before reporting."])
    if analysis_type == "Water Quality Monitoring":
        contacts.append(["State Pollution Control Board / local water authority", "Verify locally", "Use the state authority's official directory for non-emergency pollution reports. Do not use satellite indicators alone as proof of a discharge or water-quality breach."])
    
    story.append(Paragraph("Response contacts and routing", styles["heading"]))
    _add_table(story, "Verified and location-sensitive contact guidance", ["Contact / authority", "Phone or email", "When and how to use it"], contacts, [5.3 * cm, 4 * cm, 8.7 * cm], styles)


def _add_methodology(story: list, result: dict, styles: dict[str, ParagraphStyle]) -> None:
    meta = result.get("meta", {})
    story += [PageBreak(), Paragraph("Methods, datasets, and limitations", styles["heading"])]
    _add_table(story, "Input and processing settings", ["Item", "Value"], [[_label(key), value] for key, value in result.get("inputs", {}).items()] + [["Thresholds", meta.get("thresholds")], ["Data availability", meta.get("data_limits")]], [6 * cm, 12 * cm], styles)
    _add_table(story, "Datasets used", ["Dataset", "Identifier", "Period / version", "Role"], [[item.get("name"), item.get("id"), item.get("version_or_period", item.get("note")), item.get("role", "screening")] for item in meta.get("datasets", [])], [4.2 * cm, 5.2 * cm, 4.2 * cm, 4.4 * cm], styles)
    
    # Methodological caveats box
    method_box = (
        "<b>Statutory Caveat:</b> This is an automated satellite-derived screening report, not a legal determination "
        "or enforcement notice. Verify material findings through field inspection, authoritative records, and the "
        "competent local authority. A non-flagged screening result does not establish legality or absence of harm.<br/><br/>"
        "<b>Scientific Attributions:</b> WDPA is used under non-commercial terms. Sources may include EC JRC/Google Global Surface Water, "
        "NASA LANCE/FIRMS, Hansen/UMD/Google/USGS/NASA, ESA WorldCover, and modified Copernicus Sentinel data. "
        "Emergency-routing information: India ERSS 112. Air-complaint routing for Delhi-NCR: CPCB."
    )
    disclaimer_table = Table([[Paragraph(method_box, styles["body"])]], colWidths=[CONTENT_WIDTH])
    disclaimer_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(disclaimer_table)


def build_report_pdf(result: dict) -> bytes:
    """Build a publication-grade, margin-safe screening report PDF."""
    out = BytesIO()
    styles = _styles()
    story: list = []
    meta = result.get("meta", {})
    inputs = result.get("inputs", {})

    # 1. Header / Title Banner
    story.append(Paragraph("ENVIRONMENTAL HARM SCREENING REPORT", styles["title"]))
    report_id = _display(meta.get("report_id"))
    gen_time = _display(meta.get("generated_utc") or datetime.now(timezone.utc).isoformat())
    story.append(Paragraph(
        f"<b>Official Report ID:</b> {report_id} &nbsp;|&nbsp; <b>UTC Timestamp:</b> {gen_time}",
        styles["subtitle"],
    ))

    # 2. Statutory Legal Warning Box (EL_SEM3 style)
    disclaimer_text = (
        "<b>LEGAL SCREENING NOTICE:</b> This is an automated, satellite-derived screening report. "
        "It does NOT constitute a definitive statutory determination or judicial finding of illegal conduct. "
        "Absence of flagged overlap does not indicate legality. Findings must be verified through field "
        "inspection and competent statutory records before any enforcement action."
    )
    disclaimer_table = Table([[Paragraph(disclaimer_text, styles["disclaimer"])]], colWidths=[CONTENT_WIDTH])
    disclaimer_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_DISCLAIMER_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, C_DISCLAIMER_BORDER),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(disclaimer_table)
    story.append(Spacer(1, 8))

    # 3. Report Identification / Geospatial Parameters Table
    _add_table(story, "1. Target & Geospatial Parameters", ["Item", "Value"], [
        ["Report ID", meta.get("report_id")],
        ["Generated (UTC)", meta.get("generated_utc")],
        ["Hazard Analysis Type", result.get("analysis_type")],
        ["Target Location", f"{_display(inputs.get('latitude'), 6)}, {_display(inputs.get('longitude'), 6)}"],
        ["Screening Radius", f"{_display(inputs.get('radius_meters'), 0)} m"],
        ["Analysis Window", inputs.get("window_days", "Dataset-specific")],
    ], [5.5 * cm, 12.5 * cm], styles)

    # 4. Optional AI Narrative Summary
    narrative, narrative_error = _groq_narrative(result)
    if narrative:
        story.append(Paragraph("2. Narrative Assessment", styles["heading"]))
        _add_ai_narrative(story, narrative, styles)
        story.append(Spacer(1, 4))
    elif narrative_error:
        story.append(_paragraph(narrative_error, styles["small"]))

    # 5. Detection Findings & Legality
    story.append(Paragraph("3. Findings & Evidence", styles["heading"]))
    _add_detection_details(story, result, styles)
    _add_legality(story, result, styles)
    _add_contacts(story, result, styles)

    # 6. Satellite Imagery Evidence
    images = result.get("images", {})
    if images:
        story += [PageBreak(), Paragraph("4. Earth Observation Satellite Imagery", styles["heading"])]
        for label, key in (("Source Composite Scene", "original_png"), (result.get("result_title", "Analytical Detection Result"), "detection_png")):
            story += [Paragraph(label, styles["subheading"]), _image(images.get(key), styles), Spacer(1, 7)]

    # 7. Methodology & Datasets
    _add_methodology(story, result, styles)

    # Document Template with dynamic NumberedCanvas
    doc = SimpleDocTemplate(
        out,
        pagesize=A4,
        rightMargin=PAGE_MARGIN,
        leftMargin=PAGE_MARGIN,
        topMargin=PAGE_MARGIN,
        bottomMargin=1.8 * cm,
        title="Environmental Harm Screening Report",
        author="SanrakshanAI",
        allowSplitting=1,
    )
    doc.build(story, canvasmaker=NumberedCanvas)
    return out.getvalue()
