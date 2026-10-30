"""Modern, publication-grade PDF renderer for completed analysis result dictionaries."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import xml.sax.saxutils as saxutils

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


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
        self.setFillColor(colors.HexColor("#718096"))

        # Running Header on pages after page 1
        if self._pageNumber > 1:
            self.drawString(42, 800, "SanrakshanAI — Environmental Harm Screening Report")
            self.drawRightString(A4[0] - 42, 800, datetime.now(timezone.utc).strftime("%Y-%m-%d UTC"))
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(42, 794, A4[0] - 42, 794)

        # Running Footer on all pages
        footer_notice = (
            "NOTICE: Automated satellite screening report. Field verification by statutory authorities is required."
        )
        self.drawString(42, 28, footer_notice)
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(A4[0] - 42, 28, page_str)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(42, 38, A4[0] - 42, 38)

        self.restoreState()


def _text(value) -> str:
    if value is None:
        return "n/a"
    val_str = str(value).encode("latin-1", "replace").decode("latin-1")
    return saxutils.escape(val_str)


def _image(payload: bytes, max_width: float = 480, max_height: float = 240):
    if not payload:
        return None
    try:
        source = PILImage.open(BytesIO(payload)).convert("RGBA")
        white = PILImage.new("RGB", source.size, "white")
        white.paste(source, mask=source.getchannel("A"))
        output = BytesIO()
        white.save(output, "PNG")
        output.seek(0)
        
        # Calculate aspect ratio
        orig_w, orig_h = source.size
        ratio = min(max_width / orig_w, max_height / orig_h)
        target_w = orig_w * ratio
        target_h = orig_h * ratio
        
        return Image(output, width=target_w, height=target_h)
    except Exception:
        return None


def build_report_pdf(result: dict) -> bytes:
    """Build a publication-grade, professional screening report PDF."""
    out = BytesIO()
    
    # Page setup: A4 with 42 pt (~1.5 cm) margins
    content_width = A4[0] - 84  # 595.27 - 84 = ~511.27 pt
    
    # Color Palette adapted from EL_SEM3 styling
    c_primary = colors.HexColor("#1A365D")      # Deep Navy
    c_secondary = colors.HexColor("#2B6CB0")    # Slate Blue
    c_dark_text = colors.HexColor("#2D3748")    # Charcoal body
    c_muted_text = colors.HexColor("#718096")   # Muted gray
    c_border = colors.HexColor("#CBD5E0")       # Border grey
    c_bg_light = colors.HexColor("#F7FAFC")     # Soft light background
    c_disclaimer_bg = colors.HexColor("#FFF5F5")# Alert soft red
    c_disclaimer_border = colors.HexColor("#FEB2B2")
    c_disclaimer_text = colors.HexColor("#742A2A")
    c_badge_green = colors.HexColor("#22543D")
    c_badge_green_bg = colors.HexColor("#C6F6D5")
    c_badge_alert_bg = colors.HexColor("#FED7D7")
    c_badge_alert = colors.HexColor("#742A2A")

    # Typography Styles
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=c_primary,
        spaceAfter=4
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=c_muted_text,
        spaceAfter=10
    )
    
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=c_secondary,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'ReportBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11.5,
        textColor=c_dark_text
    )
    
    body_bold = ParagraphStyle(
        'ReportBodyBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11.5,
        textColor=c_primary
    )
    
    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1A202C")
    )
    
    disclaimer_style = ParagraphStyle(
        'DisclaimerText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10.5,
        textColor=c_disclaimer_text
    )

    verdict_style = ParagraphStyle(
        'VerdictText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=13,
        textColor=c_primary
    )

    meta = result.get("meta", {})
    inputs = result.get("inputs", {})
    stats = result.get("stats", {})
    legality = result.get("legality", {})

    story = []

    # 1. Document Title & Subtitle Banner
    story.append(Paragraph("ENVIRONMENTAL HARM SCREENING REPORT", title_style))
    report_id = _text(meta.get("report_id"))
    gen_time = _text(meta.get("generated_utc") or datetime.now(timezone.utc).isoformat())
    story.append(Paragraph(
        f"<b>Official Report ID:</b> {report_id} &nbsp;|&nbsp; <b>UTC Timestamp:</b> {gen_time}",
        subtitle_style
    ))

    # 2. Statutory Legal Warning Box (EL_SEM3 inspired)
    disclaimer_text = (
        "<b>LEGAL SCREENING NOTICE:</b> This is an automated, satellite-derived screening report. "
        "It does NOT constitute a definitive statutory determination or judicial finding of illegal conduct. "
        "Absence of flagged overlap does not indicate legality. Findings must be verified through field "
        "inspection and competent statutory records before any enforcement action."
    )
    disclaimer_table = Table(
        [[Paragraph(disclaimer_text, disclaimer_style)]],
        colWidths=[content_width]
    )
    disclaimer_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), c_disclaimer_bg),
        ('BOX', (0, 0), (-1, -1), 0.75, c_disclaimer_border),
        ('PADDING', (0, 0), (-1, -1), 6),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(disclaimer_table)
    story.append(Spacer(1, 8))

    # 3. Incident & Target Information Table (EL_SEM3 structured 2x2 grid)
    story.append(Paragraph("1. Target &amp; Geospatial Parameters", section_heading))
    hazard_type = _text(result.get("analysis_type", "Environmental Screening"))
    lat_val = inputs.get("latitude")
    lng_val = inputs.get("longitude")
    loc_str = f"{lat_val:.6f}, {lng_val:.6f}" if isinstance(lat_val, (int, float)) and isinstance(lng_val, (int, float)) else f"{_text(lat_val)}, {_text(lng_val)}"
    radius_str = f"{_text(inputs.get('radius_meters'))} m"
    window_str = _text(inputs.get("window_days", "dataset-specific"))

    info_data = [
        [
            Paragraph("Hazard Type:", body_bold),
            Paragraph(hazard_type, body_style),
            Paragraph("Target Coordinates:", body_bold),
            Paragraph(loc_str, body_style)
        ],
        [
            Paragraph("Screening Radius:", body_bold),
            Paragraph(radius_str, body_style),
            Paragraph("Analysis Window:", body_bold),
            Paragraph(window_str, body_style)
        ]
    ]
    col_w_info = [90, (content_width - 180) / 2, 100, (content_width - 180) / 2 - 10]
    info_table = Table(info_data, colWidths=col_w_info)
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), c_bg_light),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('PADDING', (0, 0), (-1, -1), 5),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 8))

    # 4. Computed Metrics & Statistics
    if stats:
        story.append(Paragraph("2. Detection Metrics", section_heading))
        metric_rows = [
            [Paragraph("Metric", table_header_style), Paragraph("Value", table_header_style)]
        ]
        for k, v in stats.items():
            formatted_k = _text(str(k).replace("_", " ").title())
            formatted_v = _text(f"{v:.2f}" if isinstance(v, float) else v)
            metric_rows.append([Paragraph(formatted_k, body_style), Paragraph(formatted_v, body_bold)])

        metric_table = Table(metric_rows, colWidths=[content_width * 0.65, content_width * 0.35])
        metric_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ('GRID', (0, 0), (-1, -1), 0.5, c_border),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
            ('PADDING', (0, 0), (-1, -1), 4.5),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(metric_table)
        story.append(Spacer(1, 8))

    # 5. Legality & Boundary Screening
    story.append(Paragraph("3. Environmental &amp; Statutory Layer Screening", section_heading))
    if legality.get("status") == "ok":
        verdict = _text(legality.get("verdict", "SCREENING_COMPLETE"))
        is_clear = "NO_OVERLAP" in verdict
        v_bg = c_badge_green_bg if is_clear else c_badge_alert_bg
        v_fg = c_badge_green if is_clear else c_badge_alert
        
        verdict_banner = Table(
            [[Paragraph(f"<b>Screening Verdict:</b> <font color='{v_fg.hexval()}'>{verdict}</font>", verdict_style)]],
            colWidths=[content_width]
        )
        verdict_banner.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), v_bg),
            ('BOX', (0, 0), (-1, -1), 0.5, v_fg),
            ('PADDING', (0, 0), (-1, -1), 5),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(verdict_banner)
        story.append(Spacer(1, 4))

        for reason in legality.get("reasons", []):
            story.append(Paragraph(f"• {_text(reason)}", body_style))
        if legality.get("reasons"):
            story.append(Spacer(1, 4))

        checks = legality.get("checks", [])
        if checks:
            col_widths = [115, 60, 50, content_width - 225]
            check_rows = [
                [
                    Paragraph("Check", table_header_style),
                    Paragraph("Area (ha)", table_header_style),
                    Paragraph("Share", table_header_style),
                    Paragraph("Note", table_header_style)
                ]
            ]
            for c in checks:
                area_txt = _text(c.get("area_ha"))
                share_txt = _text(c.get("share_of_detected_pct"))
                check_rows.append([
                    Paragraph(_text(c.get("label")), body_bold),
                    Paragraph(area_txt, body_style),
                    Paragraph(share_txt, body_style),
                    Paragraph(_text(c.get("note")), body_style)
                ])

            checks_table = Table(check_rows, colWidths=col_widths)
            checks_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ('GRID', (0, 0), (-1, -1), 0.5, c_border),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
                ('PADDING', (0, 0), (-1, -1), 4),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ]))
            story.append(checks_table)
            story.append(Spacer(1, 4))

        if legality.get("protected_areas"):
            pa_names = ", ".join(p.get("name", "Unnamed") for p in legality["protected_areas"])
            story.append(Paragraph(f"<b>Intersecting protected areas (up to 20):</b> {_text(pa_names)}", body_style))
    else:
        err_msg = _text(legality.get("error") or "not requested")
        story.append(Paragraph(f"<b>Legality screening status:</b> {err_msg}", body_style))
    
    story.append(Spacer(1, 8))

    # 6. Satellite & Analytical Imagery
    images_dict = result.get("images", {})
    orig_img = _image(images_dict.get("original_png", b""), max_width=230, max_height=210)
    det_img = _image(images_dict.get("detection_png", b""), max_width=230, max_height=210)

    if orig_img or det_img:
        img_section = []
        img_section.append(Paragraph("4. Earth Observation Satellite Evidence", section_heading))
        img_table_data = [
            [
                Paragraph("<b>Original Satellite Scene</b>", body_bold),
                Paragraph("<b>Analytical Detection Overlay</b>", body_bold)
            ],
            [
                orig_img if orig_img else Paragraph("Original image unavailable", body_style),
                det_img if det_img else Paragraph("Detection image unavailable", body_style)
            ]
        ]
        img_table = Table(img_table_data, colWidths=[content_width / 2, content_width / 2])
        img_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('PADDING', (0, 0), (-1, -1), 4),
            ('BOX', (0, 0), (-1, -1), 0.5, c_border),
        ]))
        img_section.append(img_table)
        img_section.append(Spacer(1, 4))
        img_section.append(Paragraph(
            "<i>Legend: Detection overlays depict machine-screened anomalies using hazard-specific spectral criteria.</i>",
            body_style
        ))
        story.append(KeepTogether(img_section))

    # 7. Datasets, Methodology & Scientific Attributions (Page 2)
    datasets = meta.get("datasets", [])
    if datasets or True:
        story.append(PageBreak())
        story.append(Paragraph("5. Datasets &amp; Methodological Attributions", section_heading))
        
        if datasets:
            col_w_ds = [110, 150, 130, content_width - 390]
            ds_rows = [
                [
                    Paragraph("Dataset", table_header_style),
                    Paragraph("Identifier", table_header_style),
                    Paragraph("Period / Version", table_header_style),
                    Paragraph("Screening Role", table_header_style)
                ]
            ]
            for d in datasets:
                ds_rows.append([
                    Paragraph(_text(d.get("name")), body_bold),
                    Paragraph(_text(d.get("id")), body_style),
                    Paragraph(_text(d.get("version_or_period", d.get("note"))), body_style),
                    Paragraph(_text(d.get("role", "screening")), body_style)
                ])

            ds_table = Table(ds_rows, colWidths=col_w_ds)
            ds_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ('GRID', (0, 0), (-1, -1), 0.5, c_border),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
                ('PADDING', (0, 0), (-1, -1), 4.5),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ]))
            story.append(ds_table)
            story.append(Spacer(1, 8))

        # Scientific constraints & caveats (EL_SEM3 structured callout)
        method_notes = (
            "<b>Screening Constraints:</b> Fire hotspots use 1 km MODIS FIRMS pixels (confidence &ge; 30) "
            "anchored to the newest available FIRMS observation date. dNBR burned estimates can also respond "
            "to agricultural crop-residue burning and seasonal harvests. Water screening buffers represent a "
            "configurable analytic screening distance, not a statutory setback.<br/><br/>"
            "<b>Formal Attributions:</b> UNEP-WCMC and IUCN, Protected Planet: The World Database on Protected Areas (WDPA), "
            "used under non-commercial terms. Source: EC JRC/Google. NASA LANCE/FIRMS (https://www.earthdata.nasa.gov/data/tools/firms/citation). "
            "Hansen/UMD/Google/USGS/NASA; ESA WorldCover; contains modified Copernicus Sentinel data."
        )
        caveat_table = Table(
            [[Paragraph(method_notes, body_style)]],
            colWidths=[content_width]
        )
        caveat_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), c_bg_light),
            ('BOX', (0, 0), (-1, -1), 0.5, c_border),
            ('PADDING', (0, 0), (-1, -1), 8),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        story.append(caveat_table)

    # Build the document using NumberedCanvas
    doc = SimpleDocTemplate(
        out,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=46,
        bottomMargin=46
    )
    doc.build(story, canvasmaker=NumberedCanvas)
    return out.getvalue()
