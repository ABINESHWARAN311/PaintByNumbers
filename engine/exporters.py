"""Vector SVG and print-ready PDF exporters."""
from __future__ import annotations
from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import A3, A4, landscape, portrait
from reportlab.pdfgen import canvas
from engine.models import PaintByNumbersResult

def _page_geometry(page_size: str, width: int, height: int) -> tuple[float, float, float, float, float]:
    base = A3 if page_size.upper() == "A3" else A4
    page = landscape(base) if width > height else portrait(base)
    page_width, page_height = page
    margin = 28.0
    available_width, available_height = page_width - 2 * margin, page_height - 86.0
    scale = min(available_width / width, available_height / height)
    offset_x, offset_y = (page_width - width * scale) / 2, 42.0 + (available_height - height * scale) / 2
    return page_width, page_height, scale, offset_x, offset_y

def export_svg(result: PaintByNumbersResult, page_size: str = "A4") -> bytes:
    """Return an SVG sized to A3/A4 paper with vector region outlines and labels."""
    page_width_mm, page_height_mm = (297.0, 210.0) if page_size.upper() == "A3" else (210.0, 297.0)
    if result.image_width > result.image_height: page_width_mm, page_height_mm = page_height_mm, page_width_mm
    margin = 8.0
    scale = min((page_width_mm - 2 * margin) / result.image_width, (page_height_mm - 2 * margin) / result.image_height)
    offset_x, offset_y = (page_width_mm - result.image_width * scale) / 2, (page_height_mm - result.image_height * scale) / 2
    chunks = ['<?xml version="1.0" encoding="UTF-8"?>', f'<svg xmlns="http://www.w3.org/2000/svg" width="{page_width_mm}mm" height="{page_height_mm}mm" viewBox="0 0 {page_width_mm} {page_height_mm}">', '<rect width="100%" height="100%" fill="#FFFFFF"/>', '<g fill="none" stroke="#171717" stroke-width="0.25" stroke-linejoin="round" stroke-linecap="round">']
    for region in result.regions:
        commands: list[str] = []
        for contour in region.contours:
            if len(contour) < 3: continue
            x0, y0 = contour[0]
            commands.append(f"M {offset_x + x0 * scale:.3f} {offset_y + y0 * scale:.3f}")
            commands.extend(f"L {offset_x + x * scale:.3f} {offset_y + y * scale:.3f}" for x, y in contour[1:])
            commands.append("Z")
        if commands: chunks.append(f'<path d="{" ".join(commands)}"/>')
    chunks.append("</g>")
    chunks.append('<g fill="#111111" font-family="Arial, sans-serif" font-weight="bold" text-anchor="middle" dominant-baseline="central">')
    for region in result.regions:
        if region.label_font_size <= 0: continue
        x, y = offset_x + region.label_x * scale, offset_y + region.label_y * scale
        font_size = max(1.8, min(4.0, region.label_font_size * scale * 0.9))
        chunks.append(f'<text x="{x:.3f}" y="{y:.3f}" font-size="{font_size:.3f}">{escape(str(region.number))}</text>')
    chunks.extend(["</g>", "</svg>"])
    return "\n".join(chunks).encode("utf-8")

def export_pdf(result: PaintByNumbersResult, page_size: str = "A4") -> bytes:
    """Create a two-page, print-ready PDF: numbered outline and colour key."""
    page_width, page_height, scale, offset_x, offset_y = _page_geometry(page_size, result.image_width, result.image_height)
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=(page_width, page_height), pageCompression=1)
    pdf.setTitle("PaintByNumbers template")
    pdf.setAuthor("PaintByNumbers")
    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawCentredString(page_width / 2, page_height - 28, "PAINT BY NUMBERS")
    pdf.setFont("Helvetica", 7)
    pdf.drawCentredString(page_width / 2, page_height - 40, f"{result.image_width} × {result.image_height} px  |  {result.actual_palette_size} colours")
    pdf.setStrokeColorRGB(0.08, 0.08, 0.08)
    pdf.setLineWidth(0.45)
    for region in result.regions:
        path, has_path = pdf.beginPath(), False
        for contour in region.contours:
            if len(contour) < 3: continue
            x0, y0 = contour[0]
            path.moveTo(offset_x + float(x0) * scale, offset_y + (result.image_height - float(y0)) * scale)
            for x, y in contour[1:]: path.lineTo(offset_x + float(x) * scale, offset_y + (result.image_height - float(y)) * scale)
            path.close(); has_path = True
        if has_path: pdf.drawPath(path, stroke=1, fill=0)
        if region.label_font_size > 0:
            font_size = max(4.2, min(10.0, region.label_font_size * scale * 0.78))
            x, y = offset_x + region.label_x * scale, offset_y + (result.image_height - region.label_y) * scale
            pdf.setFont("Helvetica-Bold", font_size)
            pdf.drawCentredString(x, y - font_size * 0.32, str(region.number))
    pdf.setFont("Helvetica", 7)
    pdf.drawCentredString(page_width / 2, 18, "Print at 100% scale for the selected paper size")
    pdf.showPage()
    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawCentredString(page_width / 2, page_height - 32, "COLOUR PALETTE")
    pdf.setFont("Helvetica", 8)
    pdf.drawCentredString(page_width / 2, page_height - 46, "Match each number to its colour swatch")
    columns, margin, row_height = 3, 34.0, 24.0
    column_width = (page_width - 2 * margin) / columns
    for index, rgb in enumerate(result.palette_rgb):
        x = margin + (index % columns) * column_width
        y = page_height - 76.0 - (index // columns) * row_height
        pdf.setFillColorRGB(*(int(channel) / 255.0 for channel in rgb))
        pdf.setStrokeColorRGB(0.35, 0.35, 0.35)
        pdf.rect(x, y - 4, 16, 13, fill=1, stroke=1)
        pdf.setFillColorRGB(0.05, 0.05, 0.05)
        pdf.setFont("Helvetica-Bold", 8); pdf.drawString(x + 23, y, str(index + 1))
        pdf.setFont("Helvetica", 7); pdf.drawString(x + 42, y, "#{:02X}{:02X}{:02X}".format(*map(int, rgb)))
    pdf.save()
    return buffer.getvalue()
