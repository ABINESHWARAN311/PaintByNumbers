import xml.etree.ElementTree as ET
import numpy as np
from engine.exporters import export_pdf, export_svg
from engine.models import PipelineSettings
from engine.pipeline import generate_paint_by_numbers

def _result():
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[:48, :] = (230, 70, 60)
    image[48:, :] = (40, 130, 210)
    return generate_paint_by_numbers(image, PipelineSettings(palette_size=4, superpixel_count=100, minimum_region_area=5, max_dimension=512))

def test_svg_is_well_formed_and_sized():
    svg = export_svg(_result(), "A4")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert root.attrib["width"].endswith("mm")

def test_pdf_has_pdf_signature():
    pdf = export_pdf(_result(), "A4")
    assert pdf.startswith(b"%PDF-")
