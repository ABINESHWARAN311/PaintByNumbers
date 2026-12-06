"""Local Streamlit interface for PaintByNumbers."""
from __future__ import annotations
import io
import sys
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from engine.exporters import export_pdf, export_svg  # noqa: E402
from engine.models import PipelineSettings  # noqa: E402
from engine.pipeline import generate_paint_by_numbers  # noqa: E402

st.set_page_config(page_title="PaintByNumbers", page_icon="🎨", layout="wide")
st.markdown("""
<style>
:root { --ink: #202124; --muted: #667085; }
.block-container { max-width: 1440px; padding-top: 1.7rem; padding-bottom: 3rem; }
.hero { padding: 1.4rem 1.6rem; border: 1px solid #e6e8ec; border-radius: 18px; background: linear-gradient(120deg, #fafafa, #f1f4f8); margin-bottom: 1.2rem; }
.hero h1 { margin: 0; letter-spacing: -0.04em; color: var(--ink); }
.hero p { margin: .45rem 0 0; color: var(--muted); font-size: 1rem; }
.metric { border: 1px solid #e7e9ed; border-radius: 12px; padding: .85rem 1rem; background: white; }
.metric strong { display:block; font-size:1.35rem; color:var(--ink); }
.metric span { color:var(--muted); font-size:.82rem; }
.palette-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:.5rem; }
.palette-item { display:flex; gap:.55rem; align-items:center; border:1px solid #e9ebef; border-radius:9px; padding:.4rem .5rem; }
.swatch { width:25px; height:25px; border:1px solid #0002; border-radius:6px; flex-shrink:0; }
.small-muted { color:#667085; font-size:.85rem; }
</style>
<div class="hero"><h1>PaintByNumbers</h1><p>Turn any photograph into a numbered colouring template — processed locally on your machine.</p></div>
""", unsafe_allow_html=True)

def _open_upload(file) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    return np.asarray(image, dtype=np.uint8)

@st.cache_data(show_spinner=False, max_entries=3)
def _process_image(image_bytes: bytes, palette_size: int, superpixels: int, minimum_area: int, max_dimension: int, detail_level: str, face_detection: bool):
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    array = np.asarray(image, dtype=np.uint8)
    settings = PipelineSettings(
        palette_size=palette_size, superpixel_count=superpixels,
        minimum_region_area=minimum_area, max_dimension=max_dimension,
        detail_level=detail_level, face_detection=face_detection,
    )
    return generate_paint_by_numbers(array, settings)

with st.sidebar:
    st.header("Generation settings")
    palette_size = st.select_slider("Colour palette", options=[12, 18, 24, 30, 36, 42, 48, 56, 64, 72, 84, 96], value=36)
    superpixels = st.slider("Region detail", min_value=250, max_value=2500, value=1100, step=50, help="Controls the broad segmentation density before local refinement.")
    detail_level = st.select_slider("Detail preservation", options=["Balanced", "High", "Very high"], value="High", help="Adds finer superpixels in detected face and texture zones and protects their small regions from merging.")
    face_detection = st.checkbox("Detect faces automatically", value=True, help="Expands the face detail zone to include hair, facial features, neckline and shirt placket.")
    minimum_area = st.slider("Merge tiny regions outside detail zones", min_value=0, max_value=500, value=70, step=10, help="Tiny regions in protected face/texture zones are preserved. This setting applies elsewhere.")
    max_dimension = st.select_slider("Processing resolution", options=[800, 1000, 1200, 1400, 1600, 1800, 2000], value=1400)
    st.caption("The detail detector combines OpenCV face detection with local texture and edge strength. It also works on non-human images.")

st.subheader("1. Upload an image")
upload = st.file_uploader("Choose a photograph", type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"], help="Portraits, scenery, animals, buildings and objects are supported.")
if upload is None:
    st.info("Upload a photograph to generate your first paint-by-numbers template.")
    st.markdown("**A good starting image:** sharp subject boundaries, even lighting and a reasonably high resolution.")
else:
    try:
        original = _open_upload(upload)
        preview_col, detail_col = st.columns([1.4, 1])
        with preview_col: st.image(original, caption="Uploaded photograph", use_container_width=True)
        with detail_col:
            st.markdown("#### Image details")
            st.write(f"Dimensions: **{original.shape[1]} × {original.shape[0]} px**")
            st.write(f"File size: **{len(upload.getvalue()) / 1024:.1f} KB**")
            st.write(f"Requested palette: **{palette_size} colours**")
            process = st.button("Generate template", type="primary", use_container_width=True)
        if process:
            with st.spinner("Detecting detail zones, refining superpixels and building the template…"):
                st.session_state["pbn_result"] = _process_image(upload.getvalue(), palette_size, superpixels, minimum_area, max_dimension, detail_level, face_detection)
    except Exception as exc:
        st.error(f"Could not read or process this image: {exc}")
        # Keep the traceback visible during development so edge cases can be
        # diagnosed from the app instead of exposing only the exception text.
        with st.expander("Technical details for debugging"):
            st.exception(exc)

result = st.session_state.get("pbn_result")
if result is not None:
    st.divider()
    st.subheader("2. Review your result")
    metrics = [
        ("Palette colours", result.actual_palette_size),
        ("Connected regions", result.region_count),
        ("Numbered regions", result.metrics["labelled_regions"]),
        ("Faces detected", result.metrics["faces_detected"]),
        ("Detail coverage", f'{result.metrics["detail_coverage_percent"]:.1f}%'),
        ("Processing time", f'{result.metrics["processing_seconds"]:.1f}s'),
    ]
    columns = st.columns(3)
    for index, (label, value) in enumerate(metrics):
        with columns[index % 3]:
            st.markdown(f'<div class="metric"><strong>{value}</strong><span>{label}</span></div>', unsafe_allow_html=True)
    if result.omitted_label_count:
        st.warning(f"{result.omitted_label_count} very small regions were left unnumbered because there was not enough room for a legible label. Protected detail areas are less aggressively merged.")
    tab_preview, tab_template, tab_details, tab_palette = st.tabs(["Colour reconstruction", "Numbered template", "Detail priority zones", "Palette key"])
    with tab_preview:
        c1, c2 = st.columns(2)
        with c1: st.image(result.source_rgb, caption="Original", use_container_width=True)
        with c2: st.image(result.preview_rgb, caption="Reconstructed using the selected palette", use_container_width=True)
        st.caption("The reconstruction shows how the image will look when painted using the generated palette.")
    with tab_template:
        st.image(result.template_rgb, caption="Numbered region outline", use_container_width=True)
    with tab_details:
        st.image(result.detail_preview_rgb, caption="Orange tint = detail-priority area; cyan box = detected face", use_container_width=True)
        st.caption("These zones receive denser superpixels, extra representation in palette sampling and protection from tiny-region merging. The face zone extends upwards for hair and downwards towards the neckline and shirt buttons.")
    with tab_palette:
        palette_html = '<div class="palette-grid">'
        for index, hex_code in enumerate(result.palette_hex, start=1):
            palette_html += f'<div class="palette-item"><span class="swatch" style="background:{hex_code}"></span><span><b>{index}</b><br><small>{hex_code}</small></span></div>'
        st.markdown(palette_html + "</div>", unsafe_allow_html=True)
    st.subheader("3. Export for printing")
    selected_page = st.radio("Paper size for export", ["A4", "A3"], horizontal=True, key="export_page_size")
    export_col1, export_col2, export_col3 = st.columns(3)
    with export_col1: st.download_button("Download SVG", data=export_svg(result, selected_page), file_name=f"paint_by_numbers_{selected_page.lower()}.svg", mime="image/svg+xml", use_container_width=True)
    with export_col2: st.download_button("Download PDF + colour key", data=export_pdf(result, selected_page), file_name=f"paint_by_numbers_{selected_page.lower()}.pdf", mime="application/pdf", use_container_width=True)
    with export_col3:
        png_buffer = io.BytesIO()
        Image.fromarray(result.template_rgb).save(png_buffer, format="PNG", dpi=(300, 300))
        st.download_button("Download PNG preview", data=png_buffer.getvalue(), file_name="paint_by_numbers_preview.png", mime="image/png", use_container_width=True)
st.divider()
st.markdown('<p class="small-muted">Local-first processing · No image is uploaded to a cloud service by this application.</p>', unsafe_allow_html=True)
