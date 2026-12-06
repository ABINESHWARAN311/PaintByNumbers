"""Local Streamlit interface for PaintByNumbers."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.exporters import export_pdf, export_svg  # noqa: E402
from engine.models import PipelineSettings  # noqa: E402
from engine.quality_pipeline import generate_quality_first  # noqa: E402

st.set_page_config(page_title="PaintByNumbers", page_icon="🎨", layout="wide")
st.markdown("""
<style>
:root { --ink: #202124; --muted: #667085; }
.block-container { max-width: 1480px; padding-top: 1.5rem; padding-bottom: 3rem; }
.hero { padding: 1.45rem 1.7rem; border: 1px solid #e6e8ec; border-radius: 18px;
        background: linear-gradient(120deg, #fafafa, #f1f4f8); margin-bottom: 1.2rem; }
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
<div class="hero">
  <h1>PaintByNumbers</h1>
  <p>Quality-first conversion using global image understanding and overlapping crops at original resolution.</p>
</div>
""", unsafe_allow_html=True)


def _open_upload(file) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


@st.cache_data(show_spinner=False, max_entries=2)
def _process_image(
    image_bytes: bytes,
    palette_size: int,
    superpixels_per_tile: int,
    minimum_area: int,
    detail_level: str,
    face_detection: bool,
    tile_size: int,
    overlap: int,
    use_sam3: bool,
    semantic_prompts_text: str,
):
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    source = np.asarray(image, dtype=np.uint8)
    settings = PipelineSettings(
        palette_size=palette_size,
        superpixel_count=superpixels_per_tile,
        minimum_region_area=minimum_area,
        max_dimension=3000,
        detail_level=detail_level,
        face_detection=face_detection,
    )
    prompts = tuple(prompt.strip() for prompt in semantic_prompts_text.split(",") if prompt.strip())
    return generate_quality_first(
        source,
        settings,
        tile_size=tile_size,
        overlap=overlap,
        use_sam3=use_sam3,
        sam3_repository=ROOT / "models" / "sam3",
        sam3_checkpoint=ROOT / "models" / "sam3.pt",
        semantic_prompts=prompts,
    )


with st.sidebar:
    st.header("Quality-first settings")
    palette_size = st.select_slider("Global colour palette", options=[12, 18, 24, 30, 36, 42, 48, 56, 64, 72, 84, 96], value=48)
    superpixels = st.slider("Superpixels per tile", min_value=250, max_value=2500, value=1100, step=50, help="Local region density. Each crop uses the same global colour palette.")
    detail_level = st.select_slider("Detail preservation", options=["Balanced", "High", "Very high"], value="Very high", help="Adds finer local segmentation in detected faces, texture and semantic zones.")
    tile_size = st.select_slider("Original-resolution crop size", options=[512, 640, 768, 896, 1024], value=768, help="Each crop is processed at its original pixel resolution.")
    overlap = st.select_slider("Crop overlap", options=[64, 96, 128, 160, 192, 224, 256], value=192, help="Overlap is reconciled using spatial and colour-confidence weights.")
    minimum_area = st.slider("Merge tiny regions outside detail zones", min_value=0, max_value=500, value=70, step=10)
    face_detection = st.checkbox("Detect faces automatically", value=True)
    use_sam3 = st.checkbox("Use SAM 3 global semantic masks when configured", value=True, help="Requires SAM 3 source and an authorised local checkpoint in the models folder.")
    semantic_prompts_text = st.text_area("Global semantic prompts", value="person, face, hair, shirt, trousers, glasses, animal, building, plant, vehicle", height=90, help="Comma-separated text concepts sent to SAM 3 during global analysis.")
    st.caption("Quality-first keeps original dimensions. A single global palette is shared by every overlapping crop.")

if overlap >= tile_size // 2:
    st.error("Crop overlap must be less than half the crop size. Reduce overlap or increase crop size.")
    st.stop()

st.subheader("1. Upload an image")
upload = st.file_uploader("Choose a high-quality photograph", type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"], help="Portraits, scenery, animals, buildings and objects are supported.")

if upload is None:
    st.info("Upload a photograph to generate a full-resolution paint-by-numbers template.")
    st.markdown("**Quality-first workflow:** global semantic analysis → overlapping original-resolution crops → one shared colour palette → global boundary reconciliation.")
else:
    try:
        original = _open_upload(upload)
        left, right = st.columns([1.4, 1])
        with left:
            st.image(original, caption="Original photograph — retained at full resolution", use_container_width=True)
        with right:
            st.markdown("#### Source details")
            st.write(f"Dimensions: **{original.shape[1]} × {original.shape[0]} px**")
            st.write(f"Pixels: **{original.shape[1] * original.shape[0]:,}**")
            st.write(f"File size: **{len(upload.getvalue()) / 1024:.1f} KB**")
            st.write(f"Global palette: **{palette_size} colours**")
            st.write(f"Crop / overlap: **{tile_size} / {overlap} px**")
            process = st.button("Generate quality-first template", type="primary", use_container_width=True)

        if process:
            try:
                with st.spinner("Analysing the complete image, processing overlapping original-resolution crops and reconciling regions…"):
                    st.session_state["pbn_result"] = _process_image(
                        upload.getvalue(), palette_size, superpixels, minimum_area,
                        detail_level, face_detection, tile_size, overlap,
                        use_sam3, semantic_prompts_text,
                    )
            except Exception as exc:
                st.error(f"Could not process this image: {exc}")
                with st.expander("Technical details for debugging"):
                    st.exception(exc)
    except Exception as exc:
        st.error(f"Could not read this image: {exc}")

result = st.session_state.get("pbn_result")
if result is not None:
    st.divider()
    st.subheader("2. Quality-first processing report")
    metrics = [
        ("Palette colours", result.actual_palette_size),
        ("Connected regions", result.region_count),
        ("Crops processed", result.metrics.get("tiles_processed", 0)),
        ("Faces detected", result.metrics.get("faces_detected", 0)),
        ("Detail coverage", f'{result.metrics.get("detail_coverage_percent", 0):.1f}%'),
        ("Processing time", f'{result.metrics.get("processing_seconds", 0):.1f}s'),
    ]
    columns = st.columns(3)
    for index, (label, value) in enumerate(metrics):
        with columns[index % 3]:
            st.markdown(f'<div class="metric"><strong>{value}</strong><span>{label}</span></div>', unsafe_allow_html=True)

    semantic_status = result.metrics.get("semantic_status", "unknown")
    semantic_backend = result.metrics.get("semantic_backend", "none")
    if semantic_status == "available":
        st.success(
            f"Global semantic stage: {semantic_backend} · "
            f"{result.metrics.get('semantic_classes_found', 0)} prompt classes · "
            f"{result.metrics.get('semantic_instances_found', 0)} instances · "
            f"{result.metrics.get('semantic_precision', 'n/a')} precision · "
            f"{result.metrics.get('semantic_prompts_run', 0)} prompts."
        )
    elif semantic_status == "not configured":
        st.info("SAM 3 is not configured yet. The full-resolution tile pipeline and texture/face priority are active; semantic object masks were skipped. " + result.metrics.get("semantic_message", ""))
    elif semantic_status == "error":
        st.warning("SAM 3 could not run; the pipeline completed with the classical fallback. " + result.metrics.get("semantic_message", ""))
    elif semantic_status == "disabled":
        st.info("SAM 3 global semantic analysis is disabled; the original-resolution tile pipeline remains active.")

    if result.metrics.get("original_resolution_preserved"):
        st.caption(
            f"Original resolution preserved: {result.image_width} × {result.image_height} px · "
            f"{result.metrics.get('tile_size')} px crops · "
            f"{result.metrics.get('tile_overlap')} px overlap · "
            f"{result.metrics.get('detail_superpixels', 0):,} detail superpixels added across all crops."
        )
    if result.omitted_label_count:
        st.warning(f"{result.omitted_label_count} small regions were left without numbers because there was not enough interior space for a legible label.")

    tab_preview, tab_template, tab_details, tab_palette, tab_tiles = st.tabs(["Colour reconstruction", "Numbered template", "Detail / semantic zones", "Global palette", "Crop report"])
    with tab_preview:
        c1, c2 = st.columns(2)
        with c1:
            st.image(result.source_rgb, caption="Original", use_container_width=True)
        with c2:
            st.image(result.preview_rgb, caption="Reconstructed with one global palette", use_container_width=True)
        st.caption("All crops use the same global palette. Overlapping predictions are reconciled before connected regions are generated.")
    with tab_template:
        st.image(result.template_rgb, caption="Numbered region outline", use_container_width=True)
    with tab_details:
        st.image(result.detail_preview_rgb, caption="Orange tint = detail-priority pixels; cyan rectangle = detected face", use_container_width=True)
        st.caption("Detail zones receive denser crop-level segmentation and protection from tiny-region merging. When SAM 3 is configured, its global concept masks are included in these zones.")
    with tab_palette:
        palette_html = '<div class="palette-grid">'
        for index, hex_code in enumerate(result.palette_hex, start=1):
            palette_html += f'<div class="palette-item"><span class="swatch" style="background:{hex_code}"></span><span><b>{index}</b><br><small>{hex_code}</small></span></div>'
        st.markdown(palette_html + "</div>", unsafe_allow_html=True)
    with tab_tiles:
        st.write("**Global reconciliation summary**")
        st.write(f"Tile predictions with uncovered source pixels: **{result.metrics.get('uncovered_pixels', 0)}**")
        st.write(f"Base superpixels across crops: **{result.metrics.get('base_superpixels', 0):,}**")
        st.write(f"Additional detail superpixels: **{result.metrics.get('detail_superpixels', 0):,}**")
        tile_rows = result.metrics.get("tile_details", [])
        if tile_rows:
            st.dataframe(tile_rows, use_container_width=True, hide_index=True)
        coverage = result.metrics.get("semantic_coverage_percent", {})
        if coverage:
            st.write("**SAM 3 mask coverage by prompt**")
            st.json(coverage)

    st.subheader("3. Export for printing")
    selected_page = st.radio("Paper size for export", ["A4", "A3"], horizontal=True, key="export_page_size")
    export_col1, export_col2, export_col3 = st.columns(3)
    with export_col1:
        st.download_button("Download SVG", data=export_svg(result, selected_page), file_name=f"paint_by_numbers_{selected_page.lower()}.svg", mime="image/svg+xml", use_container_width=True)
    with export_col2:
        st.download_button("Download PDF + colour key", data=export_pdf(result, selected_page), file_name=f"paint_by_numbers_{selected_page.lower()}.pdf", mime="application/pdf", use_container_width=True)
    with export_col3:
        png_buffer = io.BytesIO()
        Image.fromarray(result.template_rgb).save(png_buffer, format="PNG", dpi=(300, 300))
        st.download_button("Download PNG preview", data=png_buffer.getvalue(), file_name="paint_by_numbers_preview.png", mime="image/png", use_container_width=True)

st.divider()
st.markdown('<p class="small-muted">Local-first processing · Source images remain on your machine. SAM 3 runs locally when its code and authorised weights are installed.</p>', unsafe_allow_html=True)
