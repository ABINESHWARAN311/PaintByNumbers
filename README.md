# PaintByNumbers

A local-first, quality-first photo-to-paint-by-numbers application for portraits, landscapes, animals, buildings, objects and other photographs.

## Default processing mode

Quality-first preserves the uploaded image's original resolution, performs one optional global semantic pass, creates one global perceptual colour palette, processes overlapping crops from the untouched source image, reconciles crop predictions, and produces a single numbered region map.

### Current capabilities

- Streamlit frontend for local image uploads.
- Global palette sizes including 36 and 48 colours.
- Original-resolution overlapping crop processing.
- Optional global SAM 3 text-prompt segmentation when its source and authorised local checkpoint are installed.
- Face and texture priority zones with denser local superpixels.
- One shared CIELAB palette across all crops.
- Overlap reconciliation using spatial and colour-confidence weights.
- Numbered outlines, reconstructed preview, palette key, A3/A4 SVG and PDF exports.
- Tests and GitHub Actions CI.

The local SLIC / colour assignment stages still run on CPU. SAM 3 runs on CUDA when configured. CUDA-enabled PyTorch is prepared for that model integration.

## Run locally

See docs/INSTALLATION.md and docs/QUALITY_FIRST.md.

## Model notes

SAM 3 is optional and requires authorised checkpoint access and acceptance of Meta's SAM License. DINOv3 is a candidate later enhancement for dense feature-based boundary affinity; its checkpoints have separate access and license terms. Neither model's weights are stored in Git.

## Roadmap

1. Benchmark global semantic + original-resolution overlapping crops.
2. Add DINOv3 dense feature affinity and compare boundary quality.
3. Add manual split/merge, palette reassignment and number repositioning.
4. Improve fine feature handling for hair, eyes, buttons and fabric texture.
