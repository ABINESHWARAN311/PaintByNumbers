# PaintByNumbers

A local-first photo-to-paint-by-numbers application for portraits, landscapes, animals, buildings, objects and other photographs.

The first milestone provides a Streamlit interface and a deterministic image-processing baseline: SLIC superpixels, perceptual Lab colour quantization, connected-region cleanup, numbered outlines, reconstructed colour previews, and A3/A4 SVG/PDF exports.

## Current status

- Works locally without cloud APIs or model downloads.
- Supports selectable colour palettes, including 36 and 48 colours.
- Exports vector SVG and a two-page PDF (numbered template + colour key).
- Includes a test suite and GitHub Actions workflow.
- CUDA-enabled PyTorch installation is documented for the planned SAM 2.1 GPU-assisted segmentation stage. The current SLIC/K-means baseline itself runs on CPU.

## Run locally

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for Windows setup and launch instructions.

## Roadmap

1. Improve segmentation quality using semantic/object-aware masks (optional SAM 2.1).
2. Add interactive manual region split/merge and number repositioning.
3. Improve label placement, small-region handling and print validation.
4. Benchmark quality across portraits, scenery, animals and everyday objects.

## License

A license has not yet been selected. Until one is added, all rights are reserved by the repository owner.
