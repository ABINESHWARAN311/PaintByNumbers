# PaintByNumbers

A local, GPU-accelerated photo-to-paint-by-numbers application.

Transform portraits, landscapes, animals, buildings, objects and other photographs into numbered colouring templates with a perceptual colour palette, editable regions, reconstructed preview and print-ready exports.

## Project status

The first milestone establishes a runnable local Streamlit interface and a deterministic image-processing baseline. SAM 2.1 is planned as an optional segmentation enhancement; the baseline does not require model weights or network access at runtime.

## Planned capabilities

- Upload common image formats.
- Choose a palette size (including 36 and 48 colours).
- Generate numbered regions with closed boundaries.
- Inspect the colour palette and reconstructed preview.
- Export SVG and print-ready PDF templates.
- Add manual region editing and advanced SAM-assisted segmentation in later milestones.

## Local development

See [INSTALLATION.md](docs/INSTALLATION.md) for Windows setup instructions.

## License

A license has not yet been selected. Until one is added, all rights are reserved by the repository owner.
