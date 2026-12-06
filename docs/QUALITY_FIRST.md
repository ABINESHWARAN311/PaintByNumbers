# Quality-first processing architecture

## Default mode

Quality-first is the default. It keeps the uploaded source image at its original dimensions and processes overlapping crops. The original image is not globally resized before the tile stage.

## Processing sequence

1. **Global semantic pass (optional SAM 3):** run open-vocabulary text prompts once against a reduced copy for scene-level context. Returned masks are resized back to original-image coordinates. The application never silently claims SAM 3 ran when its repository or authorised checkpoint is missing.
2. **Global detail map:** combine semantic masks with OpenCV frontal-face detection and local texture / edge responses. Face regions are extended upwards towards hair and downwards towards the neckline.
3. **Global palette:** sample the original-resolution image in CIELAB. Detail-priority pixels receive extra representation. One palette is shared across every crop.
4. **Overlapping original-resolution crops:** crop windows are generated with a configurable overlap. Each crop runs SLIC and an additional masked-SLIC pass within detail-priority pixels.
5. **Per-crop palette assignment:** superpixel means are matched to the shared global Lab palette. A per-pixel confidence is derived from the distance margin between the nearest and second-nearest palette colours.
6. **Overlap reconciliation:** tile predictions are weighted by distance from the crop boundary and palette confidence. The strongest prediction is retained for each source pixel. Pixels at the true outer image border are not down-weighted.
7. **Global region reconstruction:** the stitched palette-index image goes through connected-component extraction, tiny-region cleanup (with detail-zone protection), contour extraction and number placement.
8. **Exports:** the same SVG, PDF and PNG exporters consume the reconstructed original-resolution result.

## SAM 3 setup (optional)

The global semantic adapter expects:

- SAM 3 source checkout at models/sam3/
- Authorised image checkpoint at models/sam3.pt
- SAM 3 package dependencies installed into the active Python environment

The official SAM 3 repository currently documents Python 3.12+, PyTorch 2.7+ and CUDA 12.6+. Its model checkpoint requires access approval on Hugging Face. The repository/model is under Meta's SAM License; review that license before redistribution or commercial use.

From the repository root in PowerShell:

    git clone https://github.com/facebookresearch/sam3.git models/sam3
    python -m pip install -e .\models\sam3
    hf auth login
    hf download facebook/sam3 sam3.pt --local-dir models

The download command requires the user to have accepted the model access terms. Keep model source and weights out of Git; .gitignore already excludes the models/ folder.

If SAM 3 is not installed or the checkpoint is absent, the quality-first pipeline still works with local face/texture priority and overlapping crops. The UI reports that semantic masks were skipped rather than implying the model ran.

## DINOv3 status

DINOv3 is not required in this milestone. It provides dense visual features, not semantic masks by itself. Its official weights require separate access and are released under the DINOv3 License. A later experiment can use its local patch features to refine region affinity inside each crop; it should be benchmarked against the current edge/colour baseline before becoming a dependency.

## Crop defaults

Initial defaults are 768 px crops with 192 px overlap. These are tunable engineering defaults, not universal optima. Overlap predictions are reconciled using confidence and spatial tapering; crops are never independently quantized to separate palettes.

## Limitations

- SAM 3 prompts such as hair, face, glasses or shirt may produce no mask for some views or image types.
- Frontal-face detection can miss profiles, occluded faces and small faces.
- Texture priority can include background texture.
- Tile overlap and shared palette reduce seams and colour drift, but do not guarantee perfect object-boundary consistency. Benchmark across portraits, landscapes, animals and objects.
- Fine buttons, individual hair strands and extremely small features may still require manual editing or a specialist segmentation pass.
