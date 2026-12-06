# Detail-preservation pipeline

## What changed

The pipeline now creates a detail-priority mask before palette quantization and segmentation. It combines:

1. OpenCV's bundled frontal-face Haar cascade (no separate model download). A face region is expanded above the forehead for hair and below the chin towards the collar and shirt placket.
2. Local grayscale standard deviation and Laplacian response, which highlight textured and high-frequency areas such as hair, fabric folds, small highlights and object texture.

The priority mask is used in three places:

- **Adaptive superpixels:** normal SLIC covers the whole image; a second masked-SLIC pass adds smaller superpixels only inside the priority mask.
- **Palette sampling:** 42% of the pixel sample is drawn from priority zones, helping small but important colour variations participate in palette construction.
- **Region cleanup:** small connected components inside the detail mask are protected from the tiny-region merge step.

The UI includes Balanced, High and Very high detail settings, a face-detection toggle and a Detail priority zones preview. Orange tint indicates pixels receiving extra detail priority; the cyan rectangle shows the raw face detection box.

## Limits

The built-in face detector is frontal-face oriented and can miss profiles, faces that are very small, heavily occluded or poorly lit. Texture-based prioritisation still runs when no face is found. It is a heuristic, not semantic recognition: some background texture may also receive extra detail priority.

The method preserves more local regions; it does not guarantee that every hair strand or button becomes a separate paint region. Palette size is still a hard limit on available colours, and overly small regions may be difficult to paint or label. Evaluate results across varied photographs before treating the settings as production quality.
