"""Quality-first full-resolution tiled image-to-paint-by-numbers pipeline."""
from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from engine.detail import detect_detail_zones, make_detail_preview
from engine.models import PaintByNumbersResult, PipelineSettings
from engine.pipeline import (
    _adaptive_superpixels,
    _build_regions,
    _connected_regions,
    _lab_palette,
)
from engine.render import render_numbered_template
from engine.semantic import DEFAULT_SEMANTIC_PROMPTS, run_global_semantics
from engine.tiling import make_overlapping_tiles, tile_blend_window


def _merge_semantic_priority(
    base_detail_mask: np.ndarray,
    semantic_masks: dict[str, np.ndarray],
) -> tuple[np.ndarray, int, dict[str, float]]:
    combined = base_detail_mask.copy()
    coverage: dict[str, float] = {}
    for name, mask in semantic_masks.items():
        if mask.shape != base_detail_mask.shape:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (base_detail_mask.shape[1], base_detail_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        combined |= mask
        coverage[name] = round(float(mask.mean()) * 100.0, 3)
    return combined, len(semantic_masks), coverage


def _tile_colour_prediction(
    tile_rgb: np.ndarray,
    tile_lab: np.ndarray,
    tile_detail_mask: np.ndarray,
    palette_lab: np.ndarray,
    settings: PipelineSettings,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Create one tile's palette-index map and per-pixel colour confidence."""
    filtered = cv2.bilateralFilter(tile_rgb, d=7, sigmaColor=32, sigmaSpace=32)
    segments, base_count, detail_count = _adaptive_superpixels(
        filtered, tile_detail_mask, settings
    )
    segment_count = int(segments.max()) + 1
    flat_segments = segments.ravel()
    segment_sizes = np.bincount(flat_segments, minlength=segment_count)
    segment_means = np.stack(
        [
            np.bincount(
                flat_segments,
                weights=tile_lab[:, :, channel].ravel(),
                minlength=segment_count,
            )
            / np.maximum(segment_sizes, 1)
            for channel in range(3)
        ],
        axis=1,
    )

    distances = (
        (segment_means[:, None, :] - palette_lab[None, :, :]) ** 2
    ).sum(axis=2)
    nearest = distances.argmin(axis=1).astype(np.uint16)
    if distances.shape[1] > 1:
        two_best = np.partition(distances, kth=1, axis=1)[:, :2]
        best_distance = two_best.min(axis=1)
        second_distance = two_best.max(axis=1)
        confidence = (
            (second_distance - best_distance) / (second_distance + 1e-6)
        ).astype(np.float32)
    else:
        confidence = np.ones(segment_count, dtype=np.float32)

    colour_map = nearest[segments]
    confidence_map = confidence[segments]
    return colour_map, confidence_map, base_count, detail_count


def generate_quality_first(
    image_rgb: np.ndarray,
    settings: PipelineSettings | None = None,
    *,
    tile_size: int = 768,
    overlap: int = 192,
    use_sam3: bool = True,
    sam3_repository: str = "models/sam3",
    sam3_checkpoint: str = "models/sam3.pt",
    semantic_prompts: tuple[str, ...] = DEFAULT_SEMANTIC_PROMPTS,
) -> PaintByNumbersResult:
    """Process original-resolution overlapping tiles against one global palette.

    Global semantic masks and the palette are generated once. Each local tile
    predicts labels from that same palette; overlap confidence blending then
    creates one source-resolution colour map before connected-region cleanup.
    """
    started = time.perf_counter()
    settings = settings or PipelineSettings(detail_level="Very high")
    settings.validate()

    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")
    if image_rgb.size == 0:
        raise ValueError("The uploaded image is empty.")

    # Critical difference from the baseline: never downscale the source here.
    source = np.ascontiguousarray(np.clip(image_rgb, 0, 255).astype(np.uint8))
    height, width = source.shape[:2]

    semantic_masks, semantic_stats = run_global_semantics(
        source,
        repository_path=sam3_repository,
        checkpoint_path=sam3_checkpoint,
        enabled=use_sam3,
        prompts=semantic_prompts,
    )
    texture_detail_mask, face_boxes = detect_detail_zones(
        source, face_detection=settings.face_detection
    )
    detail_mask, semantic_class_count, semantic_coverage = _merge_semantic_priority(
        texture_detail_mask, semantic_masks
    )

    # One global CIELAB palette for every tile. Detail zones are deliberately
    # oversampled so small hair/face/button colours can participate.
    source_lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    palette_lab, palette_rgb = _lab_palette(
        source_lab, settings.palette_size, settings.random_state, detail_mask
    )

    tiles = make_overlapping_tiles(height, width, tile_size, overlap)
    global_colour_map = np.zeros((height, width), dtype=np.uint16)
    best_score = np.full((height, width), -1.0, dtype=np.float32)
    tile_stats: list[dict[str, Any]] = []
    total_base_segments = 0
    total_detail_segments = 0

    for tile in tiles:
        ys, xs = tile.slices
        tile_rgb = source[ys, xs]
        tile_lab = source_lab[ys, xs]
        tile_detail = detail_mask[ys, xs]

        local_colour, local_confidence, base_count, detail_count = _tile_colour_prediction(
            tile_rgb, tile_lab, tile_detail, palette_lab, settings
        )
        spatial_weight = tile_blend_window(tile, height, width, overlap)
        # Ambiguous pixels are still retained, but confident local assignments
        # win within tile overlaps. The small floor prevents zero-weight holes.
        local_weight = spatial_weight * (0.15 + 0.85 * local_confidence)
        local_weight *= np.where(tile_detail, 1.08, 1.0).astype(np.float32)

        global_scores = best_score[ys, xs]
        replace = local_weight > global_scores
        global_colour_map[ys, xs][replace] = local_colour[replace]
        global_scores[replace] = local_weight[replace]

        total_base_segments += base_count
        total_detail_segments += detail_count
        tile_stats.append({
            "tile": tile.index,
            "x": tile.x0,
            "y": tile.y0,
            "width": tile.width,
            "height": tile.height,
            "base_superpixels": base_count,
            "detail_superpixels": detail_count,
        })

    # Defensive fallback for any unassigned pixel (should be zero with the
    # coverage planner); assign it against the shared global palette.
    uncovered = best_score < 0
    if np.any(uncovered):
        pixels = source_lab[uncovered]
        distances = ((pixels[:, None, :] - palette_lab[None, :, :]) ** 2).sum(axis=2)
        global_colour_map[uncovered] = distances.argmin(axis=1).astype(np.uint16)

    region_map, region_color = _connected_regions(
        global_colour_map,
        source_lab,
        settings.minimum_region_area,
        detail_mask,
    )
    regions, final_colour_map = _build_regions(region_map, region_color)
    palette_rgb = np.asarray(palette_rgb, dtype=np.uint8)
    colour_preview = palette_rgb[final_colour_map].astype(np.uint8)
    template = render_numbered_template((height, width), regions)
    detail_preview = make_detail_preview(source, detail_mask, face_boxes)
    omitted = sum(region.label_font_size <= 0 for region in regions)
    elapsed = time.perf_counter() - started

    return PaintByNumbersResult(
        source_rgb=source,
        preview_rgb=colour_preview,
        template_rgb=template,
        detail_preview_rgb=detail_preview,
        detail_mask=detail_mask,
        face_boxes=face_boxes,
        region_map=region_map,
        color_map=final_colour_map,
        palette_rgb=palette_rgb,
        regions=regions,
        image_width=width,
        image_height=height,
        requested_palette_size=settings.palette_size,
        actual_palette_size=len(palette_rgb),
        omitted_label_count=omitted,
        settings=settings,
        metrics={
            "processing_seconds": round(elapsed, 3),
            "regions": len(regions),
            "labelled_regions": len(regions) - omitted,
            "faces_detected": len(face_boxes),
            "detail_coverage_percent": round(float(detail_mask.mean()) * 100.0, 2),
            "original_resolution_preserved": True,
            "tiles_processed": len(tiles),
            "tile_size": tile_size,
            "tile_overlap": overlap,
            "base_superpixels": total_base_segments,
            "detail_superpixels": total_detail_segments,
            "semantic_backend": semantic_stats.get("backend", "none"),
            "semantic_status": semantic_stats.get("status", "unknown"),
            "semantic_precision": semantic_stats.get("precision", "n/a"),
            "semantic_prompts_run": semantic_stats.get("prompt_count", 0),
            "semantic_instances_found": semantic_stats.get("instances_found", 0),
            "semantic_inference_width": semantic_stats.get("inference_width", 0),
            "semantic_inference_height": semantic_stats.get("inference_height", 0),
            "semantic_classes_found": semantic_class_count,
            "semantic_coverage_percent": semantic_coverage,
            "semantic_message": semantic_stats.get("message", ""),
            "uncovered_pixels": int(uncovered.sum()),
            "tile_details": tile_stats,
        },
    )
