import numpy as np

from engine.models import PipelineSettings
from engine.quality_pipeline import generate_quality_first
from engine.tiling import make_overlapping_tiles, tile_coverage_count


def test_overlapping_tiles_cover_full_image_and_overlap():
    height, width = 850, 1130
    tiles = make_overlapping_tiles(height, width, tile_size=384, overlap=96)
    coverage = tile_coverage_count(height, width, tiles)
    assert len(tiles) > 1
    assert int(coverage.min()) >= 1
    assert int(coverage.max()) > 1


def test_tile_planner_handles_image_smaller_than_tile():
    tiles = make_overlapping_tiles(180, 220, tile_size=512, overlap=128)
    assert len(tiles) == 1
    assert (tiles[0].x0, tiles[0].y0, tiles[0].x1, tiles[0].y1) == (0, 0, 220, 180)


def test_quality_pipeline_preserves_original_resolution_and_global_palette():
    rng = np.random.default_rng(77)
    image = np.zeros((300, 420, 3), dtype=np.uint8)
    image[:] = (82, 94, 118)
    image[25:175, 60:240] = (190, 70, 90)
    image[25:175:4, 60:240:4] = rng.integers(30, 230, size=(38, 45, 3), dtype=np.uint8)
    image[175:290, 160:300] = (220, 215, 200)

    result = generate_quality_first(
        image,
        PipelineSettings(
            palette_size=8,
            superpixel_count=180,
            minimum_region_area=12,
            max_dimension=256,
            detail_level="High",
            face_detection=False,
        ),
        tile_size=256,
        overlap=64,
        use_sam3=False,
    )

    # Deliberately pass max_dimension=256: quality-first must ignore it.
    assert result.source_rgb.shape[:2] == image.shape[:2]
    assert result.preview_rgb.shape == image.shape
    assert result.template_rgb.shape == image.shape
    assert result.region_map.shape == image.shape[:2]
    assert result.color_map.min() >= 0
    assert result.color_map.max() < result.actual_palette_size
    assert result.metrics["original_resolution_preserved"] is True
    assert result.metrics["tiles_processed"] > 1
    assert result.metrics["uncovered_pixels"] == 0
    assert result.metrics["semantic_status"] == "disabled"
