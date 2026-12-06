import numpy as np

from engine.models import PipelineSettings
from engine.pipeline import generate_paint_by_numbers


def test_detail_pipeline_handles_many_small_components():
    """Stress detail-zone segmentation and region cleanup on a textured image."""
    rng = np.random.default_rng(123)
    image = np.zeros((360, 420, 3), dtype=np.uint8)
    image[:] = (92, 104, 126)

    # A high-frequency patch resembles textured hair or fabric.
    texture = rng.integers(35, 225, size=(150, 180, 3), dtype=np.uint8)
    image[35:185, 120:300] = texture

    # Add a small high-contrast central strip similar to a button placket.
    for y in range(200, 325, 24):
        image[y:y + 7, 205:215] = (220, 205, 180)
        image[y:y + 7, 215:222] = (45, 45, 48)

    result = generate_paint_by_numbers(
        image,
        PipelineSettings(
            palette_size=36,
            superpixel_count=650,
            minimum_region_area=70,
            max_dimension=640,
            detail_level="Very high",
            face_detection=False,
        ),
    )

    assert result.detail_mask.shape == image.shape[:2]
    assert result.region_map.shape == image.shape[:2]
    assert result.color_map.shape == image.shape[:2]
    assert result.region_map.min() >= 0
    assert result.region_map.max() <= result.region_count
    assert result.color_map.min() >= 0
    assert result.color_map.max() < result.actual_palette_size
    assert result.metrics["detail_superpixels"] > 0
    assert result.metrics["detail_coverage_percent"] > 0


def test_detail_level_validation_rejects_unknown_value():
    settings = PipelineSettings(detail_level="Ultra")
    try:
        settings.validate()
    except ValueError as error:
        assert "Detail level" in str(error)
    else:
        raise AssertionError("Expected unsupported detail level to be rejected")
