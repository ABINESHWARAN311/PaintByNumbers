import numpy as np
from engine.models import PipelineSettings
from engine.pipeline import generate_paint_by_numbers

def _sample_image(size: int = 120) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[: size // 2, : size // 2] = (220, 40, 40)
    image[: size // 2, size // 2 :] = (40, 190, 70)
    image[size // 2 :, : size // 2] = (40, 70, 220)
    image[size // 2 :, size // 2 :] = (230, 210, 50)
    return image

def test_pipeline_returns_consistent_result():
    result = generate_paint_by_numbers(_sample_image(), PipelineSettings(palette_size=4, superpixel_count=120, minimum_region_area=10, max_dimension=512))
    assert result.preview_rgb.shape == result.source_rgb.shape
    assert result.template_rgb.shape == result.source_rgb.shape
    assert result.region_map.shape == result.color_map.shape
    assert result.actual_palette_size <= 4
    assert result.region_count >= 1
    assert len(result.palette_hex) == result.actual_palette_size

def test_pipeline_rejects_invalid_input():
    try:
        generate_paint_by_numbers(np.zeros((30, 30), dtype=np.uint8))
    except ValueError as error:
        assert "RGB image" in str(error)
    else:
        raise AssertionError("Expected invalid grayscale input to be rejected")
