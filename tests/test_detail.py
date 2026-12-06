import numpy as np
from engine.detail import detect_detail_zones, make_detail_preview

def test_detail_detector_returns_texture_mask_without_face_detection():
    image = np.zeros((180, 240, 3), dtype=np.uint8)
    image[:, :120] = 80
    image[:, 120:] = 180
    image[50:130:3, 140:220:3] = 255
    mask, boxes = detect_detail_zones(image, face_detection=False)
    assert mask.shape == image.shape[:2]
    assert mask.dtype == bool
    assert mask.any()
    assert boxes == []

def test_uniform_image_does_not_become_fully_protected():
    image = np.full((100, 120, 3), 128, dtype=np.uint8)
    mask, boxes = detect_detail_zones(image, face_detection=False)
    assert mask.shape == image.shape[:2]
    assert not mask.any()
    assert boxes == []

def test_detail_preview_has_same_dimensions():
    image = np.full((80, 100, 3), 120, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool)
    mask[20:50, 30:60] = True
    preview = make_detail_preview(image, mask, [(35, 25, 20, 20)])
    assert preview.shape == image.shape
    assert not np.array_equal(preview, image)
