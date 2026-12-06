import numpy as np

from engine.quality_pipeline import _merge_semantic_priority
from engine.semantic import _normalise_mask_batch


def test_normalise_sam3_instance_masks_from_four_dimensions():
    batch = np.zeros((2, 1, 8, 9), dtype=np.float32)
    batch[0, 0, 2:5, 3:6] = 1.0
    batch[1, 0, 5:7, 6:8] = 1.0

    masks = _normalise_mask_batch(batch)

    assert len(masks) == 2
    assert masks[0].shape == (8, 9)
    assert int(masks[0].sum()) == 9
    assert int(masks[1].sum()) == 4


def test_normalise_sam3_single_two_dimensional_mask():
    mask = np.zeros((8, 9), dtype=bool)
    mask[1:4, 2:5] = True

    masks = _normalise_mask_batch(mask)

    assert len(masks) == 1
    assert masks[0].shape == (8, 9)
    assert int(masks[0].sum()) == 9


def test_semantic_masks_merge_into_source_resolution_detail_priority():
    base = np.zeros((10, 12), dtype=bool)
    base[0:2, 0:2] = True
    semantic = np.zeros((10, 12), dtype=bool)
    semantic[4:8, 5:9] = True

    combined, class_count, coverage = _merge_semantic_priority(
        base, {"person": semantic}
    )

    assert class_count == 1
    assert combined.shape == base.shape
    assert np.all(combined[0:2, 0:2])
    assert np.all(combined[4:8, 5:9])
    assert coverage["person"] == round(16 / 120 * 100.0, 3)
