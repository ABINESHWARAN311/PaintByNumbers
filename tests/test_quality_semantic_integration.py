import numpy as np

import engine.quality_pipeline as quality_pipeline
from engine.models import PipelineSettings


def test_global_semantic_masks_flow_into_quality_first_detail_mask(monkeypatch):
    image = np.zeros((180, 220, 3), dtype=np.uint8)
    image[:, :] = (90, 105, 125)
    semantic_mask = np.zeros((180, 220), dtype=bool)
    semantic_mask[35:125, 65:155] = True

    def fake_global_semantics(*args, **kwargs):
        return {"person": semantic_mask}, {
            "backend": "SAM 3",
            "status": "available",
            "precision": "bfloat16",
            "prompt_count": 4,
            "instances_found": 2,
            "inference_width": 220,
            "inference_height": 180,
        }

    monkeypatch.setattr(
        quality_pipeline, "run_global_semantics", fake_global_semantics
    )

    result = quality_pipeline.generate_quality_first(
        image,
        PipelineSettings(
            palette_size=8,
            superpixel_count=160,
            minimum_region_area=8,
            detail_level="High",
            face_detection=False,
        ),
        tile_size=256,
        overlap=64,
        use_sam3=True,
    )

    assert np.all(result.detail_mask[semantic_mask])
    assert result.metrics["semantic_backend"] == "SAM 3"
    assert result.metrics["semantic_status"] == "available"
    assert result.metrics["semantic_precision"] == "bfloat16"
    assert result.metrics["semantic_prompts_run"] == 4
    assert result.metrics["semantic_instances_found"] == 2
    assert result.metrics["semantic_inference_width"] == 220
    assert result.metrics["semantic_inference_height"] == 180
