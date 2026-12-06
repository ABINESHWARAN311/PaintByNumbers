"""Optional SAM 3 global semantic masks.

The image is downscaled only for global semantic analysis. All returned masks
are mapped back to original-image coordinates; the high-resolution tile stage
always reads the untouched source image.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


DEFAULT_SEMANTIC_PROMPTS = (
    "person",
    "face",
    "hair",
    "shirt",
    "trousers",
    "glasses",
    "animal",
    "building",
    "plant",
    "vehicle",
)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def _normalise_mask_batch(value: Any) -> list[np.ndarray]:
    array = _to_numpy(value)
    array = np.squeeze(array)
    if array.ndim == 2:
        return [array]
    if array.ndim == 3:
        return [array[index] for index in range(array.shape[0])]
    return []


@lru_cache(maxsize=2)
def _load_sam3_model(repository_path: str, checkpoint_path: str, device: str):
    repository = Path(repository_path).resolve()
    checkpoint = Path(checkpoint_path).resolve()
    if not repository.is_dir():
        raise FileNotFoundError(f"SAM 3 repository not found: {repository}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM 3 checkpoint not found: {checkpoint}")

    # Allow a local checkout without adding the model repository to this app's
    # tracked Python package or forcing SAM 3 into the base requirements.
    if str(repository) not in sys.path:
        sys.path.insert(0, str(repository))

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model)
    return model, processor


class SAM3GlobalSegmenter:
    """Run open-vocabulary prompts once on the complete image."""

    def __init__(
        self,
        repository_path: str | Path,
        checkpoint_path: str | Path,
        device: str = "cuda",
        max_long_side: int = 1600,
        score_threshold: float = 0.25,
    ) -> None:
        self.repository_path = str(Path(repository_path).resolve())
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.device = device
        self.max_long_side = max_long_side
        self.score_threshold = score_threshold

    def segment(
        self,
        image_rgb: np.ndarray,
        prompts: tuple[str, ...] = DEFAULT_SEMANTIC_PROMPTS,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        import torch

        height, width = image_rgb.shape[:2]
        largest = max(height, width)
        if largest > self.max_long_side:
            scale = self.max_long_side / float(largest)
            resized = cv2.resize(
                image_rgb,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = image_rgb

        model, processor = _load_sam3_model(
            self.repository_path, self.checkpoint_path, self.device
        )
        device_type = "cuda" if self.device.startswith("cuda") else "cpu"
        masks_by_prompt: dict[str, np.ndarray] = {}
        detection_count = 0

        # SAM 3 image inference operates on the global image. Tiles are only
        # introduced after semantic masks have been restored to source size.
        with torch.inference_mode():
            if device_type == "cuda":
                amp = torch.autocast(device_type="cuda", dtype=torch.float16)
            else:
                from contextlib import nullcontext
                amp = nullcontext()
            with amp:
                state = processor.set_image(Image.fromarray(resized))
                for prompt in prompts:
                    prompt = prompt.strip()
                    if not prompt:
                        continue
                    output = processor.set_text_prompt(state=state, prompt=prompt)
                    mask_batch = _normalise_mask_batch(output.get("masks", []))
                    raw_scores = _to_numpy(output.get("scores", np.ones(len(mask_batch))))
                    raw_scores = np.squeeze(raw_scores).reshape(-1) if raw_scores.size else np.ones(len(mask_batch))
                    combined = np.zeros(resized.shape[:2], dtype=bool)
                    for index, raw_mask in enumerate(mask_batch):
                        score = float(raw_scores[min(index, len(raw_scores) - 1)]) if len(raw_scores) else 1.0
                        if score < self.score_threshold:
                            continue
                        mask = raw_mask > 0.5
                        if mask.shape != resized.shape[:2]:
                            mask = cv2.resize(
                                mask.astype(np.uint8),
                                (resized.shape[1], resized.shape[0]),
                                interpolation=cv2.INTER_NEAREST,
                            ).astype(bool)
                        combined |= mask
                        detection_count += 1
                    if np.any(combined):
                        if combined.shape != (height, width):
                            combined = cv2.resize(
                                combined.astype(np.uint8),
                                (width, height),
                                interpolation=cv2.INTER_NEAREST,
                            ).astype(bool)
                        masks_by_prompt[prompt] = combined

        return masks_by_prompt, {
            "backend": "SAM 3",
            "status": "available",
            "prompt_count": len(prompts),
            "mask_classes_found": len(masks_by_prompt),
            "instances_found": detection_count,
            "inference_width": int(resized.shape[1]),
            "inference_height": int(resized.shape[0]),
        }


def run_global_semantics(
    image_rgb: np.ndarray,
    repository_path: str | Path,
    checkpoint_path: str | Path,
    enabled: bool = True,
    prompts: tuple[str, ...] = DEFAULT_SEMANTIC_PROMPTS,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run SAM 3 when configured; otherwise return a clear local fallback."""
    if not enabled:
        return {}, {
            "backend": "none",
            "status": "disabled",
            "mask_classes_found": 0,
            "instances_found": 0,
        }

    repository = Path(repository_path)
    checkpoint = Path(checkpoint_path)
    if not repository.is_dir() or not checkpoint.is_file():
        missing = []
        if not repository.is_dir():
            missing.append(f"repository: {repository}")
        if not checkpoint.is_file():
            missing.append(f"checkpoint: {checkpoint}")
        return {}, {
            "backend": "classical fallback",
            "status": "not configured",
            "message": "SAM 3 skipped; missing " + " and ".join(missing),
            "mask_classes_found": 0,
            "instances_found": 0,
        }

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        segmenter = SAM3GlobalSegmenter(repository, checkpoint, device=device)
        return segmenter.segment(image_rgb, prompts)
    except Exception as error:
        return {}, {
            "backend": "classical fallback",
            "status": "error",
            "message": f"SAM 3 could not run: {type(error).__name__}: {error}",
            "mask_classes_found": 0,
            "instances_found": 0,
        }
