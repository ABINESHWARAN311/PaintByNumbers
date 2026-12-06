"""Optional SAM 3 global semantic masks.

SAM 3 analyses one resized copy of the complete image. Its prompt masks are
mapped back to original-image coordinates; the high-resolution tile stage
always reads the untouched source image.
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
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
    """Move tensors (including BF16 tensors) safely to NumPy."""
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def _normalise_mask_batch(value: Any) -> list[np.ndarray]:
    """Normalise SAM 3 masks from [N,1,H,W], [N,H,W] or [H,W]."""
    array = _to_numpy(value)
    if array.ndim == 4 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim == 2:
        return [array]
    if array.ndim == 3:
        return [array[index] for index in range(array.shape[0])]
    return []


@lru_cache(maxsize=2)
def _load_sam3_model(
    repository_path: str,
    checkpoint_path: str,
    device: str,
    resolution: int,
    confidence_threshold: float,
):
    """Load SAM 3 once per model path/device and reuse it across images."""
    repository = Path(repository_path).resolve()
    checkpoint = Path(checkpoint_path).resolve()
    if not repository.is_dir():
        raise FileNotFoundError(f"SAM 3 repository not found: {repository}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM 3 checkpoint not found: {checkpoint}")

    # Use the user's local SAM 3 checkout; never download weights from the app.
    repository_string = str(repository)
    if repository_string not in sys.path:
        sys.path.insert(0, repository_string)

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
    processor = Sam3Processor(
        model,
        resolution=resolution,
        device=device,
        confidence_threshold=confidence_threshold,
    )
    return model, processor


def _cuda_autocast(torch: Any, device: str):
    """Use the BF16 path validated on the RTX 4060; fall back to FP16 if needed."""
    if not device.startswith("cuda"):
        return nullcontext()

    supports_bf16 = (
        hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if supports_bf16 else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


class SAM3GlobalSegmenter:
    """Run open-vocabulary semantic prompts once over the complete image."""

    def __init__(
        self,
        repository_path: str | Path,
        checkpoint_path: str | Path,
        device: str = "cuda",
        max_long_side: int = 1600,
        score_threshold: float = 0.35,
        resolution: int = 1008,
    ) -> None:
        self.repository_path = str(Path(repository_path).resolve())
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.device = device
        self.max_long_side = max_long_side
        self.score_threshold = score_threshold
        self.resolution = resolution

    def segment(
        self,
        image_rgb: np.ndarray,
        prompts: tuple[str, ...] = DEFAULT_SEMANTIC_PROMPTS,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        import torch

        if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("SAM 3 expects an RGB image with shape (height, width, 3).")
        if image_rgb.size == 0:
            raise ValueError("Cannot segment an empty image.")

        source = np.ascontiguousarray(np.clip(image_rgb, 0, 255).astype(np.uint8))
        height, width = source.shape[:2]
        largest = max(height, width)
        if self.max_long_side > 0 and largest > self.max_long_side:
            scale = self.max_long_side / float(largest)
            resized = cv2.resize(
                source,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = source

        _, processor = _load_sam3_model(
            self.repository_path,
            self.checkpoint_path,
            self.device,
            self.resolution,
            self.score_threshold,
        )
        masks_by_prompt: dict[str, np.ndarray] = {}
        detection_count = 0
        prompts_run = 0
        device_type = "cuda" if self.device.startswith("cuda") else "cpu"

        # Crucial: image encoding AND text prompting must share the same CUDA
        # autocast context. SAM 3's processor does not create this context.
        with torch.inference_mode(), _cuda_autocast(torch, self.device):
            state = processor.set_image(Image.fromarray(resized))
            for raw_prompt in prompts:
                prompt = raw_prompt.strip()
                if not prompt:
                    continue

                output = processor.set_text_prompt(state=state, prompt=prompt)
                prompts_run += 1
                mask_batch = _normalise_mask_batch(output.get("masks", []))
                score_value = output.get("scores")
                raw_scores = (
                    _to_numpy(score_value).reshape(-1)
                    if score_value is not None
                    else np.ones(len(mask_batch), dtype=np.float32)
                )

                combined = np.zeros(resized.shape[:2], dtype=bool)
                for index, raw_mask in enumerate(mask_batch):
                    score = (
                        float(raw_scores[min(index, len(raw_scores) - 1)])
                        if len(raw_scores)
                        else 1.0
                    )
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

                # Keep the global visual features but clear prior prompt
                # tensors/results before the next prompt to limit VRAM use.
                if hasattr(processor, "reset_all_prompts"):
                    processor.reset_all_prompts(state)

        autocast_dtype = (
            "bfloat16"
            if device_type == "cuda"
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
            else ("float16" if device_type == "cuda" else "disabled")
        )
        return masks_by_prompt, {
            "backend": "SAM 3",
            "status": "available",
            "precision": autocast_dtype,
            "prompt_count": prompts_run,
            "mask_classes_found": len(masks_by_prompt),
            "instances_found": detection_count,
            "inference_width": int(resized.shape[1]),
            "inference_height": int(resized.shape[0]),
            "processor_resolution": self.resolution,
            "confidence_threshold": self.score_threshold,
        }


def run_global_semantics(
    image_rgb: np.ndarray,
    repository_path: str | Path,
    checkpoint_path: str | Path,
    enabled: bool = True,
    prompts: tuple[str, ...] = DEFAULT_SEMANTIC_PROMPTS,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run SAM 3 when configured; otherwise return a clear classical fallback."""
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
