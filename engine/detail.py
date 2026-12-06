"""Automatic detail-priority regions for fine paint-by-numbers segmentation.

The detector combines a lightweight frontal-face detector with image-derived
texture/edge responses. It does not require external model weights. Face ROIs
are deliberately extended above the forehead (hair) and below the chin
(neckline and shirt placket), while texture responses help preserve details in
non-human subjects as well.
"""
from __future__ import annotations

import cv2
import numpy as np


def _normalise_response(values: np.ndarray) -> np.ndarray:
    low, high = np.percentile(values, (5, 95))
    if high - low < 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _non_max_suppression(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Remove overlapping face detections, keeping the larger rectangle."""
    kept: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        x, y, width, height = box
        area = float(width * height)
        duplicate = False
        for other in kept:
            ox, oy, ow, oh = other
            ix0, iy0 = max(x, ox), max(y, oy)
            ix1, iy1 = min(x + width, ox + ow), min(y + height, oy + oh)
            intersection = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = area + ow * oh - intersection
            if union > 0 and intersection / union > 0.35:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


def detect_detail_zones(
    image_rgb: np.ndarray,
    face_detection: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Return a boolean detail mask and raw face boxes in x, y, width, height order."""
    height, width = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    face_boxes: list[tuple[int, int, int, int]] = []

    if face_detection and hasattr(cv2, "data"):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if not cascade.empty():
            minimum_face = max(24, int(round(min(height, width) * 0.04)))
            detections = cascade.detectMultiScale(
                cv2.equalizeHist(gray),
                scaleFactor=1.08,
                minNeighbors=5,
                minSize=(minimum_face, minimum_face),
            )
            for x, y, box_width, box_height in detections:
                aspect = box_width / max(1.0, float(box_height))
                area_fraction = (box_width * box_height) / float(height * width)
                if 0.72 <= aspect <= 1.35 and 0.0015 <= area_fraction <= 0.20:
                    face_boxes.append((int(x), int(y), int(box_width), int(box_height)))
    face_boxes = _non_max_suppression(face_boxes)[:4]

    face_mask = np.zeros((height, width), dtype=np.uint8)
    for x, y, box_width, box_height in face_boxes:
        # Include hair above the face and collar/placket below it. This also
        # protects small shirt buttons close to the centre of the torso.
        x_pad = int(round(box_width * 0.58))
        top_pad = int(round(box_height * 0.68))
        bottom_extension = int(round(box_height * 2.25))
        x0 = max(0, x - x_pad)
        x1 = min(width, x + box_width + x_pad)
        y0 = max(0, y - top_pad)
        y1 = min(height, y + box_height + bottom_extension)
        face_mask[y0:y1, x0:x1] = 1

    # Fine hair texture, button rims and cloth creases tend to create both
    # local contrast and high-frequency edge responses.
    gray_float = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    local_mean = cv2.boxFilter(gray_float, -1, (9, 9), normalize=True)
    local_mean_sq = cv2.boxFilter(gray_float * gray_float, -1, (9, 9), normalize=True)
    local_std = np.sqrt(np.maximum(local_mean_sq - local_mean * local_mean, 0.0))
    laplacian = np.abs(cv2.Laplacian(gray_float, cv2.CV_32F, ksize=3))
    detail_score = 0.58 * _normalise_response(local_std) + 0.42 * _normalise_response(laplacian)

    # Uniform images have a zero detail score everywhere; never interpret
    # percentile(0) as a request to mark the entire image as high-detail.
    if float(np.ptp(detail_score)) < 1e-6 or float(detail_score.max()) < 0.05:
        texture_mask = np.zeros((height, width), dtype=np.uint8)
    else:
        threshold = max(float(np.percentile(detail_score, 93.5)), 0.12)
        texture_mask = (detail_score >= threshold).astype(np.uint8)
        texture_mask = cv2.dilate(
            texture_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )

    detail_mask = (face_mask > 0) | (texture_mask > 0)
    return detail_mask.astype(bool), face_boxes


def make_detail_preview(
    image_rgb: np.ndarray,
    detail_mask: np.ndarray,
    face_boxes: list[tuple[int, int, int, int]],
) -> np.ndarray:
    """Tint protected detail zones so users can inspect what received priority."""
    preview = image_rgb.copy()
    tint = np.zeros_like(preview)
    tint[:] = (255, 90, 35)
    preview[detail_mask] = (
        0.48 * preview[detail_mask] + 0.52 * tint[detail_mask]
    ).astype(np.uint8)
    for x, y, width, height in face_boxes:
        cv2.rectangle(preview, (x, y), (x + width, y + height), (25, 220, 245), 2)
    return preview
