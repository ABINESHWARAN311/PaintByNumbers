"""Raster rendering helpers for previews and print-template inspection."""
from __future__ import annotations
import cv2
import numpy as np
from engine.models import Region

def render_numbered_template(image_shape: tuple[int, int], regions: list[Region]) -> np.ndarray:
    height, width = image_shape
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    line_width = max(1, round(max(height, width) / 1300))
    for region in regions:
        for contour in region.contours:
            cv2.polylines(canvas, [contour.reshape(-1, 1, 2)], True, (25, 25, 25), line_width, cv2.LINE_AA)
        if region.label_font_size > 0:
            scale = region.label_font_size / 22.0
            thickness = max(1, round(region.label_font_size / 10))
            text = str(region.number)
            (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            x, y = round(region.label_x - text_width / 2), round(region.label_y + text_height / 2)
            cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), thickness, cv2.LINE_AA)
    return canvas
