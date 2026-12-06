"""Shared result and settings models for the processing engine."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np

@dataclass(frozen=True)
class PipelineSettings:
    palette_size: int = 36
    superpixel_count: int = 900
    minimum_region_area: int = 70
    max_dimension: int = 1400
    detail_level: str = "High"
    face_detection: bool = True
    random_state: int = 42
    def validate(self) -> None:
        if not 2 <= self.palette_size <= 96: raise ValueError("Palette size must be between 2 and 96.")
        if not 100 <= self.superpixel_count <= 5000: raise ValueError("Superpixel count must be between 100 and 5000.")
        if not 0 <= self.minimum_region_area <= 5000: raise ValueError("Minimum region area must be between 0 and 5000.")
        if not 256 <= self.max_dimension <= 3000: raise ValueError("Maximum image dimension must be between 256 and 3000.")
        if self.detail_level not in {"Balanced", "High", "Very high"}: raise ValueError("Detail level must be Balanced, High or Very high.")

@dataclass
class Region:
    region_id: int
    number: int
    color_index: int
    area: int
    label_x: float
    label_y: float
    label_font_size: int
    label_radius: float
    contours: list[np.ndarray]

@dataclass
class PaintByNumbersResult:
    source_rgb: np.ndarray
    preview_rgb: np.ndarray
    template_rgb: np.ndarray
    detail_preview_rgb: np.ndarray
    detail_mask: np.ndarray
    face_boxes: list[tuple[int, int, int, int]]
    region_map: np.ndarray
    color_map: np.ndarray
    palette_rgb: np.ndarray
    regions: list[Region]
    image_width: int
    image_height: int
    requested_palette_size: int
    actual_palette_size: int
    omitted_label_count: int
    settings: PipelineSettings
    metrics: dict[str, Any]
    @property
    def region_count(self) -> int: return len(self.regions)
    @property
    def palette_hex(self) -> list[str]:
        return ["#{:02X}{:02X}{:02X}".format(*map(int, rgb)) for rgb in self.palette_rgb]
