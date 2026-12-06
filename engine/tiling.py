"""Overlapping tile planning and seam-safe blending utilities."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tile:
    index: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def slices(self) -> tuple[slice, slice]:
        return slice(self.y0, self.y1), slice(self.x0, self.x1)


def _tile_starts(length: int, tile_size: int, stride: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        # Reposition the last crop only when the new step from the preceding
        # crop still leaves a meaningful overlap. Otherwise append it: an
        # additional crop is better than leaving an uncovered strip.
        minimum_overlap = max(1, overlap // 2)
        can_reposition = (
            len(starts) >= 2
            and tile_size - (final_start - starts[-2]) >= minimum_overlap
        )
        if can_reposition:
            starts[-1] = final_start
        else:
            starts.append(final_start)
    return starts


def make_overlapping_tiles(
    image_height: int,
    image_width: int,
    tile_size: int = 768,
    overlap: int = 192,
) -> list[Tile]:
    """Create a deterministic grid that covers the entire image with overlap."""
    if image_height <= 0 or image_width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if tile_size < 128:
        raise ValueError("Tile size must be at least 128 pixels.")
    if overlap < 0 or overlap >= tile_size // 2:
        raise ValueError("Overlap must be non-negative and less than half the tile size.")

    stride = tile_size - overlap
    xs = _tile_starts(image_width, tile_size, stride, overlap)
    ys = _tile_starts(image_height, tile_size, stride, overlap)

    tiles: list[Tile] = []
    for y0 in ys:
        for x0 in xs:
            x1 = min(image_width, x0 + tile_size)
            y1 = min(image_height, y0 + tile_size)
            tiles.append(Tile(len(tiles), x0, y0, x1, y1))
    return tiles


def _axis_blend_weights(
    length: int,
    overlap: int,
    at_image_start: bool,
    at_image_end: bool,
) -> np.ndarray:
    """Taper tile edges that overlap a neighbour; retain true image borders."""
    weights = np.ones(length, dtype=np.float32)
    ramp = min(max(1, overlap // 2), length // 2) if overlap else 0
    if ramp == 0:
        return weights

    if not at_image_start:
        weights[:ramp] = np.linspace(0.05, 1.0, ramp, dtype=np.float32)
    if not at_image_end:
        weights[-ramp:] = np.minimum(
            weights[-ramp:],
            np.linspace(1.0, 0.05, ramp, dtype=np.float32),
        )
    return weights


def tile_blend_window(
    tile: Tile,
    image_height: int,
    image_width: int,
    overlap: int,
) -> np.ndarray:
    """Return a separable spatial confidence window for a tile's prediction."""
    wy = _axis_blend_weights(
        tile.height, overlap, tile.y0 == 0, tile.y1 == image_height
    )
    wx = _axis_blend_weights(
        tile.width, overlap, tile.x0 == 0, tile.x1 == image_width
    )
    return np.multiply.outer(wy, wx).astype(np.float32)


def tile_coverage_count(
    image_height: int,
    image_width: int,
    tiles: list[Tile],
) -> np.ndarray:
    """Count how many tiles cover every source pixel; useful for validation."""
    coverage = np.zeros((image_height, image_width), dtype=np.uint16)
    for tile in tiles:
        coverage[tile.slices] += 1
    return coverage
