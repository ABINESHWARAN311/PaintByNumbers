"""Detail-aware image-to-numbered-region pipeline; no model weights required."""
from __future__ import annotations
import time
import cv2
import numpy as np
from scipy import ndimage as ndi
from sklearn.cluster import MiniBatchKMeans
from skimage.segmentation import slic
from engine.detail import detect_detail_zones, make_detail_preview
from engine.models import PaintByNumbersResult, PipelineSettings, Region
from engine.render import render_numbered_template

_DETAIL_MULTIPLIERS = {"Balanced": 1.6, "High": 2.5, "Very high": 3.4}


def _resize_rgb(image: np.ndarray, max_dimension: int) -> np.ndarray:
    height, width = image.shape[:2]
    largest = max(height, width)
    if largest <= max_dimension: return image.copy()
    scale = max_dimension / float(largest)
    return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)


def _lab_palette(lab: np.ndarray, palette_size: int, random_state: int, detail_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fit a Lab palette while deliberately oversampling high-priority details."""
    pixels = lab.reshape(-1, 3)
    sample_count = min(len(pixels), 60000)
    rng = np.random.default_rng(random_state)
    if detail_mask is not None and np.any(detail_mask):
        detail_pixels = lab[detail_mask].reshape(-1, 3)
        general_pixels = lab[~detail_mask].reshape(-1, 3)
        detail_count = int(round(sample_count * 0.42))
        detail_sample = detail_pixels[rng.choice(len(detail_pixels), detail_count, replace=detail_count > len(detail_pixels))]
        general_count = sample_count - detail_count
        if len(general_pixels) == 0:
            general_sample = pixels[rng.choice(len(pixels), general_count, replace=general_count > len(pixels))]
        else:
            general_sample = general_pixels[rng.choice(len(general_pixels), general_count, replace=general_count > len(general_pixels))]
        sample = np.concatenate([general_sample, detail_sample], axis=0)
    else:
        sample = pixels if len(pixels) <= sample_count else pixels[rng.choice(len(pixels), sample_count, replace=False)]
    distinct_count = len(np.unique(sample, axis=0))
    cluster_count = max(1, min(palette_size, distinct_count, len(sample)))
    model = MiniBatchKMeans(
        n_clusters=cluster_count, random_state=random_state,
        batch_size=min(4096, max(256, len(sample))), n_init=3,
        max_iter=120, reassignment_ratio=0.01,
    )
    model.fit(sample.astype(np.float32))
    centers = np.clip(np.rint(model.cluster_centers_), 0, 255).astype(np.uint8)
    palette_rgb = cv2.cvtColor(centers.reshape(1, -1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return centers.astype(np.float32), palette_rgb


def _adaptive_superpixels(filtered_rgb: np.ndarray, detail_mask: np.ndarray, settings: PipelineSettings) -> tuple[np.ndarray, int, int]:
    """Run normal SLIC globally, then denser masked-SLIC only inside detail zones."""
    height, width = detail_mask.shape
    requested_segments = min(settings.superpixel_count, max(16, (height * width) // 20))
    image_float = filtered_rgb.astype(np.float32) / 255.0
    base = slic(
        image_float, n_segments=requested_segments, compactness=10.0,
        sigma=0.65, start_label=0, enforce_connectivity=True,
        convert2lab=True, channel_axis=-1,
    ).astype(np.int32)
    base_count = int(base.max()) + 1
    detail_pixels = int(detail_mask.sum())
    coverage = detail_pixels / float(height * width)
    multiplier = _DETAIL_MULTIPLIERS[settings.detail_level]
    if detail_pixels < 100 or coverage < 0.002:
        return base, base_count, 0

    extra_segments = int(round(requested_segments * coverage * (multiplier - 1.0)))
    extra_segments = max(20, extra_segments)
    extra_segments = min(extra_segments, max(20, detail_pixels // 18))
    refined = slic(
        image_float, n_segments=extra_segments, compactness=4.0,
        sigma=0.15, start_label=1, enforce_connectivity=True,
        convert2lab=True, channel_axis=-1, mask=detail_mask,
    ).astype(np.int32)

    combined = base.copy()
    next_label = base_count
    for local_label in np.unique(refined[detail_mask]):
        if local_label < 0:
            continue
        selected = detail_mask & (refined == local_label)
        if np.any(selected):
            combined[selected] = next_label
            next_label += 1
    return combined, base_count, next_label - base_count


def _connected_regions(color_map: np.ndarray, lab: np.ndarray, minimum_area: int, detail_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict[int, int]]:
    height, width = color_map.shape
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    components = np.zeros((height, width), dtype=np.int32)
    region_color: dict[int, int] = {}
    next_id = 1
    for color_index in range(int(color_map.max()) + 1):
        component_labels, count = ndi.label(color_map == color_index, structure=structure)
        if count == 0: continue
        mask = component_labels > 0
        offset = next_id - 1
        component_labels[mask] += offset
        components[mask] = component_labels[mask]
        for local_id in range(1, count + 1):
            region_color[offset + local_id] = color_index
        # Derive the next ID from the labels actually written, rather than
        # assuming the connected-component implementation always returns a
        # perfectly contiguous maximum label.
        next_id = max(next_id, int(component_labels.max()) + 1)
    if minimum_area <= 1 or next_id <= 2: return components, region_color
    # Size all lookup arrays from the actual maximum label in the component
    # image. This prevents one-past-the-end indexing when labels contain gaps.
    max_component_id = int(components.max())
    lookup_size = max_component_id + 1
    sizes = np.bincount(components.ravel(), minlength=lookup_size).astype(np.int64)
    sums = [np.bincount(components.ravel(), weights=lab[:, :, channel].ravel(), minlength=lookup_size) for channel in range(3)]
    means = np.stack([values / np.maximum(sizes, 1) for values in sums], axis=1)
    bounds = list(ndi.find_objects(components, max_label=max_component_id))
    for region_id_raw in np.argsort(sizes[1:]) + 1:
        region_id = int(region_id_raw)
        area = int(sizes[region_id])
        if area == 0 or area >= minimum_area: continue
        if region_id <= 0 or region_id > len(bounds):
            continue
        box = bounds[region_id - 1]
        if box is None: continue
        local_y, local_x = np.nonzero(components[box] == region_id)
        if len(local_y) == 0: continue
        ys, xs = local_y + box[0].start, local_x + box[1].start
        valid_coords = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
        ys, xs = ys[valid_coords], xs[valid_coords]
        if len(ys) == 0: continue
        # Do not erase small components inside protected face/texture zones.
        if detail_mask is not None and float(detail_mask[ys, xs].mean()) >= 0.08:
            continue
        neighbours: list[np.ndarray] = []
        valid = ys > 0
        if np.any(valid): neighbours.append(components[ys[valid] - 1, xs[valid]])
        valid = ys < height - 1
        if np.any(valid): neighbours.append(components[ys[valid] + 1, xs[valid]])
        valid = xs > 0
        if np.any(valid): neighbours.append(components[ys[valid], xs[valid] - 1])
        valid = xs < width - 1
        if np.any(valid): neighbours.append(components[ys[valid], xs[valid] + 1])
        if not neighbours: continue
        neighbour_ids, boundary_counts = np.unique(np.concatenate(neighbours), return_counts=True)
        # Validate component IDs before using them as NumPy lookup indices.
        valid_ids = (neighbour_ids > 0) & (neighbour_ids < sizes.size)
        safe_ids = np.clip(neighbour_ids, 0, sizes.size - 1)
        keep = valid_ids & (neighbour_ids != region_id) & (sizes[safe_ids] > 0)
        neighbour_ids, boundary_counts = neighbour_ids[keep], boundary_counts[keep]
        if len(neighbour_ids) == 0: continue
        delta = np.linalg.norm(means[neighbour_ids] - means[region_id], axis=1)
        target = int(neighbour_ids[int(np.argmin(delta - 0.04 * boundary_counts))])
        target_area = int(sizes[target])
        means[target] = (means[target] * target_area + means[region_id] * area) / (target_area + area)
        sizes[target] += area
        sizes[region_id] = 0
        components[ys, xs] = target
        region_color[region_id] = region_color[target]
        target_box = bounds[target - 1]
        if target_box is None: bounds[target - 1] = box
        else:
            bounds[target - 1] = (
                slice(min(target_box[0].start, box[0].start), max(target_box[0].stop, box[0].stop)),
                slice(min(target_box[1].start, box[1].start), max(target_box[1].stop, box[1].stop)),
            )
    # Compact surviving labels after merges. This keeps all downstream
    # lookup arrays aligned with the actual region IDs, even after holes form.
    used_ids = np.unique(components)
    used_ids = used_ids[used_ids > 0]
    if len(used_ids):
        remap = np.zeros(int(components.max()) + 1, dtype=np.int32)
        remap[used_ids] = np.arange(1, len(used_ids) + 1, dtype=np.int32)
        components = remap[components]
        region_color = {new_id: region_color[int(old_id)] for new_id, old_id in enumerate(used_ids, start=1)}
    return components, region_color


def _build_regions(region_map: np.ndarray, region_color: dict[int, int], min_label_radius: float = 3.5) -> tuple[list[Region], np.ndarray]:
    max_region_id = int(region_map.max())
    boxes = ndi.find_objects(region_map, max_label=max_region_id)
    regions: list[Region] = []
    max_color_region_id = max(region_color, default=0)
    color_lut = np.zeros(max(max_region_id, max_color_region_id) + 1, dtype=np.uint16)
    for region_id, color_index in region_color.items():
        if 0 < region_id < len(color_lut):
            color_lut[region_id] = color_index
    color_map = color_lut[region_map]
    for region_id_raw in np.unique(region_map):
        region_id = int(region_id_raw)
        if region_id == 0: continue
        if region_id <= 0 or region_id > len(boxes):
            continue
        box = boxes[region_id - 1]
        if box is None: continue
        local_mask = (region_map[box] == region_id).astype(np.uint8)
        area = int(local_mask.sum())
        if area == 0: continue
        contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        translated: list[np.ndarray] = []
        for contour in contours:
            if len(contour) < 3: continue
            simplified = cv2.approxPolyDP(contour, 0.35, True).reshape(-1, 2)
            simplified[:, 0] += box[1].start
            simplified[:, 1] += box[0].start
            translated.append(simplified.astype(np.int32))
        if not translated: continue
        distance = cv2.distanceTransform(local_mask, cv2.DIST_L2, 5)
        _, radius, _, point = cv2.minMaxLoc(distance)
        center_x, center_y = float(point[0] + box[1].start), float(point[1] + box[0].start)
        font_size = 0
        if radius >= min_label_radius:
            font_size = max(6, min(16, int(round(radius * 0.78))))
            while font_size > 5:
                text_width, text_height = cv2.getTextSize(str(region_color[region_id] + 1), cv2.FONT_HERSHEY_SIMPLEX, font_size / 22.0, 1)[0]
                if text_width <= radius * 2.25 and text_height <= radius * 1.8: break
                font_size -= 1
            if radius < 5.0: font_size = min(font_size, 7)
        regions.append(Region(region_id, int(region_color[region_id] + 1), int(region_color[region_id]), area, center_x, center_y, font_size, float(radius), translated))
    return regions, color_map


def generate_paint_by_numbers(image_rgb: np.ndarray, settings: PipelineSettings | None = None) -> PaintByNumbersResult:
    """Convert an RGB image into a detail-aware numbered template and reconstruction."""
    started = time.perf_counter()
    settings = settings or PipelineSettings()
    settings.validate()
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")
    if image_rgb.size == 0: raise ValueError("The uploaded image is empty.")
    source = _resize_rgb(np.ascontiguousarray(np.clip(image_rgb, 0, 255).astype(np.uint8)), settings.max_dimension)
    height, width = source.shape[:2]
    detail_mask, face_boxes = detect_detail_zones(source, face_detection=settings.face_detection)
    filtered = cv2.bilateralFilter(source, d=7, sigmaColor=32, sigmaSpace=32)
    lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    segments, base_count, detail_count = _adaptive_superpixels(filtered, detail_mask, settings)
    segment_count = int(segments.max()) + 1
    segment_sizes = np.bincount(segments.ravel(), minlength=segment_count)
    segment_means = np.stack([
        np.bincount(segments.ravel(), weights=lab[:, :, channel].ravel(), minlength=segment_count) /
        np.maximum(segment_sizes, 1)
        for channel in range(3)
    ], axis=1)
    centers, palette_rgb = _lab_palette(lab, settings.palette_size, settings.random_state, detail_mask)
    distances = ((segment_means[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    quantized = distances.argmin(axis=1).astype(np.uint16)[segments]
    region_map, region_color = _connected_regions(quantized, lab, settings.minimum_region_area, detail_mask)
    regions, color_map = _build_regions(region_map, region_color)
    palette_rgb = np.asarray(palette_rgb, dtype=np.uint8)
    preview = palette_rgb[color_map].astype(np.uint8)
    template = render_numbered_template((height, width), regions)
    detail_preview = make_detail_preview(source, detail_mask, face_boxes)
    omitted = sum(region.label_font_size <= 0 for region in regions)
    elapsed = time.perf_counter() - started
    return PaintByNumbersResult(
        source, preview, template, detail_preview, detail_mask, face_boxes,
        region_map, color_map, palette_rgb, regions, width, height,
        settings.palette_size, len(palette_rgb), omitted, settings,
        {
            "processing_seconds": round(elapsed, 3),
            "superpixels": segment_count,
            "base_superpixels": base_count,
            "detail_superpixels": detail_count,
            "regions": len(regions),
            "labelled_regions": len(regions) - omitted,
            "faces_detected": len(face_boxes),
            "detail_coverage_percent": round(float(detail_mask.mean()) * 100.0, 1),
        },
    )
