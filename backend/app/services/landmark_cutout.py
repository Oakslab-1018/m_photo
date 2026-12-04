"""Outline and cut out a famous-landmark object inside a region crop.

The landmark detector only reports a label and a place.  When the analysed
region is a famous landmark we additionally want the object itself marked, so
this module runs a bounded GrabCut on the region crop, keeps the largest
coherent foreground region and returns both a transparent PNG cut-out and a
normalized outline polygon.

Segmentation is best-effort: any failure returns ``None`` and the region
report is still produced without a cut-out.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger("m_photo.landmark_cutout")

_SEGMENT_MAX_SIDE = 480
_SAVE_MAX_SIDE = 900
_MIN_AREA_FRACTION = 0.03
_MAX_AREA_FRACTION = 0.96
_GRABCUT_ITERATIONS = 5
_MAX_CONTOUR_POINTS = 160


def outline_landmark(
    crop: Image.Image,
    *,
    crop_box_px: tuple[int, int, int, int],
    image_size: tuple[int, int],
    upload_dir: Path,
    media_url_prefix: str,
    filename: str,
) -> dict[str, Any] | None:
    """Return ``{"image_url", "contour", "bbox_norm", "coverage"}`` or ``None``.

    ``crop`` is the analysed region, ``crop_box_px`` its position in the
    (orientation-corrected) full image and ``image_size`` the full image size.
    Contour points are normalized to the full image so the frontend can draw
    them directly over the photo.
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        logger.warning("landmark cut-out skipped: OpenCV/NumPy unavailable")
        return None

    rgb = crop.convert("RGB")
    width, height = rgb.size
    if width < 32 or height < 32:
        return None

    scale = min(1.0, _SEGMENT_MAX_SIDE / max(width, height))
    seg_w = max(16, int(round(width * scale)))
    seg_h = max(16, int(round(height * scale)))
    small = rgb.resize((seg_w, seg_h), Image.Resampling.BILINEAR)
    bgr = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR)

    margin = max(2, int(round(min(seg_w, seg_h) * 0.02)))
    rect = (margin, margin, seg_w - 2 * margin, seg_h - 2 * margin)
    if rect[2] <= 0 or rect[3] <= 0:
        return None
    mask = np.full((seg_h, seg_w), cv2.GC_PR_FGD, dtype=np.uint8)
    mask[:margin, :] = cv2.GC_BGD
    mask[-margin:, :] = cv2.GC_BGD
    mask[:, :margin] = cv2.GC_BGD
    mask[:, -margin:] = cv2.GC_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, rect, bgd, fgd, _GRABCUT_ITERATIONS, cv2.GC_INIT_WITH_MASK)
    except Exception as exc:
        logger.warning("landmark cut-out failed (%s)", type(exc).__name__)
        return None

    foreground = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel, iterations=1)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # 用户框选的区域以地标为中心，所以真正的地标轮廓必须覆盖画布中心；
    # 否则抓到的多半是旁边的地面、人群或建筑（例如天坛照片下方的广场）。
    min_area = _MIN_AREA_FRACTION * seg_w * seg_h
    center = (seg_w / 2.0, seg_h / 2.0)
    contour = None
    for candidate in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(candidate) < min_area:
            continue
        if cv2.pointPolygonTest(candidate, center, False) < 0:
            continue
        contour = candidate
        break
    if contour is None:
        return None
    area_fraction = float(cv2.contourArea(contour)) / float(seg_w * seg_h)
    if area_fraction > _MAX_AREA_FRACTION:
        return None

    solid = np.zeros_like(foreground)
    cv2.drawContours(solid, [contour], -1, 255, thickness=cv2.FILLED)
    alpha = Image.fromarray(solid, mode="L").resize((width, height), Image.Resampling.BILINEAR)
    cutout = rgb.copy()
    cutout.putalpha(alpha)
    bounds = alpha.getbbox()
    if bounds is None:
        return None
    cutout = cutout.crop(bounds)
    if max(cutout.size) > _SAVE_MAX_SIDE:
        ratio = _SAVE_MAX_SIDE / max(cutout.size)
        cutout = cutout.resize(
            (max(1, int(round(cutout.width * ratio))), max(1, int(round(cutout.height * ratio)))),
            Image.Resampling.LANCZOS,
        )

    cutout_dir = upload_dir / "cutouts"
    try:
        cutout_dir.mkdir(parents=True, exist_ok=True)
        cutout.save(cutout_dir / filename, format="PNG")
    except OSError as exc:
        logger.warning("landmark cut-out not saved (%s)", type(exc).__name__)
        return None

    points = _contour_points(
        cv2,
        contour,
        seg_size=(seg_w, seg_h),
        crop_size=(width, height),
        crop_origin=(crop_box_px[0], crop_box_px[1]),
        image_size=image_size,
    )
    if points is None:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    bbox = {
        "x": round(min(xs), 6),
        "y": round(min(ys), 6),
        "w": round(max(xs) - min(xs), 6),
        "h": round(max(ys) - min(ys), 6),
    }
    return {
        "image_url": f"{media_url_prefix.rstrip('/')}/cutouts/{filename}",
        "contour": points,
        "bbox_norm": bbox,
        "coverage": round(float(np.count_nonzero(solid)) / float(seg_w * seg_h), 4),
    }


def _contour_points(
    cv2: Any,
    contour: Any,
    *,
    seg_size: tuple[int, int],
    crop_size: tuple[int, int],
    crop_origin: tuple[int, int],
    image_size: tuple[int, int],
) -> list[list[float]] | None:
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0.0:
        return None
    approx = cv2.approxPolyDP(contour, max(1.0, 0.002 * perimeter), True).reshape(-1, 2)
    if len(approx) > _MAX_CONTOUR_POINTS:
        approx = cv2.approxPolyDP(contour, 0.01 * perimeter, True).reshape(-1, 2)
    if len(approx) < 3:
        return None

    seg_w, seg_h = seg_size
    crop_w, crop_h = crop_size
    origin_x, origin_y = crop_origin
    full_w, full_h = image_size
    points: list[list[float]] = []
    for px, py in approx:
        x_full = (origin_x + (float(px) + 0.5) / seg_w * crop_w) / full_w
        y_full = (origin_y + (float(py) + 0.5) / seg_h * crop_h) / full_h
        points.append([round(_clamp01(x_full), 6), round(_clamp01(y_full), 6)])
    return points


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


__all__ = ["outline_landmark"]
