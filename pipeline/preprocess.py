"""
Image preprocessing for scanned exam papers and mobile photos.

Steps: grayscale -> deskew -> illumination normalization -> edge-preserving denoise -> CLAHE.
Also provides clean ruled-line inpainting for ruled Persian exam notebooks so horizontal
printed rules do not collide with handwritten diacritics or strokes.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Minimum absolute skew angle (degrees) before rotation is applied.
_MIN_SKEW_ANGLE = 0.5

# Maximum skew angle (degrees) we attempt to correct.
_MAX_SKEW_ANGLE = 45.0


def _rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate an image around its center while preserving full content."""
    height, width = image.shape[:2]
    center = (width // 2, height // 2)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(rotation_matrix[0, 0])
    sin = abs(rotation_matrix[0, 1])
    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)

    rotation_matrix[0, 2] += (new_width / 2) - center[0]
    rotation_matrix[1, 2] += (new_height / 2) - center[1]

    border_value = 255 if len(image.shape) == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        rotation_matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _normalize_line_angle(theta: float) -> float:
    """
    Convert a Hough theta (radians) to a skew angle in degrees.

    Returns an angle in [-45, 45], suitable for deskewing text lines.
    """
    angle = np.degrees(theta) - 90.0
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0
    return angle


def _collect_hough_angles(gray: np.ndarray) -> list[float]:
    """
    Detect skew angles from Hough lines using multiple edge-detection settings.

    Mobile photos often need stronger blur and lower Hough thresholds;
    scanned pages usually work with sharper edges and higher thresholds.
    """
    angles: list[float] = []

    # Resize very large images so Hough detection stays fast and stable.
    height, width = gray.shape[:2]
    scale = 1.0
    working = gray
    if max(height, width) > 2000:
        scale = 2000.0 / max(height, width)
        working = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    configs = [
        # Typical scanned document
        {"blur": (3, 3), "canny": (50, 150), "hough_threshold": 120},
        # Noisy mobile photo
        {"blur": (5, 5), "canny": (30, 120), "hough_threshold": 80},
        # Low-contrast capture
        {"blur": (7, 7), "canny": (20, 100), "hough_threshold": 60},
    ]

    for config in configs:
        blurred = cv2.GaussianBlur(working, config["blur"], 0)
        edges = cv2.Canny(blurred, config["canny"][0], config["canny"][1], apertureSize=3)

        # Close small gaps in text strokes before line detection.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)

        lines = cv2.HoughLines(edges, 1, np.pi / 180, config["hough_threshold"])
        if lines is None:
            continue

        for line in lines:
            theta = line[0][1]
            angle = _normalize_line_angle(theta)
            if abs(angle) <= _MAX_SKEW_ANGLE:
                angles.append(angle)

        # Probabilistic Hough helps when lines are short or fragmented (mobile photos).
        prob_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=max(30, config["hough_threshold"] // 2),
            minLineLength=max(working.shape[1] // 8, 40),
            maxLineGap=20,
        )
        if prob_lines is None:
            continue

        for x1, y1, x2, y2 in prob_lines[:, 0]:
            delta_x = x2 - x1
            delta_y = y2 - y1
            if delta_x == 0:
                continue
            angle = np.degrees(np.arctan2(delta_y, delta_x))
            if abs(angle) <= _MAX_SKEW_ANGLE:
                angles.append(angle)

    return angles


def _detect_skew_angle(gray: np.ndarray) -> float:
    """
    Estimate document skew using the median of detected line angles.

    Median aggregation is robust against outliers from borders, shadows,
    and non-text edges in both scanned and mobile captures.
    """
    angles = _collect_hough_angles(gray)
    if not angles:
        return 0.0

    median_angle = float(np.median(angles))

    # Ignore tiny corrections that mostly add interpolation artifacts.
    if abs(median_angle) < _MIN_SKEW_ANGLE:
        return 0.0

    return median_angle


def _deskew(gray: np.ndarray) -> np.ndarray:
    """Detect skew angle and rotate the grayscale image to straighten text."""
    angle = _detect_skew_angle(gray)
    if abs(angle) < _MIN_SKEW_ANGLE:
        return gray
    return _rotate_image(gray, angle)


def _save_temp_image(image: np.ndarray) -> Path:
    """Persist the processed image to a temporary file and return its path."""
    temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    temp_file.close()
    temp_path = Path(temp_file.name)
    cv2.imwrite(str(temp_path), image)
    return temp_path


def _normalize_illumination_l(l_channel: np.ndarray) -> np.ndarray:
    """Remove slow mobile-camera shadows via wide low-frequency background division without ringing between rules."""
    h, w = l_channel.shape[:2]
    small_w = max(16, w // 4)
    small_h = max(16, h // 4)
    small = cv2.resize(l_channel, (small_w, small_h), interpolation=cv2.INTER_AREA)
    k_small = max(25, (min(small_h, small_w) // 4) | 1)
    bg_small = cv2.GaussianBlur(small, (k_small, k_small), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    target_bg = float(np.percentile(l_channel, 90))
    target_bg = max(210.0, min(245.0, target_bg))
    normalized = np.clip(
        (l_channel.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * target_bg,
        0,
        255,
    ).astype(np.uint8)
    return cv2.addWeighted(normalized, 0.55, l_channel, 0.45, 0)


def remove_ruled_lines_rgb(rgb: np.ndarray, *, band_half_px: int = 2) -> np.ndarray:
    """
    Detect evenly spaced horizontal notebook rules and cleanly inpaint only the rule pixels
    that are NOT part of dark handwritten ink strokes crossing the rule.

    Returns the original image unchanged if the page does not have regular ruled lines.
    """
    from pipeline.ruled import MIN_RULES, _rule_rows

    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rules, spacing, _ = _rule_rows(gray)
    if len(rules) < MIN_RULES or spacing < 20:
        return rgb
    gaps = np.diff(rules)
    near = [abs(g / spacing - round(g / spacing)) <= 0.2 and round(g / spacing) >= 1 for g in gaps]
    if float(np.mean(near)) < 0.6:
        return rgb

    h, w = gray.shape
    bg = cv2.medianBlur(gray, 31)
    dark_ink = (bg.astype(np.int16) - gray.astype(np.int16)) > 48

    mask = np.zeros((h, w), dtype=np.uint8)
    for y in rules:
        y_lo = max(0, y - band_half_px)
        y_hi = min(h, y + band_half_px + 1)
        band_ink = dark_ink[y_lo:y_hi, :]
        mask[y_lo:y_hi, :] = np.where(band_ink, 0, 255).astype(np.uint8)

    if not np.any(mask):
        return rgb
    return cv2.inpaint(rgb, mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)


def enhance_page_rgb(
    image: np.ndarray,
    *,
    mode: str | None = None,
    inpaint_rules: bool | None = None,
) -> np.ndarray:
    """
    Enhance a color page for layout detection and OCR without binarizing.

    Modes (env ``OCR_PREPROCESS_MODE``):
    - ``fast`` (default): deskew -> shadow normalization -> edge-preserving bilateral denoise -> gentle CLAHE.
    - ``legacy``: original fastNlMeansDenoising + LAB CLAHE blend.
    """
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    angle = _detect_skew_angle(gray)
    if abs(angle) >= _MIN_SKEW_ANGLE:
        image = _rotate_image(image, angle)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    active_mode = (mode or os.environ.get("OCR_PREPROCESS_MODE", "fast")).strip().lower()
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    if active_mode == "legacy":
        denoised_gray = cv2.fastNlMeansDenoising(
            gray,
            None,
            h=8,
            templateWindowSize=7,
            searchWindowSize=21,
        )
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        l_blend = cv2.addWeighted(l_channel, 0.65, denoised_gray, 0.35, 0)
    else:
        l_flat = _normalize_illumination_l(l_channel)
        l_den = cv2.bilateralFilter(l_flat, d=5, sigmaColor=22, sigmaSpace=22)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_den)
        l_blend = cv2.addWeighted(l_clahe, 0.55, l_den, 0.45, 0)

    enhanced = cv2.merge([l_blend, a_channel, b_channel])
    rgb_out = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

    do_inpaint = (
        inpaint_rules
        if inpaint_rules is not None
        else os.environ.get("OCR_INPAINT_RULES", "0").strip() == "1"
    )
    if do_inpaint:
        rgb_out = remove_ruled_lines_rgb(rgb_out)

    return rgb_out


def preprocess_image(input_path: str) -> np.ndarray:
    """Load and preprocess an exam image for downstream OCR/layout steps."""
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError(f"Could not load image from path: {input_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = _deskew(gray)
    flat = _normalize_illumination_l(gray)
    denoised = cv2.bilateralFilter(flat, d=5, sigmaColor=25, sigmaSpace=25)
    thresholded = cv2.adaptiveThreshold(
        denoised,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=15,
        C=4,
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    processed = clahe.apply(thresholded)
    _save_temp_image(processed)
    return processed
