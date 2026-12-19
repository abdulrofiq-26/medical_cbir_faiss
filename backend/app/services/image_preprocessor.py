from pathlib import Path
import cv2
import numpy as np
from PIL import Image
PREPROCESS_MODES = ("raw", "cropping", "clahe", "thresholding", "combined")


def _largest_breast_contour(rgb: np.ndarray):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    candidates = [c for c in contours if cv2.contourArea(c) >= height * width * 0.02]
    return gray, max(candidates, key=cv2.contourArea) if candidates else None

def _detect_chest_wall_side(rgb: np.ndarray, contour=None) -> str:
    '''Infer which horizontal side contains the chest wall from the breast ROI.'''
    if contour is None:
        _, contour = _largest_breast_contour(rgb)
    if contour is None:
        return "right" if np.mean(rgb[:, -max(1, rgb.shape[1] // 8):]) > np.mean(rgb[:, :max(1, rgb.shape[1] // 8)]) else "left"
    x, _y, box_width, _box_height = cv2.boundingRect(contour)
    center_x = x + box_width / 2
    if abs(center_x - rgb.shape[1] / 2) > rgb.shape[1] * 0.015:
        return "right" if center_x > rgb.shape[1] / 2 else "left"
    # Symmetric/centered fallback: the breast/chest-wall side has more bright
    # tissue close to the edge than the opposite background side.
    band = max(1, rgb.shape[1] // 8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return "right" if gray[:, -band:].mean() >= gray[:, :band].mean() else "left"


def _pectoral_mask(shape: tuple[int, ...], side: str) -> np.ndarray:
    '''Return a binary mask that excludes the upper chest-wall pectoral triangle.'''
    height, width = shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    triangle_width = max(1, int(round(width * 0.22)))
    triangle_height = max(1, int(round(height * 0.18)))
    if side == "right":
        points = np.array([[width - 1, 0], [width - 1, triangle_height], [width - triangle_width, 0]], dtype=np.int32)
    else:
        points = np.array([[0, 0], [0, triangle_height], [triangle_width, 0]], dtype=np.int32)
    cv2.fillConvexPoly(mask, points, 0)
    return mask

def _remove_pectoral_triangle(rgb: np.ndarray, side: str) -> np.ndarray:
    return cv2.bitwise_and(rgb, rgb, mask=_pectoral_mask(rgb.shape, side))


def _crop_focus_with_masks(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray, contour = _largest_breast_contour(rgb)
    if contour is None:
        full_mask = np.full(gray.shape, 255, dtype=np.uint8)
        return rgb, full_mask, np.zeros_like(full_mask)
    height, width = gray.shape
    x, y, box_width, box_height = cv2.boundingRect(contour)
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + box_width)
    y2 = min(height, y + box_height)
    if x2 <= x1 or y2 <= y1:
        full_mask = np.full(gray.shape, 255, dtype=np.uint8)
        return rgb, full_mask, np.zeros_like(full_mask)
    side = _detect_chest_wall_side(rgb, contour)
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(roi_mask, [contour], -1, 255, thickness=cv2.FILLED)
    roi_mask = roi_mask[y1:y2, x1:x2]
    pectoral_mask = _pectoral_mask((y2 - y1, x2 - x1), side)
    breast_mask = cv2.bitwise_and(roi_mask, pectoral_mask)
    pectoral_exclusion = cv2.bitwise_and(roi_mask, cv2.bitwise_not(pectoral_mask))
    cropped = rgb[y1:y2, x1:x2].copy()
    masked = cv2.bitwise_and(cropped, cropped, mask=breast_mask)
    return masked, breast_mask, pectoral_exclusion

def _crop_focus(rgb: np.ndarray) -> np.ndarray:
    return _crop_focus_with_masks(rgb)[0]


def _apply_clahe(rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    if mask is not None:
        enhanced = cv2.bitwise_and(enhanced, enhanced, mask=mask)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def _apply_threshold_mask(rgb: np.ndarray, method: str = "trunc") -> np.ndarray:
    '''Apply a grayscale threshold without converting tissue to a white mask.

    ``trunc`` is the default: it preserves every grayscale value, capping only
    values above 90% of the image maximum. ``tozero`` is available for an
    experimental bright-tissue-only preview and preserves retained intensities.
    Neither mode emits a binary white foreground mask.
    '''
    if method not in {"tozero", "trunc"}:
        raise ValueError("threshold method must be 'tozero' or 'trunc'")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    max_intensity = int(gray.max())
    if max_intensity == 0:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    threshold = float(round(0.90 * max_intensity))
    threshold_type = cv2.THRESH_TOZERO if method == "tozero" else cv2.THRESH_TRUNC
    thresholded = cv2.threshold(gray, threshold, 255, threshold_type)[1]
    return cv2.cvtColor(thresholded, cv2.COLOR_GRAY2RGB)


def preprocess_array(image: np.ndarray, mode: str = "raw") -> np.ndarray:
    # Apply the selected pipeline and return RGB uint8 at source resolution.
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"Unsupported preprocess_mode: {mode}")
    breast_mask = None
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if mode in {"cropping", "combined"}:
        rgb, breast_mask, _pectoral_exclusion = _crop_focus_with_masks(rgb)
    if mode in {"clahe", "combined"}:
        rgb = _apply_clahe(rgb, breast_mask)
    if mode in {"thresholding", "combined"}:
        rgb = _apply_threshold_mask(rgb)
        if mode == "combined" and breast_mask is not None:
            rgb = cv2.bitwise_and(rgb, rgb, mask=breast_mask)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def preprocess_path(image_path: str | Path, mode: str = "raw") -> np.ndarray:
    with Image.open(image_path) as image:
        image.load()
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    # preprocess_array accepts RGB inputs through conversion below; preserve channel order here.
    return _preprocess_rgb(rgb, mode)


def _preprocess_rgb(rgb: np.ndarray, mode: str) -> np.ndarray:
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"Unsupported preprocess_mode: {mode}")
    result = np.ascontiguousarray(rgb, dtype=np.uint8)
    breast_mask = None
    if mode in {"cropping", "combined"}:
        result, breast_mask, _pectoral_exclusion = _crop_focus_with_masks(result)
    if mode in {"clahe", "combined"}:
        result = _apply_clahe(result, breast_mask)
    if mode in {"thresholding", "combined"}:
        result = _apply_threshold_mask(result)
        if mode == "combined" and breast_mask is not None:
            result = cv2.bitwise_and(result, result, mask=breast_mask)
    return result
