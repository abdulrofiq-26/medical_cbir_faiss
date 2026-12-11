from pathlib import Path
import cv2
import numpy as np
from PIL import Image
PREPROCESS_MODES = ("raw", "cropping", "clahe", "thresholding", "combined")


def _crop_focus(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return rgb
    height, width = gray.shape
    image_area = height * width
    candidates = [contour for contour in contours if cv2.contourArea(contour) >= image_area * 0.02]
    if not candidates:
        return rgb
    x, y, box_width, box_height = cv2.boundingRect(max(candidates, key=cv2.contourArea))
    margin_x = max(2, int(box_width * 0.02))
    margin_y = max(2, int(box_height * 0.02))
    x1, y1 = max(0, x - margin_x), max(0, y - margin_y)
    x2, y2 = min(width, x + box_width + margin_x), min(height, y + box_height + margin_y)
    if x2 <= x1 or y2 <= y1:
        return rgb
    return rgb[y1:y2, x1:x2]


def _apply_clahe(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def _apply_otsu(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)


def preprocess_array(image: np.ndarray, mode: str = "raw") -> np.ndarray:
    # Apply the selected pipeline and return RGB uint8 at source resolution.
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"Unsupported preprocess_mode: {mode}")
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if mode in {"cropping", "combined"}:
        rgb = _crop_focus(rgb)
    if mode in {"clahe", "combined"}:
        rgb = _apply_clahe(rgb)
    if mode in {"thresholding", "combined"}:
        rgb = _apply_otsu(rgb)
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
    if mode in {"cropping", "combined"}:
        result = _crop_focus(result)
    if mode in {"clahe", "combined"}:
        result = _apply_clahe(result)
    if mode in {"thresholding", "combined"}:
        result = _apply_otsu(result)
    return result
