from pathlib import Path
import sys
import cv2
import numpy as np
BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.services.image_preprocessor import _apply_threshold_mask, preprocess_array, preprocess_path
# Edge case: a fully black input remains valid and produces a black RGB image.
black = np.zeros((8, 8, 3), dtype=np.uint8)
black_result = preprocess_array(black, "thresholding")
assert black_result.shape == black.shape and not np.any(black_result)

# Default THRESH_TRUNC caps only bright values; texture remains grayscale, not white.
probe = np.array([[[0, 0, 0], [180, 180, 180], [200, 200, 200], [220, 220, 220]]], dtype=np.uint8)
probe_result = preprocess_array(probe, "thresholding")
assert np.array_equal(probe_result[0, :, 0], np.array([0, 180, 198, 198], dtype=np.uint8))
assert np.array_equal(probe_result[:, :, 0], probe_result[:, :, 1])
assert np.array_equal(probe_result[:, :, 1], probe_result[:, :, 2])
tozero_result = _apply_threshold_mask(probe, "tozero")
assert np.array_equal(tozero_result[0, :, 0], np.array([0, 0, 200, 220], dtype=np.uint8))

files = sorted((BACKEND / "dataset").glob("*/*/*.png"))
assert len(files) == 322, f"Expected 322 Mini-MIAS images, found {len(files)}"
mode_counts = {mode: 0 for mode in ("cropping", "thresholding", "combined")}
smallest_crop_ratio = 1.0
empty_masks = []
tiny_mask_cases = []
threshold_retained_ratios = []
for path in files:
    original = cv2.imread(str(path), cv2.IMREAD_COLOR)
    height, width = original.shape[:2]
    for mode in mode_counts:
        output = preprocess_path(path, mode)
        assert output.ndim == 3 and output.shape[2] == 3 and output.dtype == np.uint8, (path, mode, output.shape, output.dtype)
        assert output.size and output.shape[0] > 0 and output.shape[1] > 0, (path, mode, output.shape)
        mode_counts[mode] += 1
        if mode == "cropping":
            smallest_crop_ratio = min(smallest_crop_ratio, (output.shape[0] * output.shape[1]) / (height * width))
        if mode in {"thresholding", "combined"} and not np.any(output):
            empty_masks.append((path.name, mode))
        if mode == "thresholding":
            retained_ratio = np.count_nonzero(output[:, :, 0]) / output[:, :, 0].size
            threshold_retained_ratios.append(retained_ratio)
            if retained_ratio < 0.001:
                tiny_mask_cases.append((path.name, retained_ratio))
    if path.stem == "mdb023":
        for mode in mode_counts:
            result = preprocess_path(path, mode)
            print(f"mdb023 {mode}: shape={result.shape}, min={result.min()}, max={result.max()}, nonzero={np.count_nonzero(result)}")
print("Processed", len(files), "images", mode_counts)
print("Smallest crop area ratio:", round(smallest_crop_ratio, 4))
print("Empty output masks:", empty_masks)
print("Threshold masks below 0.1% nonzero:", tiny_mask_cases)
print("Threshold retained ratio range:", (min(threshold_retained_ratios), max(threshold_retained_ratios)))
