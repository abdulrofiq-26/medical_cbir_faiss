from __future__ import annotations
import csv
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.services.image_preprocessor import (  # noqa: E402
    _apply_clahe,
    _apply_threshold_mask,
    _crop_focus_with_masks,
)

files = sorted((BACKEND / "dataset").glob("*/*/*.png"))
if len(files) != 322:
    raise SystemExit(f"Expected 322 dataset images, got {len(files)}")

rows = []
for path in files:
    with Image.open(path) as source:
        source.load()
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    cropped, breast_mask, _pectoral_exclusion = _crop_focus_with_masks(rgb)
    clahe = _apply_clahe(cropped, breast_mask)
    combined = _apply_threshold_mask(clahe)
    combined = cv2.bitwise_and(combined, combined, mask=breast_mask)
    clahe_gray = cv2.cvtColor(clahe, cv2.COLOR_RGB2GRAY)
    combined_gray = cv2.cvtColor(combined, cv2.COLOR_RGB2GRAY)
    valid = breast_mask != 0
    difference = np.abs(clahe_gray.astype(np.int16) - combined_gray.astype(np.int16))
    mad = float(difference[valid].mean()) if np.any(valid) else 0.0
    changed_percent = float(np.count_nonzero(difference[valid]) / np.count_nonzero(valid) * 100) if np.any(valid) else 0.0
    rows.append((path.stem, mad, changed_percent, int(np.count_nonzero(valid))))

mean_image_mad = float(np.mean([row[1] for row in rows]))
mean_image_changed_percent = float(np.mean([row[2] for row in rows]))
total_valid_pixels = sum(row[3] for row in rows)
pooled_changed_percent = float(sum(row[2] * row[3] / 100 for row in rows) / total_valid_pixels * 100)
pooled_mad = float(sum(row[1] * row[3] for row in rows) / total_valid_pixels)
output = BACKEND / "storage" / "clahe_vs_combined_pixel_metrics.csv"
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(("image", "mad_on_breast_pixels", "changed_pixels_percent", "valid_breast_pixels"))
    writer.writerows(rows)

print(f"Images compared: {len(rows)}")
print("Comparison: identical breast ROI/crop and mask; CLAHE output vs THRESH_TRUNC(90%) Combined output")
print(f"Mean per-image MAD (8-bit grayscale): {mean_image_mad:.6f}")
print(f"Mean per-image changed pixels: {mean_image_changed_percent:.6f}%")
print(f"Pooled pixel-weighted MAD: {pooled_mad:.6f}")
print(f"Pooled pixel-weighted changed pixels: {pooled_changed_percent:.6f}%")
print(f"Per-image metrics CSV: {output}")
