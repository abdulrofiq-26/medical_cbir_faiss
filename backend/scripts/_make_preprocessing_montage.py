from __future__ import annotations
import random
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.services.image_preprocessor import _crop_focus_with_masks, preprocess_path  # noqa: E402
MODES = (("Original", "raw"), ("Crop", "cropping"), ("CLAHE", "clahe"), ("Threshold", "thresholding"), ("Combined", "combined"))

def chest_side(path: Path) -> str | None:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) >= height * width * 0.02]
    if not candidates:
        return None
    x, _y, box_width, _box_height = cv2.boundingRect(max(candidates, key=cv2.contourArea))
    center = x + box_width / 2
    if center > width * 0.515:
        return "right"
    if center < width * 0.485:
        return "left"
    return None

def pectoral_removed_percent(path: Path) -> float:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    _cropped, _breast_mask, pectoral_exclusion = _crop_focus_with_masks(rgb)
    return float(np.count_nonzero(pectoral_exclusion) / pectoral_exclusion.size * 100)

def fit_tile(image: np.ndarray, size: tuple[int, int]) -> Image.Image:
    pil = Image.fromarray(image.astype(np.uint8))
    pil.thumbnail(size, Image.Resampling.LANCZOS)
    tile = Image.new("RGB", size, "#111a20")
    tile.paste(pil, ((size[0] - pil.width) // 2, (size[1] - pil.height) // 2))
    return tile
files = sorted((BACKEND / "dataset").glob("*/*/*.png"))
by_name = {path.stem.lower(): path for path in files}
anchor = by_name.get("mdb023")
if anchor is None:
    raise SystemExit("mdb023.png not found under backend/dataset")
left = [path for path in files if path.stem.lower() != "mdb023" and chest_side(path) == "left"]
right = [path for path in files if path.stem.lower() != "mdb023" and chest_side(path) == "right"]
rng = random.Random(23023)
if len(left) < 3 or len(right) < 4:
    raise SystemExit(f"Not enough samples by orientation: left={len(left)}, right={len(right)}")
selected = [anchor, *rng.sample(left, 3), *rng.sample(right, 4)]

label_width, tile_width, tile_height, header_height, row_gap = 150, 260, 260, 48, 8
canvas = Image.new("RGB", (label_width + tile_width * len(MODES), header_height + (tile_height + row_gap) * len(selected)), "#0b1116")
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("arial.ttf", 18)
    small_font = ImageFont.truetype("arial.ttf", 14)
except OSError:
    font = ImageFont.load_default()
    small_font = ImageFont.load_default()
for column, (title, _mode) in enumerate(MODES):
    draw.text((label_width + column * tile_width + 10, 14), title, fill="#f3f6f5", font=font)
for row, path in enumerate(selected):
    y = header_height + row * (tile_height + row_gap)
    removal_percent = pectoral_removed_percent(path)
    draw.text((12, y + 10), path.stem, fill="#f3f6f5", font=font)
    draw.text((12, y + 36), f"pectoral cut: {removal_percent:.2f}%", fill="#9fb2b8", font=small_font)
    for column, (_title, mode) in enumerate(MODES):
        processed = preprocess_path(path, mode)
        tile = fit_tile(processed, (tile_width - 8, tile_height - 8))
        canvas.paste(tile, (label_width + column * tile_width + 4, y + 4))
        draw.rectangle((label_width + column * tile_width, y, label_width + (column + 1) * tile_width - 1, y + tile_height - 1), outline="#36454e")
output = BACKEND / "storage" / "preprocessing_montage_mdb023.png"
output.parent.mkdir(parents=True, exist_ok=True)
canvas.save(output)
print(f"Saved montage: {output}")
print("Selected rows and pectoral removed %:", [(path.stem, round(pectoral_removed_percent(path), 4)) for path in selected])
print("Columns:", [title for title, _mode in MODES])
