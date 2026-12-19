from __future__ import annotations
import base64
import sys
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.services.image_preprocessor import (  # noqa: E402
    _apply_clahe,
    _apply_threshold_mask,
    _crop_focus,
    preprocess_path,
)


def stats(name: str, image: np.ndarray) -> None:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    print(
        f"{name}: shape={image.shape}, dtype={image.dtype}, min={gray.min()}, "
        f"max={gray.max()}, mean={gray.mean():.4f}, "
        f"%>0={np.count_nonzero(gray) / gray.size * 100:.4f}, "
        f"%==255={np.count_nonzero(gray == 255) / gray.size * 100:.4f}"
    )

path = BACKEND / "dataset" / "reference" / "Malignant" / "mdb023.png"
with Image.open(path) as source:
    source.load()
    original = np.asarray(source.convert("RGB"), dtype=np.uint8)
stats("original", original)
after_crop = _crop_focus(original)
stats("after_crop", after_crop)
after_clahe = _apply_clahe(after_crop)
stats("after_clahe", after_clahe)
after_threshold = _apply_threshold_mask(after_clahe)
stats("after_threshold", after_threshold)
endpoint_output = preprocess_path(path, "combined")
stats("endpoint_final", endpoint_output)
preview = Image.fromarray(endpoint_output, mode="RGB")
preview.thumbnail((1024, 1024))
buffer = BytesIO()
preview.save(buffer, format="PNG")
data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
decoded = Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGB")
stats("frontend_png_roundtrip", np.asarray(decoded, dtype=np.uint8))
print("endpoint preview source: preprocess_path(path, request.preprocess_mode), then PIL RGB PNG -> data:image/png;base64")

# Inspect likely breast-side orientation for candidates using the exact Otsu largest-contour ROI.
rows = []
for image_path in sorted((BACKEND / "dataset").glob("*/*/*.png")):
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) >= height * width * 0.02]
    if not candidates:
        continue
    x, y, box_width, box_height = cv2.boundingRect(max(candidates, key=cv2.contourArea))
    side = "right" if x + box_width >= width * 0.97 else "left" if x <= width * 0.03 else "interior"
    rows.append((image_path, side, x, y, box_width, box_height))
print("orientation counts:", {side: sum(row[1] == side for row in rows) for side in ("left", "right", "interior")})
for side in ("left", "right"):
    chosen = [row for row in rows if row[1] == side][:12]
    print(f"{side} samples:", [row[0].name for row in chosen])
