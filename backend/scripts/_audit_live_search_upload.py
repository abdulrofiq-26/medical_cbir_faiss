from __future__ import annotations
import base64
import os
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
import requests
image_path = Path(__file__).resolve().parents[1] / "dataset" / "reference" / "Malignant" / "mdb023.png"
with image_path.open("rb") as image_file:
    response = requests.post(
        f"{os.getenv('CBIR_API_URL', 'http://localhost:8000')}/api/search-upload",
        files={"file": ("mdb023.png", image_file, "image/png")},
        data={"model": "resnet50", "top_k": "1", "preprocess_mode": "combined"},
        timeout=180,
    )
print("HTTP", response.status_code)
if response.status_code >= 400:
    print(response.text[:2000])
    response.raise_for_status()
payload = response.json()
preview_field = payload.get("preprocessed_query_base64", "")
if not preview_field:
    raise SystemExit("Response has no preprocessed_query_base64 field")
encoded = preview_field.split(",", 1)[-1]
image = np.asarray(Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB"))
gray = np.asarray(Image.fromarray(image).convert("L"))
print("live_endpoint_preview: shape={}, dtype={}, min={}, max={}, mean={:.4f}, %>0={:.4f}, %==255={:.4f}".format(
    image.shape, image.dtype, gray.min(), gray.max(), gray.mean(),
    np.count_nonzero(gray) / gray.size * 100, np.count_nonzero(gray == 255) / gray.size * 100,
))
print("response mode/model/query:", payload.get("preprocess_mode"), payload.get("model"), payload.get("query_image_name"))
