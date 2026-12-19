from pathlib import Path
import cv2
import numpy as np
root = Path(__file__).resolve().parents[1] / "dataset"
rows = []
for path in root.glob("*/*/*.png"):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) >= height * width * 0.02]
    if candidates:
        contour = max(candidates, key=cv2.contourArea)
        x, y, box_width, box_height = cv2.boundingRect(contour)
        rows.append((path.name, x, y, box_width, box_height, cv2.contourArea(contour) / (height * width)))
print(f"ROI contours found: {len(rows)}/{sum(1 for _ in root.glob('*/*/*.png'))}")
print("mdb023:", [row for row in rows if row[0] == "mdb023.png"])
print("Y bbox percentiles:", np.percentile([row[2] for row in rows], [0, 25, 50, 75, 100]).tolist())
print("Height percentiles:", np.percentile([row[4] for row in rows], [0, 25, 50, 75, 100]).tolist())
print("Top-touching cases:", [(row[0], row[2], row[4]) for row in rows if row[2] <= 2])
