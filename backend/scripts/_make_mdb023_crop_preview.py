from pathlib import Path
import sys
from PIL import Image
BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.services.image_preprocessor import preprocess_path
image = preprocess_path(BACKEND / "dataset/reference/Malignant/mdb023.png", "cropping")
Image.fromarray(image).save(Path(__file__).resolve().parent / "_mdb023_crop_preview.png")
