from pathlib import Path
from tempfile import NamedTemporaryFile
import json
from io import BytesIO
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image, ImageFile, UnidentifiedImageError
from sqlalchemy.orm import Session
from ..database import get_db
from ..models import EvaluationLog, MedicalImage
from ..schemas import SearchRequest, SearchResponse, SearchResult
from ..services.faiss_engine import INDEX_DIR, engine as faiss_engine
from ..services.feature_extractor import extractor
from ..services.image_preprocessor import PREPROCESS_MODES, preprocess_path
from ..paths import PROJECT_ROOT
router = APIRouter(tags=["search"])
ROOT = PROJECT_ROOT
ALLOWED_UPLOAD_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "image/tiff", "image/x-portable-graymap", "application/octet-stream"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

def image_url(image: MedicalImage) -> str:
    return f"/static/{Path(image.image_path).as_posix().removeprefix('dataset/')}"


def validate_model_index(model_name: str, preprocess_mode: str = "raw") -> None:
    if preprocess_mode not in PREPROCESS_MODES:
        raise HTTPException(status_code=422, detail="Unsupported preprocess_mode")
    if (INDEX_DIR / "training_manifest.json").exists():
        try:
            manifest = json.loads((INDEX_DIR / "training_manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=503, detail=f"Manifest indeks rusak; bangun ulang indeks. Detail: {exc}") from exc
        if manifest.get("feature_type") != "imagenet_cnn":
            raise HTTPException(status_code=409, detail="Indeks saat ini menggunakan fitur sementara (bukan embedding CNN ResNet/MobileNet) dan tidak valid untuk benchmark. Hapus indeks uji dan bangun ulang tanpa opsi fallback.")
    try:
        faiss_engine.load(model_name, preprocess_mode)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Indeks {model_name}/{preprocess_mode} belum tersedia. Jalankan `python backend/scripts/seed_and_index.py`. Detail: {exc}") from exc

def find_neighbors(model_name: str, image_path: Path, top_k: int, preprocess_mode: str = "raw"):
    '''Extract one query vector and search the selected in-memory FAISS index.'''
    try:
        vector = extractor.extract(image_path, model_name, preprocess_mode)
        return faiss_engine.search(model_name, vector, top_k, preprocess_mode)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
@router.post("/search", response_model=SearchResponse)
def search(request: SearchRequest, db: Session = Depends(get_db)):
    query = db.get(MedicalImage, request.query_image_id)
    if query is None or query.split != "query":
        raise HTTPException(status_code=404, detail="Query image not found")
    validate_model_index(request.model, request.preprocess_mode)
    path = ROOT / query.image_path
    neighbors, latency_ms = find_neighbors(request.model, path, request.top_k, request.preprocess_mode)
    results = []
    for image_id, distance in neighbors:
        item = db.get(MedicalImage, image_id)
        if item is not None:
            results.append(SearchResult(id=item.id, image_name=item.image_name, image_url=image_url(item), class_label=item.class_label, distance=distance))
    db.add(EvaluationLog(model_name=request.model, query_image_id=query.id, latency_ms=latency_ms, top_k=request.top_k, correct=int(bool(results) and results[0].class_label == query.class_label)))
    db.commit()
    import base64
    preview = Image.fromarray(preprocess_path(path, request.preprocess_mode), mode="RGB")
    preview.thumbnail((1024, 1024))
    buffer = BytesIO()
    preview.save(buffer, format="PNG")
    encoded_preview = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return SearchResponse(query_image_id=query.id, query_image_url=image_url(query), model=request.model, preprocess_mode=request.preprocess_mode, preprocessed_query_base64=encoded_preview, latency_ms=latency_ms, results=results)

@router.post("/search-upload")
def search_upload(
    file: UploadFile = File(...),
    model: str = Form("resnet50"),
    top_k: int = Form(8, ge=1, le=50),
    preprocess_mode: str = Form("raw"),
    db: Session = Depends(get_db),
):
    '''One-off local-image query. Input is converted safely and is never kept in storage.'''
    if model not in {"resnet50", "mobilenetv3"}:
        raise HTTPException(status_code=422, detail="Model must be resnet50 or mobilenetv3")
    if preprocess_mode not in PREPROCESS_MODES:
        raise HTTPException(status_code=422, detail="Unsupported preprocess_mode")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="File gambar kosong")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar maksimal 20 MB")
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with Image.open(BytesIO(content)) as validated_image:
            validated_image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=415, detail="File bukan gambar yang valid atau tidak dapat dibaca") from exc
    file.file.seek(0)
    extension = Path(file.filename or "").suffix.lower()
    image_mime = file.content_type or ""
    if extension not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pgm", ".ppm", ".pbm"} and image_mime.lower() not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(status_code=415, detail="Format tidak didukung. Pilih PNG, JPG/JPEG, WEBP, BMP, TIFF, atau PGM")

    validate_model_index(model, preprocess_mode)
    temporary_path = None
    try:
        with Image.open(file.file) as original:
            original.load()
            rgb_image = original.convert("RGB")
            with NamedTemporaryFile(suffix=".png", delete=False) as temporary_file:
                temporary_path = Path(temporary_file.name)
            rgb_image.save(temporary_path, format="PNG")
            preview_image = rgb_image.copy()
            processed_preview = Image.fromarray(preprocess_path(temporary_path, preprocess_mode), mode="RGB")

        neighbors, latency_ms = find_neighbors(model, temporary_path, top_k, preprocess_mode)
        results = []
        for image_id, distance in neighbors:
            item = db.get(MedicalImage, image_id)
            if item is not None:
                results.append(SearchResult(id=item.id, image_name=item.image_name, image_url=image_url(item), class_label=item.class_label, distance=distance))
        db.add(EvaluationLog(model_name=model, query_image_id=None, latency_ms=latency_ms, top_k=top_k, correct=0))
        db.commit()

        import base64
        preview_buffer = BytesIO()
        preview_image.thumbnail((1024, 1024))
        preview_image.save(preview_buffer, format="PNG")
        preview_data_url = "data:image/png;base64," + base64.b64encode(preview_buffer.getvalue()).decode("ascii")
        processed_preview.thumbnail((1024, 1024))
        processed_buffer = BytesIO()
        processed_preview.save(processed_buffer, format="PNG")
        processed_data_url = "data:image/png;base64," + base64.b64encode(processed_buffer.getvalue()).decode("ascii")
        return {
            "query_image_url": preview_data_url,
            "preprocessed_query_base64": processed_data_url,
            "preprocess_mode": preprocess_mode,
            "query_image_name": Path(file.filename or "query-image").name,
            "model": model,
            "latency_ms": latency_ms,
            "results": [item.model_dump() for item in results],
            "ephemeral_query": True,
        }
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=415, detail="File bukan gambar yang valid atau tidak dapat dibaca") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        file.file.close()

@router.get("/dataset-summary")
def dataset_summary(db: Session = Depends(get_db)):
    images = db.query(MedicalImage).order_by(MedicalImage.image_name).all()
    reference = [img for img in images if img.split == "reference"]
    queries = [img for img in images if img.split == "query"]
    return {
        "dataset": "Mini-MIAS", "total_images": len(images), "reference_count": len(reference), "query_count": len(queries),
        "classes": sorted({img.class_label for img in images}),
        "queries": [{"id": img.id, "image_name": img.image_name, "class_label": img.class_label, "image_url": image_url(img)} for img in queries],
    }
