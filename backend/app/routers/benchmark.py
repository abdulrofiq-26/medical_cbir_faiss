from collections import Counter
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session
from ..database import get_db
from ..models import EvaluationLog, MedicalImage
from ..schemas import EvaluateRequest
from ..services.evaluator import classification_metrics, export_results, make_confusion
from ..services.faiss_engine import engine as faiss_engine
from ..services.feature_extractor import extractor
from ..services.image_preprocessor import PREPROCESS_MODES
from ..paths import PROJECT_ROOT
from .search import image_url
router = APIRouter(tags=["benchmark"])
ROOT = PROJECT_ROOT
@router.post("/evaluate")
@router.post("/benchmark")
def evaluate(request: EvaluateRequest, db: Session = Depends(get_db)):
    models = ["resnet50", "mobilenetv3"] if request.model == "both" else [request.model]
    modes = list(PREPROCESS_MODES) if request.compare_all_modes or request.preprocess_mode == "all" else [request.preprocess_mode]
    top_ks = sorted(set(request.top_ks or [request.top_k]))
    if any(k < 1 or k > 50 for k in top_ks):
        raise HTTPException(status_code=422, detail="top_ks values must be between 1 and 50")
    queries = db.query(MedicalImage).filter(MedicalImage.split == "query").order_by(MedicalImage.id).all()
    labels = sorted({image.class_label for image in db.query(MedicalImage).all()})
    if not queries:
        raise HTTPException(status_code=400, detail="No query images found. Prepare and index Mini-MIAS first.")
    reports = []
    for model_name in models:
        for mode in modes:
            try:
                faiss_engine.load(model_name, mode)
                vectors = [extractor.extract(ROOT / query.image_path, model_name, mode) for query in queries]
                for top_k in top_ks:
                    actual = []
                    predicted = []
                    latencies = []
                    for query, vector in zip(queries, vectors):
                        neighbors, latency = faiss_engine.search(model_name, vector, top_k, mode)
                        neighbor_rows = [db.get(MedicalImage, image_id) for image_id, _ in neighbors]
                        neighbor_labels = [row.class_label for row in neighbor_rows if row is not None]
                        prediction = Counter(neighbor_labels).most_common(1)[0][0] if neighbor_labels else "Unknown"
                        actual.append(query.class_label)
                        predicted.append(prediction)
                        latencies.append(latency)
                        db.add(EvaluationLog(model_name=model_name, query_image_id=query.id, latency_ms=latency, top_k=top_k, correct=int(prediction == query.class_label)))
                    matrix, accuracy = make_confusion(actual, predicted, labels)
                    average_latency = sum(latencies) / len(latencies) if latencies else 0.0
                    metrics = classification_metrics(matrix, accuracy)
                    exports = export_results(model_name, labels, matrix, accuracy, len(actual), average_latency, mode, top_k, metrics)
                    reports.append({"model": model_name, "preprocess_mode": mode, "top_k": top_k,
                        "labels": labels, "matrix": matrix, "accuracy": accuracy,
                        "evaluated": len(actual), "average_latency_ms": average_latency,
                        **metrics,
                        "class_predictions": [{"image_name": query.image_name, "image_url": image_url(query), "actual": true_label, "predicted": predicted_label} for query, true_label, predicted_label in zip(queries, actual, predicted)], **exports})
            except (RuntimeError, ValueError) as exc:
                db.rollback()
                raise HTTPException(status_code=503, detail=f"{model_name}/{mode}: {exc}") from exc
    db.commit()
    return {"reports": reports}

@router.get("/dashboard-stats")
def dashboard_stats(db: Session = Depends(get_db)):
    image_count = db.query(func.count(MedicalImage.id)).scalar() or 0
    reference_count = db.query(func.count(MedicalImage.id)).filter(MedicalImage.split == "reference").scalar() or 0
    query_count = db.query(func.count(MedicalImage.id)).filter(MedicalImage.split == "query").scalar() or 0
    logs = db.query(EvaluationLog).order_by(EvaluationLog.created_at.desc()).limit(500).all()
    models = {}
    for model in ("resnet50", "mobilenetv3"):
        items = [log for log in logs if log.model_name == model]
        models[model] = {
            "searches": len(items),
            "average_latency_ms": sum(log.latency_ms for log in items) / len(items) if items else None,
            "top1_accuracy": sum(log.correct for log in items) / len(items) if items else None,
        }
    return {"dataset": "Mini-MIAS", "total_images": image_count, "reference_count": reference_count, "query_count": query_count, "models": models}
