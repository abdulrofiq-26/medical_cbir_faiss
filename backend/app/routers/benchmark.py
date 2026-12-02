from collections import Counter
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import EvaluationLog, MedicalImage
from ..schemas import EvaluateRequest
from ..services.evaluator import export_results, make_confusion
from ..services.faiss_engine import engine as faiss_engine
from ..services.feature_extractor import extractor
from .search import image_url

router = APIRouter(tags=["benchmark"])
ROOT = Path(__file__).resolve().parents[3]


@router.post("/evaluate")
def evaluate(request: EvaluateRequest, db: Session = Depends(get_db)):
    models = ["resnet50", "mobilenetv3"] if request.model == "both" else [request.model]
    queries = db.query(MedicalImage).filter(MedicalImage.split == "query").order_by(MedicalImage.id).all()
    labels = sorted({image.class_label for image in db.query(MedicalImage).all()})
    if not queries:
        raise HTTPException(status_code=400, detail="No query images found. Prepare and index Mini-MIAS first.")
    reports = []
    for model_name in models:
        actual, predicted, latencies = [], [], []
        try:
            for query in queries:
                vector = extractor.extract(ROOT / query.image_path, model_name)
                neighbors, latency = faiss_engine.search(model_name, vector, request.top_k)
                neighbor_rows = [db.get(MedicalImage, image_id) for image_id, _ in neighbors]
                neighbor_labels = [row.class_label for row in neighbor_rows if row is not None]
                prediction = Counter(neighbor_labels).most_common(1)[0][0] if neighbor_labels else "Unknown"
                actual.append(query.class_label)
                predicted.append(prediction)
                latencies.append(latency)
                db.add(EvaluationLog(model_name=model_name, query_image_id=query.id, latency_ms=latency, top_k=request.top_k, correct=int(prediction == query.class_label)))
            matrix, accuracy = make_confusion(actual, predicted, labels)
            average_latency = sum(latencies) / len(latencies) if latencies else 0.0
            exports = export_results(model_name, labels, matrix, accuracy, len(actual), average_latency)
            reports.append({"model": model_name, "labels": labels, "matrix": matrix, "accuracy": accuracy, "evaluated": len(actual), "average_latency_ms": average_latency, "class_predictions": [{"image_name": query.image_name, "image_url": image_url(query), "actual": true_label, "predicted": predicted_label} for query, true_label, predicted_label in zip(queries, actual, predicted)], **exports})
        except (RuntimeError, ValueError) as exc:
            db.rollback()
            raise HTTPException(status_code=503, detail=str(exc)) from exc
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
