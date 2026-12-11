import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from sklearn.metrics import confusion_matrix
BACKEND_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BACKEND_DIR / "storage" / "evaluation_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def classification_metrics(matrix: list[list[int]], accuracy: float) -> dict[str, float | int]:
    total = sum(sum(row) for row in matrix)
    tp = sum(matrix[i][i] for i in range(min(len(matrix), len(matrix[0]) if matrix else 0)))
    fp = sum(sum(row) for row in matrix) - tp
    fn = sum(sum(row) for row in matrix) - tp
    tn = sum(max(total - sum(matrix[i]) - sum(row[i] for row in matrix) + matrix[i][i], 0)
             for i in range(len(matrix)))
    precisions = []
    for i in range(len(matrix)):
        denominator = sum(row[i] for row in matrix)
        if denominator:
            precisions.append(matrix[i][i] / denominator)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": accuracy,
            "precision": sum(precisions) / len(precisions) if precisions else 0.0}


def export_results(model: str, labels: list[str], matrix: list[list[int]], accuracy: float,
                   evaluated: int, average_latency_ms: float, preprocess_mode: str = "raw",
                   top_k: int = 5, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stem = f"evaluation_{model}_{preprocess_mode}_top{top_k}_{timestamp}"
    payload = {"model": model, "preprocess_mode": preprocess_mode, "top_k": top_k,
               "labels": labels, "confusion_matrix": matrix, "accuracy": accuracy,
               "evaluated": evaluated, "average_latency_ms": average_latency_ms, **(metrics or {})}
    json_path = RESULTS_DIR / f"{stem}.json"
    csv_path = RESULTS_DIR / f"{stem}.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["preprocess_mode", "model", "top_k", "TP", "TN", "FP", "FN",
                         "Accuracy", "Precision", "Latency (ms)", "evaluated"])
        writer.writerow([preprocess_mode, model, top_k, payload.get("tp"), payload.get("tn"),
                         payload.get("fp"), payload.get("fn"), accuracy, payload.get("precision"),
                         average_latency_ms, evaluated])
        writer.writerow([])
        writer.writerow(["actual\\predicted", *labels])
        writer.writerows([[label, *row] for label, row in zip(labels, matrix)])
    return {"csv_url": f"/static/evaluations/{csv_path.name}", "json_url": f"/static/evaluations/{json_path.name}"}


def make_confusion(actual: list[str], predicted: list[str], labels: list[str]):
    matrix = confusion_matrix(actual, predicted, labels=labels).tolist()
    accuracy = sum(a == p for a, p in zip(actual, predicted)) / len(actual) if actual else 0.0
    return matrix, accuracy
