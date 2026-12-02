import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.metrics import confusion_matrix

BACKEND_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BACKEND_DIR / "storage" / "evaluation_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def export_results(model: str, labels: list[str], matrix: list[list[int]], accuracy: float,
                   evaluated: int, average_latency_ms: float) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stem = f"evaluation_{model}_{timestamp}"
    payload = {
        "model": model, "labels": labels, "confusion_matrix": matrix,
        "accuracy": accuracy, "evaluated": evaluated,
        "average_latency_ms": average_latency_ms,
    }
    json_path = RESULTS_DIR / f"{stem}.json"
    csv_path = RESULTS_DIR / f"{stem}.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual\\predicted", *labels])
        writer.writerows([[label, *row] for label, row in zip(labels, matrix)])
    return {"csv_url": f"/static/evaluations/{csv_path.name}", "json_url": f"/static/evaluations/{json_path.name}"}


def make_confusion(actual: list[str], predicted: list[str], labels: list[str]):
    matrix = confusion_matrix(actual, predicted, labels=labels).tolist()
    accuracy = sum(a == p for a, p in zip(actual, predicted)) / len(actual) if actual else 0.0
    return matrix, accuracy
