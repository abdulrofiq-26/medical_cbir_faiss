from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, Tuple
import numpy as np
from .image_preprocessor import PREPROCESS_MODES
BACKEND_DIR = Path(__file__).resolve().parents[2]
INDEX_DIR = BACKEND_DIR / "storage" / "faiss_db"
INDEX_DIR.mkdir(parents=True, exist_ok=True)


def index_key(model_name: str, preprocess_mode: str = "raw") -> str:
    if model_name not in {"resnet50", "mobilenetv3"}:
        raise ValueError(f"Unsupported model: {model_name}")
    if preprocess_mode not in PREPROCESS_MODES:
        raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")
    return f"{model_name}_{preprocess_mode}"

class FaissEngine:
    def __init__(self):
        self.indexes: Dict[str, object] = {}

    def build(self, model_name: str, ids: Iterable[int], vectors: np.ndarray, preprocess_mode: str = "raw"):
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("faiss-cpu is required to build indexes") from exc
        key = index_key(model_name, preprocess_mode)
        ids = np.asarray(list(ids), dtype=np.int64)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(ids):
            raise ValueError("Vector matrix and ID list must have matching rows")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
        index = faiss.IndexIDMap(faiss.IndexFlatL2(vectors.shape[1]))
        if len(ids):
            index.add_with_ids(vectors, ids)
        self.indexes[key] = index
        faiss.write_index(index, str(INDEX_DIR / f"{key}.index"))
        return index
    def load(self, model_name: str, preprocess_mode: str = "raw"):
        key = index_key(model_name, preprocess_mode)
        if key in self.indexes:
            return self.indexes[key]
        path = INDEX_DIR / f"{key}.index"
        if not path.exists() and preprocess_mode == "raw":
            # Compatibility with indexes created before preprocessing modes were introduced.
            legacy_names = {"resnet50": ("resnet.index", "resnet50.index"), "mobilenetv3": ("mobilenet.index",)}
            path = next((INDEX_DIR / name for name in legacy_names[model_name] if (INDEX_DIR / name).exists()), path)
        if not path.exists():
            raise RuntimeError(f"FAISS index {key} is missing. Run backend/scripts/seed_and_index.py first.")
        try:
            import faiss
            self.indexes[key] = faiss.read_index(str(path))
        except ImportError as exc:
            raise RuntimeError("faiss-cpu is required for search") from exc
        except (RuntimeError, OSError, ValueError) as exc:
            raise RuntimeError(f"FAISS index {path.name} cannot be loaded: {exc}") from exc
        return self.indexes[key]

    def search(self, model_name: str, vector: np.ndarray, top_k: int, preprocess_mode: str = "raw") -> Tuple[list, float]:
        index = self.load(model_name, preprocess_mode)
        started = perf_counter()
        distances, ids = index.search(np.asarray(vector, dtype=np.float32).reshape(1, -1), top_k)
        latency_ms = (perf_counter() - started) * 1000
        results = [(int(image_id), float(distance)) for image_id, distance in zip(ids[0], distances[0]) if image_id >= 0]
        return results, latency_ms
engine = FaissEngine()
