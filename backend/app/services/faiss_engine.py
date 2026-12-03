from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, Tuple

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[2]
INDEX_DIR = BACKEND_DIR / "storage" / "faiss_db"
INDEX_DIR.mkdir(parents=True, exist_ok=True)


class FaissEngine:
    def __init__(self):
        self.indexes: Dict[str, object] = {}

    def build(self, model_name: str, ids: Iterable[int], vectors: np.ndarray):
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("faiss-cpu is required to build indexes") from exc
        ids = np.asarray(list(ids), dtype=np.int64)
        vectors = np.asarray(vectors, dtype=np.float32)
        vectors_path = INDEX_DIR / "vectors.npz"
        saved_vectors = {}
        if vectors_path.exists():
            with np.load(vectors_path) as previous:
                saved_vectors = {key: previous[key] for key in previous.files}
        saved_vectors["ids"] = ids
        saved_vectors[f"{model_name}_vectors"] = vectors
        if vectors.ndim != 2 or vectors.shape[0] != len(ids):
            raise ValueError("Vector matrix and ID list must have matching rows")
        index = faiss.IndexIDMap(faiss.IndexFlatL2(vectors.shape[1]))
        if len(ids):
            index.add_with_ids(vectors, ids)
        self.indexes[model_name] = index
        faiss.write_index(index, str(INDEX_DIR / f"{model_name.replace('mobilenetv3', 'mobilenet')}.index"))
        np.savez_compressed(vectors_path, **saved_vectors)
        return index

    def load(self, model_name: str):
        index_stem = model_name.replace('mobilenetv3', 'mobilenet')
        path = INDEX_DIR / f"{index_stem}.index"
        if not path.exists() and model_name == "resnet50":
            legacy_path = INDEX_DIR / "resnet50.index"
            if legacy_path.exists():
                path = legacy_path
        if model_name in self.indexes:
            return self.indexes[model_name]
        if model_name in {"resnet50", "mobilenetv3"} and path.exists():
            pass
        elif model_name in {"resnet50", "mobilenetv3"} and (INDEX_DIR / "vectors.npz").exists():
            return self._load_fallback(model_name)
        if not path.exists():
            self.indexes.pop(model_name, None)
            raise RuntimeError("FAISS index is missing. Run backend/scripts/seed_and_index.py first.")
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("faiss-cpu is required for search") from exc
        try:
            self.indexes[model_name] = faiss.read_index(str(path))
        except (RuntimeError, OSError, ValueError) as exc:
            if (INDEX_DIR / "vectors.npz").exists():
                return self._load_fallback(model_name)
            raise RuntimeError(f"FAISS index {path.name} cannot be loaded: {exc}") from exc
        return self.indexes[model_name]

    def _load_fallback(self, model_name: str):
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("faiss-cpu is required for vector search") from exc
        with np.load(INDEX_DIR / "vectors.npz") as saved:
            vectors = np.asarray(saved[f"{model_name}_vectors"], dtype=np.float32)
            ids = np.asarray(saved["ids"], dtype=np.int64)
        if vectors.ndim != 2 or not len(ids):
            raise RuntimeError(f"No usable {model_name} reference vectors found in vectors.npz")
        index = faiss.IndexIDMap(faiss.IndexFlatL2(vectors.shape[1]))
        index.add_with_ids(vectors, ids)
        self.indexes[model_name] = index
        return index
    def search(self, model_name: str, vector: np.ndarray, top_k: int) -> Tuple[list, float]:
        index = self.load(model_name)
        started = perf_counter()
        distances, ids = index.search(np.asarray(vector, dtype=np.float32).reshape(1, -1), top_k)
        latency_ms = (perf_counter() - started) * 1000
        results = [(int(image_id), float(distance)) for image_id, distance in zip(ids[0], distances[0]) if image_id >= 0]
        return results, latency_ms


engine = FaissEngine()
