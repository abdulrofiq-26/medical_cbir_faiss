from pathlib import Path
from threading import Lock
import os
import numpy as np
from PIL import Image
from .image_preprocessor import PREPROCESS_MODES, preprocess_path
class FeatureExtractor:
    def __init__(self):
        self._models = {}
        self._prediction_lock = Lock()
    def _load(self, name: str):
        if name not in {"resnet50", "mobilenetv3"}:
            raise ValueError(f"Unsupported model: {name}")
        if name not in self._models:
            try:
                import tensorflow as tf
                from tensorflow.keras.applications import MobileNetV3Small, ResNet50
                from tensorflow.keras.layers import GlobalAveragePooling2D
                from tensorflow.keras.models import Model
            except (ImportError, OSError, RuntimeError) as exc:
                raise RuntimeError(f"TensorFlow ImageNet extractors are unavailable. Check the TensorFlow/NumPy versions in backend/requirements.txt. Detail: {exc}") from exc
            try:
                tf.config.threading.set_intra_op_parallelism_threads(int(os.getenv("TF_NUM_INTRAOP_THREADS", "2")))
                tf.config.threading.set_inter_op_parallelism_threads(int(os.getenv("TF_NUM_INTEROP_THREADS", "2")))
            except RuntimeError:
                pass  # Runtime already initialized; continue with its existing thread settings.
            if name == "resnet50":
                base = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
            else:
                base = MobileNetV3Small(
                    weights="imagenet", include_top=False, pooling=None,
                    input_shape=(224, 224, 3), include_preprocessing=False,
                )
            self._models[name] = Model(base.input, GlobalAveragePooling2D()(base.output))
        return self._models[name]

    def extract(self, image_path: str | Path, model_name: str, preprocess_mode: str = "raw") -> np.ndarray:
        if model_name not in {"resnet50", "mobilenetv3"}:
            raise ValueError(f"Unsupported model: {model_name}")
        if preprocess_mode not in PREPROCESS_MODES:
            raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")
        try:
            import tensorflow as tf
            from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as mobile_preprocess
            from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                "TensorFlow tidak dapat dimuat di Python environment ini. "
                "Windows + Python 3.10 memerlukan tensorflow-cpu 2.15.x dan NumPy 1.26.x. "
                "Periksa backend/requirements.txt lalu install ulang dengan python -m pip install -r backend/requirements.txt. "
                f"Detail: {exc}"
            ) from exc
        try:
            tf.config.threading.set_intra_op_parallelism_threads(int(os.getenv("TF_NUM_INTRAOP_THREADS", "2")))
            tf.config.threading.set_inter_op_parallelism_threads(int(os.getenv("TF_NUM_INTEROP_THREADS", "2")))
        except RuntimeError:
            pass
        processed = preprocess_path(image_path, preprocess_mode)
        image = Image.fromarray(processed, mode="RGB").resize((224, 224), Image.Resampling.BILINEAR)
        batch = np.asarray(image, dtype=np.float32)[None, ...]
        preprocess = resnet_preprocess if model_name == "resnet50" else mobile_preprocess
        with self._prediction_lock:
            vector = np.asarray(self._load(model_name).predict(preprocess(batch), verbose=0), dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector
    def dimensions(self, model_name: str) -> int:
        if model_name not in {"resnet50", "mobilenetv3"}:
            raise ValueError(f"Unsupported model: {model_name}")
        return 2048 if model_name == "resnet50" else 576
extractor = FeatureExtractor()
