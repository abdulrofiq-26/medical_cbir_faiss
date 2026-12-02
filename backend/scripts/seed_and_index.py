'''Seed SQLite records and build FAISS indexes using pretrained CNN features.'''
import argparse
import sys
from pathlib import Path
import numpy as np
from PIL import Image
BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))

from app.database import Base, SessionLocal, engine as db_engine  # noqa: E402
from app.models import MedicalImage  # noqa: E402
from app.services.faiss_engine import engine as faiss_engine  # noqa: E402
from app.services.feature_extractor import extractor  # noqa: E402

def image_records():
    for split, folder in (("reference", ROOT / "dataset" / "reference"), ("query", ROOT / "dataset" / "query_test")):
        for path in sorted(folder.glob("*/*.png")):
            yield path, path.parent.name, split

def color_histogram(image_path: Path, dimensions: int) -> np.ndarray:
    '''Optional troubleshooting descriptor; never a valid CNN benchmark feature.'''
    bins = max(1, dimensions // 3)
    with Image.open(image_path) as image:
        rgb = image.convert("RGB").resize((224, 224))
        vector = np.concatenate([
            np.histogram(np.asarray(rgb.getchannel(channel)), bins=bins, range=(0, 256))[0].astype(np.float32)
            for channel in range(3)
        ])[:dimensions]
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=("resnet50", "mobilenetv3"), default=("resnet50", "mobilenetv3"))
    parser.add_argument("--allow-fallback", action="store_true", help="Build temporary color-histogram indexes if TensorFlow is broken; only for troubleshooting, not research")
    args = parser.parse_args()
    records = list(image_records())
    references = [record for record in records if record[2] == "reference"]
    if not references:
        raise SystemExit("No reference PNGs found. Run backend/scripts/prepare_mias.py first.")

    Base.metadata.create_all(bind=db_engine)
    db = SessionLocal()
    try:
        # Flush the inserted metadata rows so the integer IDs exist before indexing.
        db.query(MedicalImage).delete()
        db.commit()
        inserted = []
        for path, label, split in records:
            entry = MedicalImage(image_name=path.stem, image_path=path.relative_to(ROOT).as_posix(), class_label=label, split=split)
            db.add(entry)
            inserted.append((entry, path, label, split))
        db.commit()
        for entry, _path, _label, _split in inserted:
            db.refresh(entry)
        refs = [(entry, path) for entry, path, _, split in inserted if split == "reference"]
        indexed_ids = [entry.id for entry, _ in refs]
        for model_name in args.models:
            vectors = []
            extractor_used = "imagenet_cnn"
            for index, (entry, path) in enumerate(refs, start=1):
                try:
                    vector = extractor.extract(path, model_name)
                except (RuntimeError, ImportError) as exc:
                    if not args.allow_fallback:
                        raise SystemExit(
                            f"TensorFlow CNN model unavailable: {exc}. Reinstall backend/requirements.txt. "
                            "For local UI troubleshooting only, rerun with --allow-fallback."
                        ) from exc
                    vector = color_histogram(path, extractor.dimensions(model_name))
                    extractor_used = "color_histogram_fallback_not_for_research"
                vectors.append(vector)
                if index % 5 == 0 or index == len(refs):
                    print(f"{model_name}: indexed {index}/{len(refs)}", flush=True)
            vector_matrix = np.vstack(vectors)
            faiss_engine.build(model_name, indexed_ids, vector_matrix)
            print(f"Built {model_name} index with {len(indexed_ids)} references using {extractor_used}.")
            if extractor_used != "imagenet_cnn":
                np.savez_compressed(
                    BACKEND / "storage" / "faiss_db" / "vectors.npz",
                    ids=np.asarray(indexed_ids, dtype=np.int64),
                    **{f"{model_name}_vectors": vector_matrix},
                )
                (BACKEND / "storage" / "faiss_db" / "training_manifest.json").write_text(
                    '{"feature_type":"color_histogram_fallback_not_for_research"}', encoding="utf-8"
                )
                print("WARNING: color histograms are not CNN features. This index is only for testing uploads/UI; do not use it in research.")
            elif (BACKEND / "storage" / "faiss_db" / "training_manifest.json").exists():
                (BACKEND / "storage" / "faiss_db" / "training_manifest.json").unlink()
        print(f"Seeded {len(inserted)} images ({len(refs)} reference, {len(inserted) - len(refs)} query).")
    finally:
        db.close()

if __name__ == "__main__":
    main()
