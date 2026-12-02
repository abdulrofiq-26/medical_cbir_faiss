'''Convert project-root Mini-MIAS images to RGB PNG and stratify into 80:20 splits.

Run from any working directory:
    python backend/scripts/prepare_mias.py
Optional paths:
    python backend/scripts/prepare_mias.py --source MIAS --info mias_info.csv --derived-info mias_derived_info.csv
'''
import argparse
import csv
from collections import Counter
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
LABELS = {
    "B": "Benign",
    "M": "Malignant",
    "NORM": "Normal",
    "BENIGN": "Benign",
    "MALIGNANT": "Malignant",
    "NORMAL": "Normal",
}
IMAGE_SUFFIXES = {".pgm", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def read_metadata(info_path: Path, derived_info_path: Path | None = None) -> dict[str, str]:
    '''Map each image stem to Benign/Malignant/Normal using MIAS severity labels.

    MIAS has multiple rows for some images (multiple lesion coordinates). The X, Y
    and RADIUS columns are deliberately ignored; repeated rows must agree on the
    image-level diagnosis. The derived CSV is a fallback for labels unavailable in
    the primary CSV.
    '''
    label_by_ref: dict[str, str] = {}
    sources = [info_path]
    if derived_info_path and derived_info_path.resolve() != info_path.resolve():
        sources.append(derived_info_path)

    for metadata_path in sources:
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = {column.strip().upper() for column in (reader.fieldnames or [])}
            if "REFNUM" not in columns:
                raise ValueError(f"{metadata_path.name} is missing required REFNUM column")
            if not ({"SEVERITY", "CLASS"} & columns):
                raise ValueError(f"{metadata_path.name} must have a SEVERITY or CLASS column")

            for row in reader:
                row = {(key or "").strip().upper(): (value or "").strip() for key, value in row.items()}
                ref = row.get("REFNUM", "").lower()
                if not ref:
                    continue
                # Derive one image-level diagnosis across all lesion annotations.
                # If any lesion is malignant, the image-level label is malignant;
                # otherwise any benign finding makes it benign. Coordinates are ignored.
                raw_label = row.get("SEVERITY", "").upper()
                label = LABELS.get(raw_label)
                if label is None:
                    label = LABELS.get(row.get("CLASS", "").upper())
                if label is None:
                    continue
                previous = label_by_ref.get(ref)
                if previous is None or label == "Malignant" or previous != "Malignant" and label == "Benign":
                    label_by_ref[ref] = label
    return label_by_ref

def stratified_split(items: list[tuple[Path, str]], random_state: int = 42, train_size: float = 0.8):
    '''Return deterministic, approximately 80:20 per-class splits.'''
    try:
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required for the stratified 80:20 split") from exc
    by_class: dict[str, list[Path]] = {}
    for path, label in items:
        by_class.setdefault(label, []).append(path)

    reference: list[tuple[Path, str]] = []
    query_test: list[tuple[Path, str]] = []
    for label in sorted(by_class):
        paths = sorted(by_class[label], key=lambda path: path.name.lower())
        if len(paths) < 2:
            raise ValueError(f"Class {label} needs at least two images for a stratified split")
        ref_paths, query_paths = train_test_split(
            paths,
            train_size=train_size,
            random_state=random_state,
            shuffle=True,
        )
        reference.extend((path, label) for path in ref_paths)
        query_test.extend((path, label) for path in query_paths)
    return reference, query_test

def save_rgb_pngs(reference: list[tuple[Path, str]], query_test: list[tuple[Path, str]]) -> int:
    '''Write all split images as RGB PNGs under the dataset directories.'''
    output_dirs = [ROOT / "dataset" / "reference", ROOT / "dataset" / "query_test"]
    for output_dir in output_dirs:
        output_dir.mkdir(parents=True, exist_ok=True)
        # Remove stale generated PNGs so reruns exactly reflect the current source.
        for old_png in output_dir.glob("*/*.png"):
            old_png.unlink()

    converted = 0
    for split_name, entries in (("reference", reference), ("query_test", query_test)):
        for source, label in entries:
            target_dir = ROOT / "dataset" / split_name / label
            target_dir.mkdir(parents=True, exist_ok=True)
            with Image.open(source) as image:
                image.convert("RGB").save(target_dir / f"{source.stem}.png", format="PNG")
            converted += 1
    return converted

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Mini-MIAS RGB PNGs and stratified reference/query splits.")
    parser.add_argument("--source", type=Path, default=ROOT / "MIAS", help="Source image folder (default: project-root MIAS/)")
    parser.add_argument("--info", type=Path, default=ROOT / "mias_info.csv", help="Primary MIAS metadata CSV")
    parser.add_argument("--derived-info", type=Path, default=ROOT / "mias_derived_info.csv", help="Derived metadata CSV fallback")
    parser.add_argument("--seed", type=int, default=42, help="Random state for the stratified split")
    parser.add_argument("--train-size", type=float, default=0.8, help="Reference fraction per class (default: 0.8)")
    args = parser.parse_args()

    source = args.source if args.source.is_absolute() else ROOT / args.source
    info = args.info if args.info.is_absolute() else ROOT / args.info
    derived_info = args.derived_info if args.derived_info.is_absolute() else ROOT / args.derived_info
    if not 0 < args.train_size < 1:
        parser.error("--train-size must be between 0 and 1")
    if not source.is_dir():
        raise SystemExit(f"Image folder not found: {source}")

    images = sorted(
        (path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.name.lower(),
    )
    if not images:
        raise SystemExit(f"No supported mammogram images found in {source}")

    labels = read_metadata(info, derived_info if derived_info.exists() else None)
    image_refs = {image.stem.lower() for image in images}
    missing = sorted(image_refs - labels.keys())
    if missing:
        preview = ", ".join(missing[:10])
        raise SystemExit(f"Missing ground-truth metadata for {len(missing)} images (e.g. {preview}); no images were converted.")

    items = [(image, labels[image.stem.lower()]) for image in images]
    reference, query_test = stratified_split(items, random_state=args.seed, train_size=args.train_size)
    converted = save_rgb_pngs(reference, query_test)

    print(f"Source images: {len(images)} in {source}")
    print(f"Ground-truth classes: {dict(sorted(Counter(label for _, label in items).items()))}")
    print(f"Stratified split (random_state={args.seed}): {len(reference)} reference / {len(query_test)} query_test")
    print(f"Reference per class: {dict(sorted(Counter(label for _, label in reference).items()))}")
    print(f"Query per class: {dict(sorted(Counter(label for _, label in query_test).items()))}")
    print(f"Saved {converted} browser-safe RGB PNG images under dataset/reference/ and dataset/query_test/.")

if __name__ == "__main__":
    main()
