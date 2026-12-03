from pathlib import Path
BACKEND_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = BACKEND_DIR.parent
# Prefer a bundled dataset when deploying backend/ as a standalone Space repo;
# otherwise use the dataset folder at the project root in the monorepo.
DATASET_DIR = next(
    (path for path in (BACKEND_DIR / "dataset", REPOSITORY_ROOT / "dataset") if path.is_dir()),
    BACKEND_DIR / "dataset",
)
PROJECT_ROOT = DATASET_DIR.parent
