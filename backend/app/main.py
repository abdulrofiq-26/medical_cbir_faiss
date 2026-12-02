from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .database import Base, engine
from .routers import benchmark, search

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT = BACKEND_DIR.parent
DATASET_DIR = ROOT / "dataset"
EVALUATION_DIR = BACKEND_DIR / "storage" / "evaluation_results"
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Medical CBIR Research Benchmark", version="1.0.0", description="Mini-MIAS mammogram retrieval benchmarks using ResNet-50, MobileNetV3Small, and FAISS.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.mount("/static/evaluations", StaticFiles(directory=str(EVALUATION_DIR)), name="evaluations")
app.mount("/static", StaticFiles(directory=str(DATASET_DIR), check_dir=False), name="dataset")
app.include_router(search.router, prefix="/api")
app.include_router(benchmark.router, prefix="/api")


@app.on_event("startup")
def create_tables():
    Base.metadata.create_all(bind=engine)


@app.get("/")
def root():
    return {
        "name": "MedFind Medical CBIR",
        "status": "ok",
        "docs": "/docs",
        "health": "/api/health",
        "frontend": "Run `cd frontend; npm run dev` to open the React interface.",
    }

@app.get("/api/health")
def health():
    from .services.faiss_engine import INDEX_DIR
    return {
        "status": "ok",
        "dataset_ready": (DATASET_DIR / "reference").exists(),
        "indexes": {
            "resnet50": (INDEX_DIR / "resnet.index").exists(),
            "mobilenetv3": (INDEX_DIR / "mobilenet.index").exists(),
        },
    }
