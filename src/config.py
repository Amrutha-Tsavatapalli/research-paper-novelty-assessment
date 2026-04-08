from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
MODELS_DIR = ROOT / "models"


@dataclass(frozen=True)
class PipelineSettings:
    doc2vec_vector_size: int = 300
    doc2vec_window: int = 10
    doc2vec_min_count: int = 2
    doc2vec_epochs: int = 20
    kmeans_clusters: int = 75
    lof_neighbors: int = 20


SETTINGS = PipelineSettings()


def ensure_directories() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, EMBEDDINGS_DIR, MODELS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
