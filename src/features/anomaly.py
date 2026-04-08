from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from src.artifacts import load_pickle, save_pickle
from src.config import MODELS_DIR, SETTINGS


LOF_MODEL_PATH = MODELS_DIR / "lof.pkl"


def train_lof(vectors: np.ndarray, n_neighbors: int = SETTINGS.lof_neighbors) -> LocalOutlierFactor:
    model = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True)
    model.fit(vectors)
    return model


def save_lof(model: LocalOutlierFactor, path: Path = LOF_MODEL_PATH) -> None:
    save_pickle(path, model)


def load_lof(path: Path = LOF_MODEL_PATH) -> LocalOutlierFactor:
    return load_pickle(path)


def transform_lof_raw_score(raw: float) -> float:
    return max(0.0, -raw - 1.0)


def get_lof_score(vector: np.ndarray, model: LocalOutlierFactor | None = None) -> float:
    local_model = model or load_lof()
    raw = float(local_model.score_samples(vector.reshape(1, -1))[0])
    return transform_lof_raw_score(raw)
