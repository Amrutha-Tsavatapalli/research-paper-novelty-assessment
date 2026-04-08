from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from src.artifacts import load_pickle, save_pickle
from src.config import MODELS_DIR, SETTINGS


KMEANS_MODEL_PATH = MODELS_DIR / "kmeans.pkl"


def train_kmeans(vectors: np.ndarray, k: int = SETTINGS.kmeans_clusters) -> KMeans:
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(vectors)
    return model


def save_kmeans(model: KMeans, path: Path = KMEANS_MODEL_PATH) -> None:
    save_pickle(path, model)


def load_kmeans(path: Path = KMEANS_MODEL_PATH) -> KMeans:
    return load_pickle(path)


def cluster_assignments_and_distances(vectors: np.ndarray, model: KMeans) -> tuple[np.ndarray, np.ndarray]:
    cluster_ids = model.predict(vectors)
    centroids = model.cluster_centers_[cluster_ids]
    distances = np.linalg.norm(vectors - centroids, axis=1)
    return cluster_ids.astype(int), distances.astype(np.float32)


def get_cluster_distance(vector: np.ndarray, model: KMeans | None = None) -> float:
    local_model = model or load_kmeans()
    cluster_id = int(local_model.predict(vector.reshape(1, -1))[0])
    centroid = local_model.cluster_centers_[cluster_id]
    return float(np.linalg.norm(vector - centroid))


def get_cluster_id(vector: np.ndarray, model: KMeans | None = None) -> int:
    local_model = model or load_kmeans()
    return int(local_model.predict(vector.reshape(1, -1))[0])
