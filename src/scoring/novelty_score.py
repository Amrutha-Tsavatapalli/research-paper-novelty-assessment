from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.artifacts import load_json, save_json
from src.config import MODELS_DIR
from src.features.anomaly import get_lof_score
from src.features.clustering import get_cluster_distance, get_cluster_id
from src.features.embeddings import infer_new_paper
from src.features.lexical import get_rare_term_score


NOVELTY_STATS_PATH = MODELS_DIR / "novelty_norm_stats.json"


@dataclass
class NoveltyWeights:
    alpha: float = 0.4
    beta: float = 0.4
    gamma: float = 0.2


def percentile_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "p1": float(np.percentile(values, 1)),
        "p99": float(np.percentile(values, 99)),
    }


def save_novelty_stats(cluster_distance: np.ndarray, lof_score: np.ndarray, path: Path = NOVELTY_STATS_PATH) -> None:
    payload = {
        "cluster_distance": percentile_stats(cluster_distance),
        "lof_score": percentile_stats(lof_score),
    }
    save_json(path, payload)


def load_novelty_stats(path: Path = NOVELTY_STATS_PATH) -> dict:
    return load_json(path)


def normalize_percentile(value: float, p1: float, p99: float) -> float:
    if p99 <= p1:
        return 0.0
    clipped = min(max(value, p1), p99)
    return (clipped - p1) / (p99 - p1)


def compute_novelty(
    abstract: str,
    weights: NoveltyWeights | None = None,
    norm_stats: dict | None = None,
) -> dict[str, float]:
    local_weights = weights or NoveltyWeights()
    stats = norm_stats or load_novelty_stats()

    vector = infer_new_paper(abstract)
    cluster_distance = get_cluster_distance(vector)
    lof_score = get_lof_score(vector)
    rare_term_score = get_rare_term_score(abstract)

    norm_cluster = normalize_percentile(
        cluster_distance,
        stats["cluster_distance"]["p1"],
        stats["cluster_distance"]["p99"],
    )
    norm_lof = normalize_percentile(
        lof_score,
        stats["lof_score"]["p1"],
        stats["lof_score"]["p99"],
    )

    score = (local_weights.alpha * norm_cluster) + (local_weights.beta * norm_lof) + (local_weights.gamma * rare_term_score)
    novelty_score = round(score * 100.0, 1)

    return {
        "novelty_score": novelty_score,
        "cluster_distance": float(cluster_distance),
        "lof_score": float(lof_score),
        "rare_term_score": float(rare_term_score),
        "cluster_id": int(get_cluster_id(vector)),
    }
