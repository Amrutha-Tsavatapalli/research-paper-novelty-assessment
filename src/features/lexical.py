from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.artifacts import load_json, load_pickle, save_json, save_pickle
from src.config import MODELS_DIR
from src.data.preprocess import clean_text


TFIDF_MODEL_PATH = MODELS_DIR / "tfidf.pkl"
TFIDF_STATS_PATH = MODELS_DIR / "tfidf_stats.json"


def train_tfidf(texts: list[str]) -> tuple[TfidfVectorizer, dict[str, float]]:
    vectorizer = TfidfVectorizer(max_features=50_000)
    matrix = vectorizer.fit_transform(texts)

    top_means = []
    for idx in range(matrix.shape[0]):
        row = matrix[idx].toarray().ravel()
        nonzero = row[row > 0]
        if nonzero.size == 0:
            top_means.append(0.0)
            continue
        top = np.sort(nonzero)[-20:]
        top_means.append(float(np.mean(top)))

    stats = {
        "min": float(np.min(top_means)) if top_means else 0.0,
        "max": float(np.max(top_means)) if top_means else 1.0,
    }
    return vectorizer, stats


def save_tfidf(vectorizer: TfidfVectorizer, stats: dict[str, float]) -> None:
    save_pickle(TFIDF_MODEL_PATH, vectorizer)
    save_json(TFIDF_STATS_PATH, stats)


def load_tfidf() -> tuple[TfidfVectorizer, dict[str, float]]:
    return load_pickle(TFIDF_MODEL_PATH), load_json(TFIDF_STATS_PATH)


def normalize(value: float, min_value: float, max_value: float) -> float:
    if max_value <= min_value:
        return 0.0
    clipped = min(max(value, min_value), max_value)
    return (clipped - min_value) / (max_value - min_value)


def _top20_mean_from_vector(vec: np.ndarray) -> float:
    nonzero = vec[vec > 0]
    if nonzero.size == 0:
        return 0.0
    top = np.sort(nonzero)[-20:]
    return float(np.mean(top))


def get_rare_term_score(abstract: str, vectorizer: TfidfVectorizer | None = None, stats: dict[str, float] | None = None) -> float:
    local_vectorizer, local_stats = (vectorizer, stats)
    if local_vectorizer is None or local_stats is None:
        local_vectorizer, local_stats = load_tfidf()

    text = clean_text(abstract)
    row = local_vectorizer.transform([text]).toarray().ravel()
    raw = _top20_mean_from_vector(row)
    return float(normalize(raw, local_stats["min"], local_stats["max"]))


def train_and_save_from_dataframe(df: pd.DataFrame) -> tuple[TfidfVectorizer, dict[str, float]]:
    texts = df["clean_text"].fillna("").tolist()
    vectorizer, stats = train_tfidf(texts)
    save_tfidf(vectorizer, stats)
    return vectorizer, stats
