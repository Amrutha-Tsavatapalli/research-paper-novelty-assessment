from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from gensim.models.doc2vec import Doc2Vec
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import LocalOutlierFactor

from src.retrieval.similar_papers import SimilarPaperRetriever


@dataclass
class AppState:
    doc2vec: Doc2Vec | None = None
    kmeans: KMeans | None = None
    lof: LocalOutlierFactor | None = None
    tfidf: TfidfVectorizer | None = None
    tfidf_stats: dict | None = None
    novelty_stats: dict | None = None
    citation_model: object | None = None
    citation_aux: dict | None = None
    retriever: SimilarPaperRetriever | None = None
    cluster_labels: dict[str, str] | None = None
    metadata: pd.DataFrame | None = None


state = AppState()
