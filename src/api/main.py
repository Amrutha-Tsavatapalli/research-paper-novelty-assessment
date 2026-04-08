from __future__ import annotations

import logging

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.assess import router as assess_router
from src.api.routes.health import router as health_router
from src.api.state import state
from src.artifacts import load_json, load_pickle
from src.config import MODELS_DIR, PROCESSED_DIR
from src.features.anomaly import load_lof
from src.features.clustering import load_kmeans
from src.features.embeddings import load_doc2vec_model
from src.features.lexical import load_tfidf
from src.retrieval.similar_papers import SimilarPaperRetriever
from src.scoring.novelty_score import load_novelty_stats

app = FastAPI(title="Research Paper Novelty Assessment API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(assess_router)


@app.on_event("startup")
def startup_event() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        state.doc2vec = load_doc2vec_model()
        logging.info("Loaded Doc2Vec model")
    except Exception as exc:
        logging.warning("Doc2Vec not loaded: %s", exc)

    try:
        state.kmeans = load_kmeans()
        logging.info("Loaded KMeans model")
    except Exception as exc:
        logging.warning("KMeans not loaded: %s", exc)

    try:
        state.lof = load_lof()
        logging.info("Loaded LOF model")
    except Exception as exc:
        logging.warning("LOF not loaded: %s", exc)

    try:
        state.tfidf, state.tfidf_stats = load_tfidf()
        logging.info("Loaded TF-IDF artifacts")
    except Exception as exc:
        logging.warning("TF-IDF not loaded: %s", exc)

    try:
        state.novelty_stats = load_novelty_stats()
        logging.info("Loaded novelty normalization stats")
    except Exception as exc:
        logging.warning("Novelty stats not loaded: %s", exc)

    try:
        state.citation_model = load_pickle(MODELS_DIR / "xgboost_citation.pkl")
        state.citation_aux = load_json(MODELS_DIR / "xgboost_aux.json")
        logging.info("Loaded citation model")
    except Exception as exc:
        logging.warning("Citation model not loaded: %s", exc)

    try:
        state.retriever = SimilarPaperRetriever()
        logging.info("Loaded similarity retriever")
    except Exception as exc:
        logging.warning("Retriever not loaded: %s", exc)

    try:
        cluster_labels_path = MODELS_DIR / "cluster_labels.json"
        if cluster_labels_path.exists():
            state.cluster_labels = load_json(cluster_labels_path)
        else:
            state.cluster_labels = {}
    except Exception as exc:
        logging.warning("Cluster labels not loaded: %s", exc)

    try:
        metadata_path = PROCESSED_DIR / "papers_clean.csv"
        if metadata_path.exists():
            state.metadata = pd.read_csv(metadata_path)
    except Exception as exc:
        logging.warning("Metadata not loaded: %s", exc)
