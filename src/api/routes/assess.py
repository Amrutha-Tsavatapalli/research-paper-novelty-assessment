from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import AssessRequest, AssessResponse, NoveltyBreakdown
from src.api.state import state
from src.features.anomaly import get_lof_score
from src.features.clustering import get_cluster_distance, get_cluster_id
from src.features.embeddings import infer_new_paper
from src.features.lexical import get_rare_term_score
from src.scoring.novelty_score import NoveltyWeights, normalize_percentile

router = APIRouter()


def _ensure_models_ready() -> None:
    required = [
        state.doc2vec,
        state.kmeans,
        state.lof,
        state.tfidf,
        state.tfidf_stats,
        state.novelty_stats,
        state.citation_model,
        state.retriever,
    ]
    if any(item is None for item in required):
        raise HTTPException(status_code=503, detail="Models are not fully loaded yet")


@router.post("/assess", response_model=AssessResponse)
def assess(request: AssessRequest) -> AssessResponse:
    _ensure_models_ready()

    vector = infer_new_paper(request.abstract, model=state.doc2vec)
    cluster_distance = get_cluster_distance(vector, model=state.kmeans)
    lof_score = get_lof_score(vector, model=state.lof)
    rare_term_score = get_rare_term_score(request.abstract, vectorizer=state.tfidf, stats=state.tfidf_stats)
    cluster_id = get_cluster_id(vector, model=state.kmeans)

    norm_cluster = normalize_percentile(
        cluster_distance,
        state.novelty_stats["cluster_distance"]["p1"],
        state.novelty_stats["cluster_distance"]["p99"],
    )
    norm_lof = normalize_percentile(
        lof_score,
        state.novelty_stats["lof_score"]["p1"],
        state.novelty_stats["lof_score"]["p99"],
    )

    weights = NoveltyWeights()
    novelty_score = round((weights.alpha * norm_cluster + weights.beta * norm_lof + weights.gamma * rare_term_score) * 100.0, 1)

    inferred_year = request.year or datetime.utcnow().year
    author_count = len(request.authors) if request.authors else 1
    abstract_length = len(request.abstract.split())

    feature_row = pd.DataFrame(
        [
            {
                "novelty_score": novelty_score,
                "cluster_distance": cluster_distance,
                "lof_score": lof_score,
                "rare_term_score": rare_term_score,
                "abstract_length": abstract_length,
                "author_count": author_count,
                "year": inferred_year,
                "cluster_id": cluster_id,
            }
        ]
    )

    pred_log = float(state.citation_model.predict(feature_row)[0])
    predicted_citations = max(0, int(np.expm1(pred_log)))

    residual_p25 = float(state.citation_aux.get("residual_p25", -0.3)) if state.citation_aux else -0.3
    residual_p75 = float(state.citation_aux.get("residual_p75", 0.3)) if state.citation_aux else 0.3
    lower = max(0, int(np.expm1(pred_log + residual_p25)))
    upper = max(0, int(np.expm1(pred_log + residual_p75)))

    similar = state.retriever.query_by_vector(vector, top_k=5)
    cluster_label = "unknown"
    if state.cluster_labels:
        cluster_label = state.cluster_labels.get(str(cluster_id), "unknown")

    return AssessResponse(
        novelty_score=novelty_score,
        novelty_breakdown=NoveltyBreakdown(
            cluster_distance_score=round(norm_cluster, 4),
            lof_score=round(norm_lof, 4),
            rare_term_score=round(rare_term_score, 4),
        ),
        predicted_citations=predicted_citations,
        confidence_interval=[lower, upper],
        similar_papers=similar,
        cluster_id=cluster_id,
        cluster_label=cluster_label,
    )
