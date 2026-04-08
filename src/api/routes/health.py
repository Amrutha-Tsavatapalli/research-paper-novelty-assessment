from __future__ import annotations

from fastapi import APIRouter

from src.api.schemas import HealthResponse
from src.api.state import state

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model_status = {
        "doc2vec": state.doc2vec is not None,
        "kmeans": state.kmeans is not None,
        "lof": state.lof is not None,
        "tfidf": state.tfidf is not None,
        "novelty_stats": state.novelty_stats is not None,
        "citation_model": state.citation_model is not None,
        "retriever": state.retriever is not None,
    }
    status = "ok" if all(model_status.values()) else "degraded"
    return HealthResponse(status=status, model_status=model_status)
