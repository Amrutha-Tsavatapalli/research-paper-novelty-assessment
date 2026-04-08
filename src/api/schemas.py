from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class AssessRequest(BaseModel):
    abstract: str = Field(..., min_length=100)
    title: Optional[str] = None
    year: Optional[int] = Field(default=None, ge=1900, le=2100)
    authors: Optional[list[str]] = None

    @field_validator("abstract")
    @classmethod
    def validate_abstract(cls, value: str) -> str:
        text = value.strip()
        if len(text) < 100:
            raise ValueError("Abstract must be at least 100 characters")
        return text


class SimilarPaper(BaseModel):
    arxiv_id: str
    title: str
    similarity: float


class NoveltyBreakdown(BaseModel):
    cluster_distance_score: float
    lof_score: float
    rare_term_score: float


class AssessResponse(BaseModel):
    novelty_score: float
    novelty_breakdown: NoveltyBreakdown
    predicted_citations: int
    confidence_interval: list[int]
    similar_papers: list[SimilarPaper]
    cluster_id: int
    cluster_label: str


class HealthResponse(BaseModel):
    status: str
    model_status: dict[str, bool]
