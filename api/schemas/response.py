from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class ChunkInsightResponse(BaseModel):
    chunk_index: int
    text_preview: str
    sentiment: str
    sentiment_confidence: float
    risk_flags: list[str]
    risk_scores: dict[str, float]


class AnalyzeResponse(BaseModel):
    doc_id: str
    insight_id: str
    ticker: str | None
    overall_sentiment: str
    sentiment_distribution: dict[str, float]
    risk_flags: list[str]
    risk_scores: dict[str, float]
    num_chunks: int
    model_backend: str
    persisted: bool
    analysed_at: datetime


class BatchAnalyzeResponse(BaseModel):
    results: list[AnalyzeResponse]
    total: int
    failed: int


class InsightHistoryResponse(BaseModel):
    ticker: str
    total: int
    insights: list[dict]


class HealthResponse(BaseModel):
    status: str
    model_backend: str
    snowflake_connected: bool
    version: str
