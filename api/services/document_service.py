"""
DocumentService — coordinates inference pipeline + Snowflake persistence.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import datetime

from inference.pipeline import InferencePipeline
from api.schemas.request import AnalyzeRequest
from api.schemas.response import AnalyzeResponse

logger = logging.getLogger(__name__)


def _doc_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:32]


class DocumentService:
    def __init__(self, pipeline: InferencePipeline, snowflake_enabled: bool = True):
        self.pipeline = pipeline
        self.snowflake_enabled = snowflake_enabled

    async def analyze(self, req: AnalyzeRequest) -> AnalyzeResponse:
        doc_id = _doc_id(req.text)
        insight_id = str(uuid.uuid4()).replace("-", "")
        now = datetime.utcnow()

        # Run inference (CPU-bound — offload to thread pool in production)
        insights = self.pipeline.analyze(req.text)

        persisted = False
        if req.persist and self.snowflake_enabled:
            try:
                from db.snowflake_client import insert_document, insert_insights
                insert_document(
                    doc_id=doc_id,
                    raw_text=req.text,
                    ticker=req.ticker,
                    form_type=req.form_type,
                    source="api",
                )
                insert_insights(insight_id=insight_id, doc_id=doc_id, insights=insights)
                persisted = True
            except Exception as exc:
                logger.error("Snowflake persistence failed: %s", exc)

        return AnalyzeResponse(
            doc_id=doc_id,
            insight_id=insight_id,
            ticker=req.ticker,
            overall_sentiment=insights.overall_sentiment,
            sentiment_distribution=insights.sentiment_distribution,
            risk_flags=insights.risk_flags,
            risk_scores=insights.risk_scores,
            num_chunks=insights.num_chunks,
            model_backend=insights.model_backend,
            persisted=persisted,
            analysed_at=now,
        )
