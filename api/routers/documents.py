"""
/api/v1/documents router

POST /analyze        → analyze a single document
POST /batch          → analyze up to 50 documents in parallel
GET  /{doc_id}       → retrieve a stored document's latest insight
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from api.schemas.request import AnalyzeRequest, BatchAnalyzeRequest
from api.schemas.response import AnalyzeResponse, BatchAnalyzeResponse
from api.services.document_service import DocumentService
from api.dependencies import get_document_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/analyze", response_model=AnalyzeResponse, status_code=status.HTTP_200_OK)
async def analyze_document(
    req: AnalyzeRequest,
    service: DocumentService = Depends(get_document_service),
) -> AnalyzeResponse:
    """
    Analyse a financial document and return structured insights.

    - **text**: raw text of the document (min 50 characters)
    - **ticker**: optional company ticker for Snowflake indexing
    - **persist**: if true, results are stored in Snowflake
    """
    return await service.analyze(req)


@router.post("/batch", response_model=BatchAnalyzeResponse, status_code=status.HTTP_200_OK)
async def batch_analyze(
    req: BatchAnalyzeRequest,
    service: DocumentService = Depends(get_document_service),
) -> BatchAnalyzeResponse:
    """Analyse up to 50 documents concurrently."""
    tasks = [service.analyze(doc) for doc in req.documents]
    results_raw = await asyncio.gather(*tasks, return_exceptions=True)

    results, failed = [], 0
    for r in results_raw:
        if isinstance(r, Exception):
            logger.error("Batch item failed: %s", r)
            failed += 1
        else:
            results.append(r)

    return BatchAnalyzeResponse(results=results, total=len(req.documents), failed=failed)


@router.get("/{doc_id}/insights", response_model=dict)
async def get_document_insights(doc_id: str) -> dict:
    """Return the latest insight for a stored document."""
    try:
        from db.snowflake_client import get_connection
        from snowflake.connector import DictCursor
        sql = """
        SELECT i.*
        FROM INSIGHTS i
        WHERE i.doc_id = %s
        ORDER BY i.created_at DESC
        LIMIT 1
        """
        with get_connection() as conn:
            cur = conn.cursor(DictCursor)
            cur.execute(sql, (doc_id,))
            row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"No insights found for doc_id={doc_id}")
        return row
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
