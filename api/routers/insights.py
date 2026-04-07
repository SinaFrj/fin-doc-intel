"""
/api/v1/insights router

GET /ticker/{ticker}  → historical insight aggregates for a company
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from api.schemas.response import InsightHistoryResponse

router = APIRouter(prefix="/insights", tags=["insights"])


@router.get("/ticker/{ticker}", response_model=InsightHistoryResponse)
async def get_ticker_insights(
    ticker: str,
    limit: int = Query(default=20, ge=1, le=100),
) -> InsightHistoryResponse:
    """
    Return the most recent insights for a company by ticker.
    Results are ordered newest-first.
    """
    try:
        from db.snowflake_client import query_insights_by_ticker
        rows = query_insights_by_ticker(ticker.upper(), limit=limit)
        return InsightHistoryResponse(ticker=ticker.upper(), total=len(rows), insights=rows)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
