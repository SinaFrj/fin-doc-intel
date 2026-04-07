from __future__ import annotations

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=50, description="Financial document text to analyse")
    ticker: str | None = Field(None, description="Company ticker symbol (optional)")
    form_type: str | None = Field(None, description="SEC form type, e.g. 10-K")
    persist: bool = Field(True, description="Whether to persist results to Snowflake")


class BatchAnalyzeRequest(BaseModel):
    documents: list[AnalyzeRequest] = Field(..., min_length=1, max_length=50)
