"""
FinDocIntel API — Financial Document Intelligence Pipeline
FastAPI application entry point.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers import documents, insights
from api.schemas.response import HealthResponse

logger = logging.getLogger(__name__)

APP_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up the inference pipeline at startup."""
    logger.info("FinDocIntel API starting up — loading inference pipeline...")
    from api.dependencies import get_pipeline
    get_pipeline()  # force cache population
    logger.info("Pipeline ready.")
    yield
    logger.info("FinDocIntel API shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="FinDocIntel API",
        description=(
            "Financial Document Intelligence Pipeline — "
            "multi-task DistilBERT for sentiment classification and risk flag detection "
            "on SEC filings and earnings documents, served via ONNX Runtime."
        ),
        version=APP_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(documents.router, prefix="/api/v1")
    app.include_router(insights.router, prefix="/api/v1")

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health_check() -> HealthResponse:
        from api.dependencies import get_pipeline
        pipeline = get_pipeline()
        snowflake_ok = False
        if all(os.environ.get(k) for k in ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD"]):
            try:
                from db.snowflake_client import get_connection
                with get_connection() as conn:
                    conn.cursor().execute("SELECT 1")
                snowflake_ok = True
            except Exception:
                pass

        return HealthResponse(
            status="ok",
            model_backend=pipeline._backend_name,
            snowflake_connected=snowflake_ok,
            version=APP_VERSION,
        )

    return app


app = create_app()
