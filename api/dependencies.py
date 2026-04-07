"""
Dependency injection — pipeline and service singletons.
Loaded once at startup, injected into route handlers via Depends().
"""

from __future__ import annotations

from functools import lru_cache

from inference.pipeline import InferencePipeline
from api.services.document_service import DocumentService
from training.config import Config


@lru_cache(maxsize=1)
def get_pipeline() -> InferencePipeline:
    cfg = Config()
    return InferencePipeline.from_config(cfg, backend="onnx")


@lru_cache(maxsize=1)
def get_document_service() -> DocumentService:
    import os
    snowflake_enabled = all(
        os.environ.get(k)
        for k in ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD"]
    )
    return DocumentService(pipeline=get_pipeline(), snowflake_enabled=snowflake_enabled)
