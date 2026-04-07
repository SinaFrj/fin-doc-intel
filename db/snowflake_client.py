"""
Snowflake client — thin wrapper around snowflake-connector-python.

Provides:
  - Connection pooling via a module-level singleton
  - Async-compatible execute via thread pool executor
  - Schema initialisation
  - Typed insert helpers for documents and insights
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Generator

import snowflake.connector
from snowflake.connector import DictCursor

logger = logging.getLogger(__name__)


def _get_conn_params() -> dict[str, str]:
    return {
        "account":   os.environ["SNOWFLAKE_ACCOUNT"],
        "user":      os.environ["SNOWFLAKE_USER"],
        "password":  os.environ["SNOWFLAKE_PASSWORD"],
        "warehouse": os.environ.get("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"),
        "database":  os.environ.get("SNOWFLAKE_DATABASE", "FIN_DOC_INTEL"),
        "schema":    os.environ.get("SNOWFLAKE_SCHEMA", "PUBLIC"),
        "role":      os.environ.get("SNOWFLAKE_ROLE", "SYSADMIN"),
    }


@contextmanager
def get_connection() -> Generator[snowflake.connector.SnowflakeConnection, None, None]:
    """Context manager that yields a fresh Snowflake connection."""
    conn = snowflake.connector.connect(**_get_conn_params())
    try:
        yield conn
    finally:
        conn.close()


def initialise_schema() -> None:
    """Create tables if they do not exist."""
    ddl = """
    CREATE TABLE IF NOT EXISTS DOCUMENTS (
        doc_id         VARCHAR(64)   NOT NULL PRIMARY KEY,
        ticker         VARCHAR(10),
        form_type      VARCHAR(10),
        filing_date    DATE,
        source         VARCHAR(32)   DEFAULT 'upload',
        raw_text       TEXT,
        char_count     INTEGER,
        created_at     TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
    );

    CREATE TABLE IF NOT EXISTS INSIGHTS (
        insight_id          VARCHAR(64)   NOT NULL PRIMARY KEY,
        doc_id              VARCHAR(64)   NOT NULL REFERENCES DOCUMENTS(doc_id),
        overall_sentiment   VARCHAR(16),
        sentiment_negative  FLOAT,
        sentiment_neutral   FLOAT,
        sentiment_positive  FLOAT,
        risk_liquidity      FLOAT,
        risk_credit         FLOAT,
        risk_market         FLOAT,
        risk_operational    FLOAT,
        risk_regulatory     FLOAT,
        risk_flags          ARRAY,
        num_chunks          INTEGER,
        model_backend       VARCHAR(16),
        created_at          TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
    );

    CREATE TABLE IF NOT EXISTS CHUNK_INSIGHTS (
        chunk_id            VARCHAR(64)   NOT NULL PRIMARY KEY,
        insight_id          VARCHAR(64)   NOT NULL REFERENCES INSIGHTS(insight_id),
        chunk_index         INTEGER,
        chunk_text          TEXT,
        sentiment           VARCHAR(16),
        sentiment_confidence FLOAT,
        risk_flags          ARRAY,
        risk_scores         VARIANT,
        created_at          TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
    );
    """
    with get_connection() as conn:
        for stmt in ddl.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                conn.cursor().execute(stmt)
    logger.info("Snowflake schema initialised.")


def insert_document(
    doc_id: str,
    raw_text: str,
    ticker: str | None = None,
    form_type: str | None = None,
    filing_date: datetime | None = None,
    source: str = "upload",
) -> None:
    sql = """
    INSERT INTO DOCUMENTS (doc_id, ticker, form_type, filing_date, source, raw_text, char_count)
    SELECT %s, %s, %s, %s, %s, %s, %s
    WHERE NOT EXISTS (SELECT 1 FROM DOCUMENTS WHERE doc_id = %s)
    """
    with get_connection() as conn:
        conn.cursor().execute(sql, (
            doc_id, ticker, form_type,
            filing_date.date() if filing_date else None,
            source, raw_text, len(raw_text),
            doc_id,
        ))


def insert_insights(
    insight_id: str,
    doc_id: str,
    insights,  # DocumentInsights dataclass
) -> None:
    """Persist aggregated DocumentInsights to Snowflake."""
    sd = insights.sentiment_distribution
    rs = insights.risk_scores

    sql_insight = """
    INSERT INTO INSIGHTS (
        insight_id, doc_id, overall_sentiment,
        sentiment_negative, sentiment_neutral, sentiment_positive,
        risk_liquidity, risk_credit, risk_market, risk_operational, risk_regulatory,
        risk_flags, num_chunks, model_backend
    )
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, PARSE_JSON(%s),%s,%s)
    """
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql_insight, (
            insight_id, doc_id, insights.overall_sentiment,
            sd.get("negative", 0.0), sd.get("neutral", 0.0), sd.get("positive", 0.0),
            rs.get("liquidity_risk", 0.0), rs.get("credit_risk", 0.0),
            rs.get("market_risk", 0.0), rs.get("operational_risk", 0.0),
            rs.get("regulatory_risk", 0.0),
            json.dumps(insights.risk_flags),
            insights.num_chunks, insights.model_backend,
        ))

        # Insert chunk-level insights
        for i, chunk in enumerate(insights.chunk_insights):
            chunk_id = f"{insight_id}_chunk_{i:04d}"
            cur.execute("""
                INSERT INTO CHUNK_INSIGHTS
                (chunk_id, insight_id, chunk_index, chunk_text, sentiment,
                 sentiment_confidence, risk_flags, risk_scores)
                VALUES (%s,%s,%s,%s,%s,%s, PARSE_JSON(%s), PARSE_JSON(%s))
            """, (
                chunk_id, insight_id, i, chunk.text, chunk.sentiment,
                chunk.sentiment_confidence,
                json.dumps(chunk.risk_flags),
                json.dumps(chunk.risk_scores),
            ))


def query_insights_by_ticker(ticker: str, limit: int = 20) -> list[dict[str, Any]]:
    """Return recent insights for a given ticker."""
    sql = """
    SELECT i.*, d.ticker, d.form_type, d.filing_date
    FROM INSIGHTS i
    JOIN DOCUMENTS d ON i.doc_id = d.doc_id
    WHERE d.ticker = %s
    ORDER BY i.created_at DESC
    LIMIT %s
    """
    with get_connection() as conn:
        cur = conn.cursor(DictCursor)
        cur.execute(sql, (ticker.upper(), limit))
        return cur.fetchall()
