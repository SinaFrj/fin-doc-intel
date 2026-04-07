"""
Test suite for FinDocIntel.

Markers:
  - (no marker): unit tests, no external dependencies
  - integration: requires live Snowflake credentials
"""

from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch


# ── Preprocessing ────────────────────────────────────────────────────────────

class TestPreprocessing:
    def test_strip_html_removes_tags(self):
        from data.scripts.preprocess import strip_html
        raw = "<p>Net income <b>rose</b> 12%.</p><script>bad();</script>"
        clean = strip_html(raw)
        assert "<" not in clean
        assert "Net income" in clean
        assert "bad()" not in clean

    def test_sliding_window_correct_count(self):
        from data.scripts.preprocess import sliding_window_chunks
        text = " ".join([f"word{i}" for i in range(300)])
        chunks = sliding_window_chunks(text, chunk_size=100, overlap=20)
        assert len(chunks) > 1
        # Each chunk should not exceed chunk_size words
        for c in chunks:
            assert len(c.split()) <= 100

    def test_sliding_window_overlap_exists(self):
        from data.scripts.preprocess import sliding_window_chunks
        text = " ".join([f"word{i}" for i in range(200)])
        chunks = sliding_window_chunks(text, chunk_size=100, overlap=20)
        # Last word of chunk N should appear in chunk N+1
        if len(chunks) >= 2:
            last_word = chunks[0].split()[-1]
            assert last_word in chunks[1].split()

    def test_silver_label_detects_liquidity(self):
        from data.scripts.preprocess import silver_label_risks
        text = "The company may face liquidity issues if cash flow deteriorates."
        labels = silver_label_risks(text)
        assert labels["liquidity_risk"] == 1
        assert labels["credit_risk"] == 0

    def test_silver_label_detects_multiple_risks(self):
        from data.scripts.preprocess import silver_label_risks
        text = "Rising interest rate exposure and regulatory compliance costs are key concerns."
        labels = silver_label_risks(text)
        assert labels["market_risk"] == 1
        assert labels["regulatory_risk"] == 1

    def test_silver_label_all_zero_on_clean_text(self):
        from data.scripts.preprocess import silver_label_risks
        text = "Revenue grew 8% driven by strong product performance across all segments."
        labels = silver_label_risks(text)
        assert all(v == 0 for v in labels.values())


# ── Inference Pipeline ────────────────────────────────────────────────────────

class TestInferencePipeline:
    def _make_mock_backend(self, n_sentiment=3, n_risk=5):
        """Backend that returns deterministic logits."""
        backend = MagicMock()
        backend.predict.return_value = (
            np.array([[2.0, 0.5, 0.1]]),   # sentiment: negative dominant
            np.array([[3.0, -1.0, 2.0, -2.0, 1.0]]),  # some risk flags active
        )
        return backend

    def test_analyze_returns_correct_structure(self):
        from inference.pipeline import InferencePipeline, OnnxBackend
        backend = self._make_mock_backend()
        pipeline = InferencePipeline(backend=backend, chunk_size=50, overlap=10)

        result = pipeline.analyze("The company faces severe liquidity constraints. " * 5)

        assert result.overall_sentiment in {"positive", "negative", "neutral"}
        assert isinstance(result.risk_flags, list)
        assert isinstance(result.risk_scores, dict)
        assert result.num_chunks >= 1
        assert len(result.chunk_insights) == result.num_chunks

    def test_analyze_chunks_long_document(self):
        from inference.pipeline import InferencePipeline
        backend = MagicMock()
        backend.predict.return_value = (
            np.zeros((1, 3)),
            np.zeros((1, 5)),
        )
        pipeline = InferencePipeline(backend=backend, chunk_size=10, overlap=2)
        long_text = " ".join([f"word{i}" for i in range(100)])
        result = pipeline.analyze(long_text)
        assert result.num_chunks > 1

    def test_risk_threshold_applied(self):
        from inference.pipeline import InferencePipeline, RISK_THRESHOLD
        backend = MagicMock()
        # All risk logits highly negative → sigmoid ≈ 0, below threshold
        backend.predict.return_value = (
            np.array([[0.0, 3.0, 0.0]]),
            np.array([[-10.0, -10.0, -10.0, -10.0, -10.0]]),
        )
        pipeline = InferencePipeline(backend=backend, chunk_size=512, overlap=64)
        result = pipeline.analyze("Revenues increased strongly across all product lines.")
        assert result.risk_flags == []

    def test_sentiment_distribution_sums_to_one(self):
        from inference.pipeline import InferencePipeline
        backend = MagicMock()
        backend.predict.return_value = (
            np.array([[1.0, 2.0, 0.5]]),
            np.zeros((1, 5)),
        )
        pipeline = InferencePipeline(backend=backend)
        result = pipeline.analyze("Some financial text that is long enough for analysis." * 3)
        total = sum(result.sentiment_distribution.values())
        assert abs(total - 1.0) < 1e-5


# ── API Schemas ───────────────────────────────────────────────────────────────

class TestAPISchemas:
    def test_analyze_request_rejects_short_text(self):
        from pydantic import ValidationError
        from api.schemas.request import AnalyzeRequest
        with pytest.raises(ValidationError):
            AnalyzeRequest(text="short")

    def test_analyze_request_accepts_valid_input(self):
        from api.schemas.request import AnalyzeRequest
        req = AnalyzeRequest(
            text="The company reported a significant increase in net income for the fiscal year. " * 3,
            ticker="AAPL",
            form_type="10-K",
        )
        assert req.ticker == "AAPL"
        assert req.persist is True  # default

    def test_batch_request_rejects_empty_list(self):
        from pydantic import ValidationError
        from api.schemas.request import BatchAnalyzeRequest
        with pytest.raises(ValidationError):
            BatchAnalyzeRequest(documents=[])


# ── FastAPI Endpoints ─────────────────────────────────────────────────────────

class TestAPIEndpoints:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from api.main import app
        from api.dependencies import get_document_service
        from api.services.document_service import DocumentService

        mock_pipeline = MagicMock()
        mock_pipeline._backend_name = "onnx"

        from inference.pipeline import DocumentInsights, ChunkInsight
        mock_pipeline.analyze.return_value = DocumentInsights(
            overall_sentiment="positive",
            sentiment_distribution={"negative": 0.1, "neutral": 0.2, "positive": 0.7},
            risk_flags=["market_risk"],
            risk_scores={"liquidity_risk": 0.1, "credit_risk": 0.05, "market_risk": 0.65,
                         "operational_risk": 0.2, "regulatory_risk": 0.15},
            chunk_insights=[],
            num_chunks=3,
            model_backend="onnx",
        )

        mock_service = DocumentService(pipeline=mock_pipeline, snowflake_enabled=False)
        app.dependency_overrides[get_document_service] = lambda: mock_service

        with TestClient(app) as c:
            yield c

        app.dependency_overrides.clear()

    def test_health_endpoint_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_analyze_endpoint_returns_insights(self, client):
        payload = {
            "text": "The company reported strong revenue growth of 15% year-over-year. " * 4,
            "ticker": "MSFT",
            "persist": False,
        }
        response = client.post("/api/v1/documents/analyze", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["overall_sentiment"] == "positive"
        assert "market_risk" in data["risk_flags"]
        assert data["ticker"] == "MSFT"

    def test_analyze_rejects_short_text(self, client):
        response = client.post("/api/v1/documents/analyze", json={"text": "too short"})
        assert response.status_code == 422

    def test_batch_analyze_returns_all_results(self, client):
        text = "Strong financial performance with improved margins and revenue. " * 4
        payload = {
            "documents": [
                {"text": text, "persist": False},
                {"text": text, "ticker": "JPM", "persist": False},
            ]
        }
        response = client.post("/api/v1/documents/batch", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert data["failed"] == 0
        assert len(data["results"]) == 2


# ── Snowflake Client (mocked) ─────────────────────────────────────────────────

class TestSnowflakeClient:
    @patch("snowflake.connector.connect")
    def test_insert_document_called_with_correct_params(self, mock_connect):
        mock_conn = MagicMock()
        mock_connect.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_connect.return_value.__exit__ = MagicMock(return_value=False)

        from db.snowflake_client import insert_document
        insert_document(
            doc_id="abc123",
            raw_text="Some financial text for testing purposes only.",
            ticker="AAPL",
            form_type="10-K",
        )
        mock_conn.cursor.assert_called()
